from __future__ import annotations

import base64
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs

import yaml
from PIL import Image

from med_harness.adapters import get_all_adapter_statuses
from med_harness.agent.llm_client import MockVLMClient, OpenAICompatibleVLMClient
from med_harness.agent.memory_budget import VisualMemoryBudget
from med_harness.agent.prompts import SYSTEM_PROMPT
from med_harness.agent.trajectory_logger import JSONLTrajectoryLogger
from med_harness.agent.turn import SerialSSEEmitter, message_turn
from med_harness.auth import AuthError, AuthService
from med_harness.auth.service import SESSION_COOKIE_NAME
from med_harness.chats import ChatStore, ChatStoreError
from med_harness.core.harness import AntiHallucinationGuardPlugin, MedHarness
from med_harness.db import DEFAULT_DEMO_USER_ID, Database, get_default_db_path, seed_database
from med_harness.eval.benchmark_runner import compute_iou
from med_harness.eval.generate_synthetic import generate_all_cases
from med_harness.eval.self_test import run_builtin_self_test
from med_harness.eval.suite import run_evaluation_suite
from med_harness.integrations import (
    build_manifest_entry_from_slicer,
    detect_slicer_executable,
    export_evidences_to_slicer_mrk_json,
    import_slicer_mrk_json,
    launch_in_slicer,
)
from med_harness.loaders.auto_triage import auto_triage_file
from med_harness.loaders.video_loader import VideoCase
from med_harness.loaders.volume_loader import WINDOW_PRESETS, VolumeCase, encode_pil_base64
from med_harness.loaders.wsi_loader import WSICase
from med_harness.schemas.diagnosis_output import dump_report
from med_harness.services import InferenceService, cleanup_temp_uploads, mask_sensitive_text
from med_harness.tools.sandbox import CaseSandbox
from med_harness.tools.unified_sandbox import UnifiedMultiModalSandbox

PKG_ROOT = (
    (Path(sys._MEIPASS) / "med_harness")  # type: ignore[attr-defined]
    if (getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))
    else Path(__file__).resolve().parent
)
FRONTEND_DIR = PKG_ROOT / "frontend"


def _frontend_asset_hash() -> str:
    h = hashlib.sha256()
    for fname in ("styles.css", "app.js"):
        fp = FRONTEND_DIR / fname
        if fp.exists():
            h.update(fp.read_bytes())
    return h.hexdigest()[:10]


_STATIC_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


def _default_providers() -> List[Dict[str, str]]:
    return [
        {
            "id": "mock",
            "name": "离线模拟大脑 (Mock · 零成本演练)",
            "base_url": "mock://local",
            "model_name": "mock-vlm",
            "api_key": "",
        },
        {
            "id": "deepseek",
            "name": "DeepSeek API (自动启用定量纯文本模式)",
            "base_url": "https://api.deepseek.com/v1",
            "model_name": "deepseek-v4-pro",
            "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
        },
        {
            "id": "qwen",
            "name": "通义千问 Qwen-VL (DashScope)",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model_name": "qwen-vl-max",
            "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        },
        {
            "id": "vertex_express",
            "name": "Google Vertex AI Express (支持 AQ.Ab... Key · 原生看图)",
            "base_url": "https://aiplatform.googleapis.com/v1",
            "model_name": "gemini-2.5-flash",
            "api_key": os.environ.get("GOOGLE_API_KEY", ""),
        },
        {
            "id": "gemini",
            "name": "Google Gemini (OpenAI 兼容)",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "model_name": "gemini-2.5-flash",
            "api_key": os.environ.get("GEMINI_API_KEY", ""),
        },
        {
            "id": "openai",
            "name": "OpenAI GPT-4o",
            "base_url": "https://api.openai.com/v1",
            "model_name": "gpt-4o",
            "api_key": os.environ.get("OPENAI_API_KEY", ""),
        },
        {
            "id": "local_vllm",
            "name": "本地 vLLM / Ollama",
            "base_url": "http://127.0.0.1:8000/v1",
            "model_name": "Qwen/Qwen2.5-VL-7B-Instruct",
            "api_key": "local-key",
        },
    ]


class WorkspaceStore:
    def __init__(self, work_dir: Path):
        self.work_dir = work_dir
        self.state_dir = work_dir / ".med_harness"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.state_dir / "workspace_settings.json"
        self.data = self._load_or_init()

    def _load_or_init(self) -> Dict[str, Any]:
        if self.settings_path.exists():
            try:
                saved = json.loads(self.settings_path.read_text(encoding="utf-8"))
                existing_ids = {p.get("id") for p in saved.get("providers", [])}
                for dp in _default_providers():
                    if dp["id"] not in existing_ids:
                        saved.setdefault("providers", []).append(dp)
                return saved
            except Exception:
                pass
        cfg = yaml.safe_load((PKG_ROOT / "configs" / "model_config.yaml").read_text(encoding="utf-8"))
        profiles = yaml.safe_load((PKG_ROOT / "configs" / "specialty_profiles.yaml").read_text(encoding="utf-8"))["profiles"]
        data = {
            "active_provider_id": "mock",
            "providers": _default_providers(),
            "system_prompt": SYSTEM_PROMPT,
            "plugins": {
                "anti_hallucination_guard": True,
                "visual_token_pruning": True,
                "jsonl_trajectory_logger": True,
                "minimal_tool_locking": True,
                "text_only_quant_mode": False,
            },
            "runtime": {
                "max_steps": int(cfg["agent"]["max_steps"]),
                "overview_size": int(cfg["agent"]["overview_size"]),
                "roi_size": int(cfg["agent"]["roi_size"]),
                "max_images_in_context": int(cfg["agent"]["max_images_in_context"]),
                "temperature": float(cfg["model"]["temperature"]),
                "low_spec_mode": True,
            },
            "profiles": profiles,
        }
        self.save(data)
        return data

    def save(self, new_data: Dict[str, Any]) -> None:
        self.data = new_data
        self.settings_path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")


class NoOpGuardPlugin:
    def verify_and_fix(self, parsed: Dict[str, Any], sandbox: CaseSandbox) -> bool:
        return False


def _build_client_from_store(store: WorkspaceStore, case_id: str, modality: str):
    pid = store.data.get("active_provider_id", "mock")
    prov = next((p for p in store.data["providers"] if p["id"] == pid), None)
    if not prov or pid == "mock" or prov.get("base_url", "").startswith("mock://"):
        return MockVLMClient(case_id, modality)
    return OpenAICompatibleVLMClient(
        base_url=prov["base_url"],
        model_name=prov["model_name"],
        api_key=str(prov.get("api_key", "")),
        temperature=float(store.data["runtime"].get("temperature", 0.1)),
        timeout=180,
    )


def _get_samples_dir(work_dir: Path) -> Path:
    d = work_dir / "data" / "samples"
    if not (d / "manifest.json").exists():
        generate_all_cases(d)
    return d


def create_studio_server(host: str = "127.0.0.1", port: int = 8088, work_dir: Path | None = None) -> ThreadingHTTPServer:
    wd = work_dir or (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd())
    store = WorkspaceStore(wd)
    db = Database(get_default_db_path(wd))
    seed_database(db, profiles_yaml_path=PKG_ROOT / "configs" / "specialty_profiles.yaml")
    auth_svc = AuthService(db)
    chat_store = ChatStore(db)

    traj_dir = wd / "logs" / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    inference_svc = InferenceService(max_workers=2)

    _volume_cache: Dict[str, VolumeCase] = {}
    _volume_cache_order: List[str] = []
    _video_cache: Dict[str, VideoCase] = {}
    _video_cache_order: List[str] = []
    _wsi_cache: Dict[str, WSICase] = {}
    _wsi_cache_order: List[str] = []

    def _resolve_case_path(body: Dict[str, Any]) -> tuple[Path, str, str]:
        custom_path = str(body.get("custom_path", "")).strip()
        if custom_path:
            fp = Path(custom_path)
            mod = str(body.get("modality", "")) or ""
            return fp, fp.stem, mod
        samples_dir = _get_samples_dir(wd)
        samples = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
        item = next((s for s in samples if s["case_id"] == body.get("sample_id")), samples[0])
        return samples_dir / item["file_path"], item["case_id"], item["modality"]

    def _get_cached_volume(fpath: Path) -> VolumeCase:
        key = str(fpath.resolve())
        if key in _volume_cache:
            return _volume_cache[key]
        vc = VolumeCase(fpath)
        _volume_cache[key] = vc
        _volume_cache_order.append(key)
        max_keep = 1 if store.data.get("runtime", {}).get("low_spec_mode", True) else 3
        while len(_volume_cache_order) > max_keep:
            _volume_cache.pop(_volume_cache_order.pop(0), None)
            gc.collect()
        return vc

    def _get_cached_video(fpath: Path) -> VideoCase:
        key = str(fpath.resolve())
        if key in _video_cache:
            return _video_cache[key]
        vc = VideoCase(fpath)
        _video_cache[key] = vc
        _video_cache_order.append(key)
        if len(_video_cache_order) > 3:
            _video_cache.pop(_video_cache_order.pop(0), None)
        return vc

    def _get_cached_wsi(fpath: Path) -> WSICase:
        key = str(fpath.resolve())
        if key in _wsi_cache:
            return _wsi_cache[key]
        wc = WSICase(fpath)
        _wsi_cache[key] = wc
        _wsi_cache_order.append(key)
        if len(_wsi_cache_order) > 3:
            _wsi_cache.pop(_wsi_cache_order.pop(0), None)
        return wc

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(
            self,
            obj: Any,
            status: int = 200,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            try:
                parsed = json.loads(raw)
            except Exception:
                self._send_json({"error": "请求体不是合法 JSON"}, status=400)
                return None
            if not isinstance(parsed, dict):
                self._send_json({"error": "请求体必须为 JSON 对象"}, status=400)
                return None
            return parsed

        def _resolve_user_id(self, require_auth: bool = False) -> Optional[str]:
            token = auth_svc.extract_token(self.headers)
            if token:
                session = auth_svc.get_session(self.headers)
                if session is None:
                    self._send_json({"error": "登录会话无效或已过期", "code": "UNAUTHORIZED"}, status=401)
                    return None
                return session.user_id
            if require_auth:
                self._send_json({"error": "请先登录", "code": "UNAUTHORIZED"}, status=401)
                return None
            return DEFAULT_DEMO_USER_ID

        def _send_static_file(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self._send_json({"error": f"Static asset not found: {file_path.name}"}, status=404)
                return
            if file_path.name == "index.html":
                ver = _frontend_asset_hash()
                html_text = file_path.read_text(encoding="utf-8")
                html_text = html_text.replace('href="/static/styles.css"', f'href="/static/styles.css?v={ver}"')
                html_text = html_text.replace('src="/static/app.js"', f'src="/static/app.js?v={ver}"')
                raw = html_text.encode("utf-8")
            else:
                raw = file_path.read_bytes()
            mime = _STATIC_MIME.get(file_path.suffix.lower(), "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            qs = parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}

            if clean_path == "/api/auth/session":
                session = auth_svc.get_session(self.headers)
                if session is None:
                    self._send_json({"authenticated": False, "user": None})
                else:
                    self._send_json(
                        {
                            "authenticated": True,
                            "sessionId": session.session_id,
                            "expiresAt": session.expires_at,
                            "user": {"id": session.user_id, "email": session.email, "name": session.name},
                        }
                    )
                return

            if clean_path == "/api/chats":
                uid = self._resolve_user_id(require_auth=True)
                if uid is None:
                    return
                chats = [c.to_dict() for c in chat_store.list_chats(uid)]
                self._send_json({"chats": chats})
                return

            if clean_path.startswith("/api/chats/"):
                uid = self._resolve_user_id(require_auth=True)
                if uid is None:
                    return
                chat_id = clean_path[len("/api/chats/") :].strip("/")
                try:
                    chat = chat_store.get_chat(uid, chat_id)
                    msgs = chat_store.get_history(chat_id)
                    self._send_json({"chat": chat.to_dict(), "messages": msgs})
                except ChatStoreError as exc:
                    self._send_json({"error": exc.message, "code": exc.code}, status=exc.status)
                return

            if clean_path == "/api/traces":
                uid = self._resolve_user_id(require_auth=True)
                if uid is None:
                    return
                cid = (qs.get("chatId") or [None])[0]
                if cid:
                    try:
                        chat_store.get_chat(uid, cid)
                    except ChatStoreError as exc:
                        self._send_json({"error": exc.message, "code": exc.code}, status=exc.status)
                        return
                traces = chat_store.list_turn_traces(uid, chat_id=cid)
                self._send_json({"traces": traces})
                return

            if clean_path == "/api/medsam2/status":
                from med_harness.adapters.medsam2_adapter import MedSAM2Adapter

                msam = MedSAM2Adapter()
                self._send_json({"status": "ok", **msam.load(), "adapter_status": msam.status().__dict__})
                return

            if clean_path == "/api/slicer/status":
                exe = detect_slicer_executable()
                self._send_json({"installed": bool(exe), "slicer_exe": exe})
                return

            if clean_path == "/api/state":
                samples_dir = _get_samples_dir(wd)
                samples = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
                self._send_json({"settings": store.data, "samples": samples, "adapters": get_all_adapter_statuses()})
                return

            if clean_path == "/api/trajectories":
                days_raw = qs.get("days", [None])[0]
                max_days = float(days_raw) if days_raw not in (None, "", "all") else None
                now_ts = time.time()
                items: List[Dict[str, Any]] = []
                files_out: List[str] = []

                for p in sorted(traj_dir.glob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True):
                    mtime = p.stat().st_mtime
                    age_days = max(0.0, (now_ts - mtime) / 86400.0)
                    if max_days is not None and age_days > max_days:
                        continue
                    case_id = p.stem.split("_202")[0]
                    modality = "-"
                    primary_diag = "-"
                    tool_calls = 0
                    try:
                        for line in p.read_text(encoding="utf-8").splitlines():
                            if not line.strip():
                                continue
                            ev = json.loads(line)
                            etype = ev.get("event")
                            if etype == "overview_loaded":
                                meta = ev.get("meta") or {}
                                if meta.get("case_id"):
                                    case_id = str(meta["case_id"])
                                if meta.get("modality"):
                                    modality = str(meta["modality"])
                            elif etype == "tool_call":
                                tool_calls += 1
                            elif etype == "final_report":
                                rep = ev.get("report") or {}
                                if rep.get("case_id"):
                                    case_id = str(rep["case_id"])
                                if rep.get("modality"):
                                    modality = str(rep["modality"])
                                if rep.get("primary_diagnosis"):
                                    primary_diag = str(rep["primary_diagnosis"])
                    except Exception:
                        pass
                    files_out.append(p.name)
                    items.append(
                        {
                            "filename": p.name,
                            "case_id": case_id,
                            "modality": modality,
                            "primary_diagnosis": primary_diag,
                            "tool_calls": tool_calls,
                            "mtime": round(mtime, 3),
                            "formatted_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)),
                            "age_days": round(age_days, 2),
                            "within_7_days": age_days <= 7.0,
                        }
                    )
                self._send_json({"files": files_out, "items": items, "days_filter": max_days})
                return

            if clean_path.startswith("/static/"):
                asset_name = Path(clean_path[len("/static/") :]).name
                self._send_static_file(FRONTEND_DIR / asset_name)
                return

            if clean_path in ("/", "/index.html"):
                self._send_static_file(FRONTEND_DIR / "index.html")
                return
            self._send_static_file(FRONTEND_DIR / "index.html")

        def do_POST(self) -> None:
            body = self._read_json_body()
            if body is None:
                return
            try:
                if self.path == "/api/auth/sign-up":
                    try:
                        ses = auth_svc.sign_up(
                            email=str(body.get("email", "")),
                            password=str(body.get("password", "")),
                            name=str(body.get("name", "")),
                            ip_address=self.client_address[0] if self.client_address else None,
                            user_agent=self.headers.get("User-Agent"),
                        )
                    except AuthError as exc:
                        self._send_json({"error": exc.message, "code": exc.code}, status=exc.status)
                        return
                    self._send_json(
                        {
                            "token": ses.token,
                            "sessionId": ses.session_id,
                            "expiresAt": ses.expires_at,
                            "user": {"id": ses.user_id, "email": ses.email, "name": ses.name},
                        },
                        status=201,
                        extra_headers={"Set-Cookie": f"{SESSION_COOKIE_NAME}={ses.token}; Path=/; HttpOnly; SameSite=Lax"},
                    )
                    return

                if self.path == "/api/auth/sign-in":
                    try:
                        ses = auth_svc.sign_in(
                            email=str(body.get("email", "")),
                            password=str(body.get("password", "")),
                            ip_address=self.client_address[0] if self.client_address else None,
                            user_agent=self.headers.get("User-Agent"),
                        )
                    except AuthError as exc:
                        self._send_json({"error": exc.message, "code": exc.code}, status=exc.status)
                        return
                    self._send_json(
                        {
                            "token": ses.token,
                            "sessionId": ses.session_id,
                            "expiresAt": ses.expires_at,
                            "user": {"id": ses.user_id, "email": ses.email, "name": ses.name},
                        },
                        status=200,
                        extra_headers={"Set-Cookie": f"{SESSION_COOKIE_NAME}={ses.token}; Path=/; HttpOnly; SameSite=Lax"},
                    )
                    return

                if self.path == "/api/auth/sign-out":
                    tok = auth_svc.extract_token(self.headers)
                    if tok:
                        auth_svc.sign_out(tok)
                    self._send_json(
                        {"status": "signed_out"},
                        extra_headers={"Set-Cookie": f"{SESSION_COOKIE_NAME}=; Path=/; HttpOnly; Max-Age=0"},
                    )
                    return

                if self.path == "/api/messages":
                    uid = self._resolve_user_id(require_auth=True)
                    if uid is None:
                        return
                    text = str(body.get("text", "")).strip()
                    if not text:
                        self._send_json({"error": "text 必须为非空字符串", "code": "INVALID_INPUT"}, status=400)
                        return
                    chat_id = str(body.get("chatId", "")).strip() or None
                    keep = int(body.get("keep", 6))
                    compress_threshold = int(body["compressThreshold"]) if body.get("compressThreshold") is not None else None

                    # 在建立 SSE 之前先做归属与忙锁预检，确保 403 / 404 / 409 返回规范 HTTP 状态码
                    if chat_id:
                        try:
                            rec = chat_store.get_chat(uid, chat_id)
                            if rec.running:
                                self._send_json({"error": "当前会话正在处理中", "code": "CHAT_BUSY"}, status=409)
                                return
                        except ChatStoreError as exc:
                            self._send_json({"error": exc.message, "code": exc.code}, status=exc.status)
                            return

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True

                    sse = SerialSSEEmitter(self.wfile.write, self.wfile.flush)
                    pid = store.data.get("active_provider_id", "mock")
                    client = _build_client_from_store(store, "chat_turn", "ct_3d")

                    def _run_chat_agent(history_msgs: List[Dict[str, Any]], on_data) -> Dict[str, Any]:
                        if pid == "mock" or isinstance(client, MockVLMClient):
                            user_turns = [m["content"] for m in history_msgs if m.get("role") == "user"]
                            prev_hint = f"（已记住此前 {len(user_turns) - 1} 轮提问）" if len(user_turns) > 1 else ""
                            reply_text = f"[Med-Harness Mock] 已收到：「{text}」{prev_hint}"
                            for i in range(0, len(reply_text), 8):
                                on_data(reply_text[i : i + 8])
                            return {
                                "content": reply_text,
                                "finish_reason": "stop",
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "steps": 1,
                                "tool_chain": [],
                            }
                        full_msgs = [{"role": "system", "content": store.data["system_prompt"]}] + history_msgs
                        resp = client.chat(full_msgs, on_content=on_data)
                        return {
                            "content": resp.content or "",
                            "finish_reason": resp.finish_reason or "stop",
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "steps": 1,
                            "tool_chain": [],
                        }

                    try:
                        message_turn(
                            chat_store=chat_store,
                            user_id=uid,
                            text=text,
                            chat_id=chat_id,
                            emit=sse.emit,
                            run_agent_fn=_run_chat_agent,
                            summarizer_fn=getattr(client, "call_once", None),
                            keep=keep,
                            compress_threshold=compress_threshold,
                        )
                    except ChatStoreError as exc:
                        sse.emit("error", {"code": exc.code, "message": exc.message})
                    except Exception as exc:
                        sse.emit("error", {"message": mask_sensitive_text(str(exc))})
                    return

                if self.path == "/api/medsam2/segment":
                    from med_harness.adapters.medsam2_adapter import MedSAM2Adapter, render_mask_overlay_b64

                    fpath, case_id, mod = _resolve_case_path(body)
                    vc = _get_cached_volume(fpath)
                    nz, ny, nx = vc.shape
                    bbox_norm = body.get("bbox_norm")
                    if not bbox_norm or len(bbox_norm) != 4:
                        self._send_json({"error": "请提供有效的 bbox_norm ([x1, y1, x2, y2], 0-1000)"}, status=400)
                        return
                    sl_idx = max(0, min(nz - 1, int(body.get("slice_index", nz // 2))))
                    preset = str(body.get("window_preset", "lung" if mod == "ct_3d" else "default"))
                    bbox_px = [
                        int(round(float(bbox_norm[0]) / 1000.0 * max(1, nx - 1))),
                        int(round(float(bbox_norm[1]) / 1000.0 * max(1, ny - 1))),
                        int(round(float(bbox_norm[2]) / 1000.0 * max(1, nx - 1))),
                        int(round(float(bbox_norm[3]) / 1000.0 * max(1, ny - 1))),
                    ]
                    msam = MedSAM2Adapter(checkpoint_path=body.get("checkpoint_path") or None)
                    mask_3d, seg_res, extra = msam.segment_3d_volume_with_box(
                        volume_zyx=vc.volume,
                        spacing_zyx_mm=vc.spacing,
                        bbox_px=bbox_px,
                        anchor_slice_z=sl_idx,
                        window_preset=preset,
                        origin_xyz=vc.origin,
                        direction=vc.direction,
                        coordinate_system=vc.coordinate_system,
                        source_volume_id=case_id,
                        is_hu=(mod == "ct_3d"),
                    )
                    sl_u8 = vc.get_slice_2d("axial", sl_idx, preset)
                    overlay_b64 = render_mask_overlay_b64(sl_u8, mask_3d[sl_idx], bbox_px=bbox_px, out_size=512)
                    self._send_json(
                        {
                            "status": "ok",
                            "case_id": case_id,
                            "slice_index": sl_idx,
                            "segmentation": seg_res.to_dict(),
                            "lesion_metrics": extra,
                            "mask_overlay_b64": overlay_b64,
                        }
                    )
                    return

                if self.path == "/api/slicer/export-roi":
                    fpath, case_id, _mod = _resolve_case_path(body)
                    vc = _get_cached_volume(fpath)
                    evidences = list(body.get("evidences") or [])
                    if not evidences:
                        self._send_json({"error": "evidences 不能为空"}, status=400)
                        return
                    slicer_dir = wd / "exports" / "3d_slicer"
                    out_mrk = slicer_dir / f"{case_id}_lesion.mrk.json"
                    doc = export_evidences_to_slicer_mrk_json(
                        evidences,
                        volume_case=vc,
                        lesion_profile=body.get("lesion_profile"),
                        out_path=out_mrk,
                    )
                    self._send_json({"status": "ok", "case_id": case_id, "mrk_json_path": str(out_mrk), "mrk_json": doc})
                    return

                if self.path == "/api/slicer/import-roi":
                    fpath, case_id, mod = _resolve_case_path(body)
                    mrk_src = body.get("mrk_json") or body.get("mrk_path")
                    if not mrk_src:
                        self._send_json({"error": "请提供 mrk_json 内容或 mrk_path 文件路径"}, status=400)
                        return
                    vc = _get_cached_volume(fpath)
                    rois = import_slicer_mrk_json(mrk_src, vc)
                    entry = build_manifest_entry_from_slicer(
                        case_id=case_id,
                        modality=mod or "ct_3d",
                        file_path=fpath,
                        mrk_source=mrk_src,
                        gt_diagnosis=str(body.get("gt_diagnosis", "")),
                    )
                    self._send_json({"status": "ok", "case_id": case_id, "rois": rois, "manifest_entry": entry})
                    return

                if self.path == "/api/slicer/launch":
                    fpath, case_id, _mod = _resolve_case_path(body)
                    vc = _get_cached_volume(fpath)
                    evidences = list(body.get("evidences") or [])
                    res = launch_in_slicer(
                        vc,
                        evidences,
                        export_dir=wd / "exports" / "3d_slicer",
                        case_id=case_id,
                        lesion_profile=body.get("lesion_profile"),
                        slicer_exe=body.get("slicer_exe") or None,
                    )
                    self._send_json({"status": "ok", **res})
                    return

                if self.path == "/api/save-settings":
                    store.save(body)
                    self._send_json({"status": "saved"})
                    return

                if self.path == "/api/upload-case":
                    files = body.get("files") or []
                    if not files:
                        self._send_json({"error": "未收到上传文件"}, status=400)
                        return
                    up_root = wd / "data" / "uploads" / f"case_{int(time.time())}"
                    up_root.mkdir(parents=True, exist_ok=True)
                    saved_files = []
                    for item in files:
                        fname = Path(str(item.get("name", "upload.bin"))).name
                        raw_bytes = base64.b64decode(item["data_b64"])
                        dst = up_root / fname
                        dst.write_bytes(raw_bytes)
                        saved_files.append(dst)

                    dcm_count = sum(1 for p in saved_files if p.suffix.lower() == ".dcm")
                    if dcm_count > 1:
                        target_path = up_root
                        display_name = f"{up_root.name} ({dcm_count} 张 DICOM 切片序列)"
                        modality, prof_key = "ct_3d", "ct_lung_nodule"
                        bp_label = display_name
                    else:
                        target_path = saved_files[0]
                        modality, disease_cat, triage_ev = auto_triage_file(target_path)
                        mod_to_prof = {
                            "ct_3d": "ct_lung_nodule",
                            "mri_3d": "mri_brain_lesion",
                            "ultrasound": "ultrasound_mass",
                            "dynamic_video": "us_dynamic_lesion",
                            "wsi_pathology": "wsi_nuclear_atypia",
                        }
                        prof_key = str(triage_ev.get("suggested_profile") or mod_to_prof.get(modality, "ct_lung_nodule"))
                        bp_label = str(triage_ev.get("body_part_label") or disease_cat)
                        display_name = f"{target_path.name} -> 自动识别：{bp_label}"

                    self._send_json(
                        {
                            "status": "ok",
                            "saved_path": str(target_path),
                            "display_name": display_name,
                            "modality": modality,
                            "suggested_profile": prof_key,
                            "body_part_label": bp_label,
                        }
                    )
                    return

                if self.path == "/api/ping-model":
                    t0 = time.perf_counter()
                    pid = body.get("provider_id", "mock")
                    if pid == "mock" or str(body.get("base_url", "")).startswith("mock://"):
                        self._send_json({"status": "ok", "model": "mock-vlm", "latency_ms": 1.0, "reply": "OK (离线模拟模式正常)"})
                        return
                    client = OpenAICompatibleVLMClient(
                        base_url=str(body.get("base_url", "")),
                        model_name=str(body.get("model_name", "")),
                        api_key=str(body.get("api_key", "")),
                        temperature=0.1,
                        timeout=30,
                    )
                    resp = client.chat([{"role": "user", "content": "请仅回复 OK 表示连通成功"}])
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    self._send_json({"status": "ok", "model": client.model_name, "latency_ms": ms, "reply": resp.content})
                    return

                if self.path == "/api/direct-chat":
                    t0 = time.perf_counter()
                    pid = store.data.get("active_provider_id", "mock")
                    prov = next((p for p in store.data["providers"] if p["id"] == pid), store.data["providers"][0])
                    msgs = [{"role": "system", "content": store.data["system_prompt"]}] + list(body.get("messages") or [])
                    if pid == "mock":
                        last_q = msgs[-1]["content"] if msgs else ""
                        reply = f"[Mock 模式回复] 已收到问题：「{last_q}」。如需真实大模型推理，请在【系统设置】中激活 DeepSeek / Qwen-VL / Gemini 并填写 API Key。"
                        self._send_json({"model": "mock-vlm", "latency_ms": 2.0, "reply": reply})
                        return
                    client = _build_client_from_store(store, "direct_chat", "ct_3d")
                    resp = client.chat(msgs)
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    self._send_json({"model": prov["model_name"], "latency_ms": ms, "reply": resp.content or ""})
                    return

                if self.path == "/api/trajectory-detail":
                    from med_harness.reporting import (
                        build_lesion_clinical_profile,
                        generate_medical_report_html,
                        generate_medical_report_markdown,
                    )

                    fname = Path(str(body.get("filename", ""))).name
                    fpath = traj_dir / fname
                    if not fpath.exists():
                        self._send_json({"error": "Trajectory file not found"}, status=404)
                        return
                    events = [json.loads(line) for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
                    final_ev = next((e for e in reversed(events) if e.get("event") == "final_report"), None)
                    tool_evs = [e for e in events if e.get("event") == "tool_call"]
                    report_dict = (final_ev or {}).get("report")
                    lesion_profile = None
                    med_md = ""
                    med_html = ""
                    if isinstance(report_dict, dict):
                        lesion_profile = report_dict.get("lesion_profile") or build_lesion_clinical_profile(
                            report_dict, step_traces=tool_evs
                        )
                        med_md = generate_medical_report_markdown(report_dict, lesion_profile)
                        med_html = generate_medical_report_html(report_dict, lesion_profile)
                    self._send_json(
                        {
                            "filename": fname,
                            "events": events,
                            "report": report_dict,
                            "lesion_profile": lesion_profile,
                            "tool_calls": len(tool_evs),
                            "latency_ms": (final_ev or {}).get("latency_ms", 0.0),
                            "visual_tokens": (final_ev or {}).get("total_visual_tokens", 0),
                            "medical_report_markdown": med_md,
                            "medical_report_html": med_html,
                        }
                    )
                    return

                if self.path == "/api/volume-meta":
                    fpath, case_id, mod = _resolve_case_path(body)
                    try:
                        vc = _get_cached_volume(fpath)
                        z, y, x = vc.shape
                        if z <= 1 and y <= 1:
                            self._send_json({"is_volume": False, "case_id": case_id, "modality": mod})
                            return
                        self._send_json(
                            {
                                "is_volume": True,
                                "case_id": case_id,
                                "modality": mod or str(vc.dicom_metadata.get("Modality", "ct_3d")).lower(),
                                "shape_zyx": [z, y, x],
                                "spacing_zyx": [round(float(v), 3) for v in vc.spacing],
                                "planes": {"axial": z, "coronal": y, "sagittal": x},
                                "windows": list(WINDOW_PRESETS.keys()),
                            }
                        )
                    except Exception:
                        self._send_json({"is_volume": False, "case_id": case_id, "modality": mod})
                    return

                if self.path == "/api/volume-mpr":
                    from med_harness.spatial.coordinate_transform import CoordinateTransformer
                    from med_harness.spatial.geometry import VolumeGeometry

                    fpath, case_id, mod = _resolve_case_path(body)
                    vc = _get_cached_volume(fpath)
                    nz, ny, nx = vc.shape
                    ix = max(0, min(nx - 1, int(body.get("ix", nx // 2))))
                    iy = max(0, min(ny - 1, int(body.get("iy", ny // 2))))
                    iz = max(0, min(nz - 1, int(body.get("iz", nz // 2))))
                    window_preset = str(body.get("window_preset", "lung" if mod == "ct_3d" else "default"))
                    default_mpr_sz = 256 if store.data.get("runtime", {}).get("low_spec_mode", True) else 360
                    size = max(160, min(512, int(body.get("size", default_mpr_sz))))
                    ww = float(body["ww"]) if body.get("ww") not in (None, "") else None
                    wl = float(body["wl"]) if body.get("wl") not in (None, "") else None

                    def_ww, def_wl = WINDOW_PRESETS.get(window_preset, WINDOW_PRESETS["default"])
                    eff_ww = ww if (ww is not None and ww > 1.0) else def_ww
                    eff_wl = wl if wl is not None else def_wl

                    sl_ax = vc.get_slice_2d("axial", iz, window_preset, ww=ww, wl=wl)
                    sl_co = vc.get_slice_2d("coronal", iy, window_preset, ww=ww, wl=wl)
                    sl_sa = vc.get_slice_2d("sagittal", ix, window_preset, ww=ww, wl=wl)

                    ax_img = Image.fromarray(sl_ax).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                    co_img = Image.fromarray(sl_co).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                    sa_img = Image.fromarray(sl_sa).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)

                    geom = VolumeGeometry(
                        shape=vc.shape,
                        spacing=vc.spacing,
                        origin=vc.origin,
                        direction=vc.direction,
                        coordinate_system=vc.coordinate_system,
                    )
                    px, py, pz = CoordinateTransformer().voxel_to_physical((ix, iy, iz), geom, check_bounds=False)
                    hu_val = round(float(vc.volume[iz, iy, ix]), 1)

                    self._send_json(
                        {
                            "case_id": case_id,
                            "modality": mod or "ct_3d",
                            "shape_zyx": [nz, ny, nx],
                            "spacing_zyx": [round(float(v), 3) for v in vc.spacing],
                            "voxel_xyz": [ix, iy, iz],
                            "physical_mm": [round(px, 2), round(py, 2), round(pz, 2)],
                            "coordinate_system": vc.coordinate_system,
                            "hu_value": hu_val,
                            "window_preset": window_preset,
                            "ww": round(float(eff_ww), 1),
                            "wl": round(float(eff_wl), 1),
                            "axial_b64": encode_pil_base64(ax_img),
                            "coronal_b64": encode_pil_base64(co_img),
                            "sagittal_b64": encode_pil_base64(sa_img),
                        }
                    )
                    return

                if self.path == "/api/volume-slice":
                    fpath, case_id, _mod = _resolve_case_path(body)
                    vc = _get_cached_volume(fpath)
                    plane = str(body.get("plane", "axial")).lower()
                    if plane not in ("axial", "coronal", "sagittal"):
                        plane = "axial"
                    window_preset = str(body.get("window_preset", "default"))
                    dim_len = {"axial": vc.shape[0], "coronal": vc.shape[1], "sagittal": vc.shape[2]}[plane]
                    idx = max(0, min(dim_len - 1, int(body.get("index", dim_len // 2))))
                    size = max(128, min(768, int(body.get("size", 512))))
                    ww = float(body["ww"]) if body.get("ww") not in (None, "") else None
                    wl = float(body["wl"]) if body.get("wl") not in (None, "") else None
                    sl = vc.get_slice_2d(plane, idx, window_preset, ww=ww, wl=wl)
                    h, w = sl.shape
                    pil_img = Image.fromarray(sl).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                    self._send_json(
                        {
                            "case_id": case_id,
                            "plane": plane,
                            "index": idx,
                            "max_index": dim_len - 1,
                            "total_slices": dim_len,
                            "window_preset": window_preset,
                            "orig_size": [int(w), int(h)],
                            "image_b64": encode_pil_base64(pil_img),
                        }
                    )
                    return

                if self.path == "/api/video-meta":
                    fpath, case_id, mod = _resolve_case_path(body)
                    if mod not in ("dynamic_video", "") and fpath.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
                        self._send_json({"is_video": False, "case_id": case_id})
                        return
                    try:
                        vc = _get_cached_video(fpath)
                        self._send_json(
                            {
                                "is_video": True,
                                "case_id": case_id,
                                "num_frames": vc.num_frames,
                                "fps": round(float(vc.fps), 2),
                                "frame_size": list(vc.frame_size),
                            }
                        )
                    except Exception:
                        self._send_json({"is_video": False, "case_id": case_id})
                    return

                if self.path == "/api/video-frame":
                    fpath, case_id, _mod = _resolve_case_path(body)
                    vc = _get_cached_video(fpath)
                    idx = max(0, min(vc.num_frames - 1, int(body.get("index", 0))))
                    size = max(128, min(768, int(body.get("size", 512))))
                    fr = vc.frames[idx]
                    pil_img = Image.fromarray(fr).resize((size, size), Image.Resampling.BILINEAR)
                    self._send_json(
                        {
                            "case_id": case_id,
                            "index": idx,
                            "num_frames": vc.num_frames,
                            "fps": round(float(vc.fps), 2),
                            "timestamp_sec": round(idx / max(float(vc.fps), 1e-3), 2),
                            "mean_luma": round(float(fr.mean()), 2),
                            "image_b64": encode_pil_base64(pil_img),
                        }
                    )
                    return

                if self.path == "/api/wsi-meta":
                    fpath, case_id, mod = _resolve_case_path(body)
                    if mod not in ("wsi_pathology", "") and fpath.suffix.lower() not in (".tif", ".tiff", ".svs", ".ndpi", ".mrxs"):
                        self._send_json({"is_wsi": False, "case_id": case_id})
                        return
                    try:
                        wc = _get_cached_wsi(fpath)
                        ov = wc.render_overview(out_size=512)
                        self._send_json(
                            {
                                "is_wsi": True,
                                "case_id": case_id,
                                "max_level": wc.max_level,
                                "level_dimensions": [list(d) for d in wc.level_dimensions],
                                "level_downsamples": wc.level_downsamples,
                                "overview_b64": encode_pil_base64(ov),
                            }
                        )
                    except Exception:
                        self._send_json({"is_wsi": False, "case_id": case_id})
                    return

                if self.path == "/api/wsi-tile":
                    fpath, case_id, _mod = _resolve_case_path(body)
                    wc = _get_cached_wsi(fpath)
                    level = max(0, min(wc.max_level, int(body.get("level", 0))))
                    cx = max(0, min(1000, int(body.get("center_x_norm", 500))))
                    cy = max(0, min(1000, int(body.get("center_y_norm", 500))))
                    tile_size = max(224, min(640, int(body.get("tile_size", 448))))
                    tile, meta = wc.read_tile(level=level, center_x_norm=cx, center_y_norm=cy, tile_size=tile_size)
                    self._send_json(
                        {
                            "case_id": case_id,
                            "center_x_norm": cx,
                            "center_y_norm": cy,
                            "meta": meta,
                            "image_b64": encode_pil_base64(tile),
                        }
                    )
                    return

                if self.path == "/api/tasks/submit":
                    prof = store.data["profiles"].get(body.get("profile_key"))
                    if not prof:
                        self._send_json({"error": "未找到所选专病模板"}, status=400)
                        return
                    fpath, case_id, modality = _resolve_case_path(body)
                    if not modality:
                        modality = prof["modality"]
                    rt = store.data["runtime"]
                    pl = store.data["plugins"]
                    user_q = str(body.get("user_query", "")).strip() or None
                    timeout_s = float(body.get("timeout_seconds", 180.0))

                    def _bg_job() -> Dict[str, Any]:
                        sb = CaseSandbox(case_id, modality, fpath, overview_size=rt["overview_size"], roi_size=rt["roi_size"])
                        client = _build_client_from_store(store, case_id, modality)
                        harness = MedHarness(
                            model_plugin=client,
                            guard_plugin=AntiHallucinationGuardPlugin() if pl["anti_hallucination_guard"] else NoOpGuardPlugin(),
                            budget_plugin=VisualMemoryBudget(rt["max_images_in_context"]),
                            trajectory_plugin=JSONLTrajectoryLogger(traj_dir, case_id) if pl["jsonl_trajectory_logger"] else None,
                            max_steps=rt["max_steps"],
                            prune_after_commit=pl["visual_token_pruning"],
                            text_only_mode=bool(
                                pl.get("text_only_quant_mode", False)
                                or store.data.get("active_provider_id") == "deepseek"
                                or "deepseek" in str(getattr(client, "base_url", "")).lower()
                            ),
                            minimal_tools=prof["allowed_tools"] if pl["minimal_tool_locking"] else None,
                            specialty_instruction=f"{store.data['system_prompt']}\n\n{prof['focused_instruction']}",
                        )
                        m = harness.run(sb, user_query=user_q)
                        return {
                            "case_id": case_id,
                            "modality": modality,
                            "tool_calls": m.tool_calls_count,
                            "latency_ms": m.latency_ms,
                            "visual_tokens": m.visual_tokens_used,
                            "finish_reason": m.finish_reason,
                            "task_state": m.task_state,
                            "report": dump_report(m.report),
                        }

                    rec = inference_svc.submit_case_task(_bg_job, timeout_seconds=timeout_s, max_retries=1)
                    self._send_json(rec.to_dict())
                    return

                if self.path == "/api/tasks/status":
                    tid = str(body.get("task_id", "")).strip()
                    if not tid:
                        self._send_json({"tasks": list(inference_svc.list_tasks())})
                        return
                    st = inference_svc.get_task(tid)
                    if st is None:
                        self._send_json({"error": f"任务不存在: {tid}"}, status=404)
                        return
                    self._send_json(st)
                    return

                if self.path == "/api/tasks/cancel":
                    tid = str(body.get("task_id", "")).strip()
                    self._send_json(inference_svc.cancel_task(tid))
                    return

                if self.path == "/api/cleanup-uploads":
                    keep_n = int(body.get("keep_recent", 5))
                    res = cleanup_temp_uploads(wd / "data" / "uploads", keep_recent=keep_n)
                    self._send_json({"status": "ok", **res})
                    return

                if self.path == "/api/run-self-test":
                    self._send_json(run_builtin_self_test())
                    return

                if self.path == "/api/eval-suite":
                    eval_mode = str(body.get("eval_mode", "mock_demo")).strip()
                    if eval_mode not in ("mock_demo", "real_eval"):
                        self._send_json({"error": f"不支持的评测模式: {eval_mode}"}, status=400)
                        return
                    samples_dir = _get_samples_dir(wd)
                    manifest_path = samples_dir / "manifest.json"
                    api_config = None
                    if eval_mode == "real_eval":
                        pid = store.data.get("active_provider_id", "mock")
                        prov = next((p for p in store.data["providers"] if p["id"] == pid), None)
                        if not prov or pid == "mock" or str(prov.get("base_url", "")).startswith("mock://"):
                            self._send_json(
                                {"error": "当前处于离线 Mock 模式，禁止运行 real_eval。请先在【系统设置】中切换并保存真实大模型 API 配置。"},
                                status=400,
                            )
                            return
                        api_config = {
                            "base_url": prov["base_url"],
                            "model_name": prov["model_name"],
                            "api_key": prov.get("api_key", ""),
                            "temperature": float(store.data["runtime"].get("temperature", 0.1)),
                            "timeout": 180,
                        }
                    report = run_evaluation_suite(
                        manifest_path=manifest_path,
                        eval_mode=eval_mode,  # type: ignore[arg-type]
                        out_dir=wd / "reports",
                        api_config=api_config,
                        max_steps=int(store.data["runtime"].get("max_steps", 6)),
                    )
                    self._send_json(report)
                    return

                if self.path == "/api/run-case-stream":
                    uid = self._resolve_user_id(require_auth=False)
                    if uid is None:
                        return
                    req_chat_id = str(body.get("chatId", "")).strip() or None
                    if req_chat_id:
                        try:
                            rec = chat_store.get_chat(uid, req_chat_id)
                            if rec.running:
                                self._send_json({"error": "当前会话正在处理中", "code": "CHAT_BUSY"}, status=409)
                                return
                        except ChatStoreError as exc:
                            self._send_json({"error": exc.message, "code": exc.code}, status=exc.status)
                            return

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True

                    sse = SerialSSEEmitter(self.wfile.write, self.wfile.flush)
                    active_chat_id: Optional[str] = None

                    try:
                        prof = store.data["profiles"].get(body.get("profile_key"))
                        if not prof:
                            sse.emit("error", {"error": "未找到所选专病模板"})
                            return
                        custom_path = str(body.get("custom_path", "")).strip()
                        if custom_path:
                            fpath = Path(custom_path)
                            case_id = fpath.stem
                            modality = prof["modality"]
                        else:
                            samples_dir = _get_samples_dir(wd)
                            samples = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
                            item = next((s for s in samples if s["case_id"] == body.get("sample_id")), samples[0])
                            fpath = samples_dir / item["file_path"]
                            case_id = item["case_id"]
                            modality = item["modality"]

                        user_query = str(body.get("user_query", "")).strip() or f"请精细化诊断病例 {case_id}"
                        active_chat_id = req_chat_id or chat_store.open_chat(
                            user_id=uid,
                            title=f"{case_id}: {user_query[:24]}",
                            case_id=case_id,
                            modality=modality,
                        )
                        chat_store.lock_chat(active_chat_id)
                        # 工程规则 9：首帧立刻回 chatId
                        sse.emit("chat", {"chatId": active_chat_id, "case_id": case_id, "modality": modality})

                        prior_history = chat_store.get_history(active_chat_id)
                        chat_store.append_message(active_chat_id, {"role": "user", "content": user_query})

                        rt = store.data["runtime"]
                        pl = store.data["plugins"]
                        chat_mode = str(body.get("chat_mode", "agent_case"))
                        if chat_mode == "unified_all" and not custom_path:
                            samples_dir = _get_samples_dir(wd)
                            all_samples = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
                            items_list = [(s["modality"], samples_dir / s["file_path"]) for s in all_samples]
                            case_id = "UNIFIED_5MOD_PATIENT"
                            modality = "unified_all"
                            sb = UnifiedMultiModalSandbox(case_id=case_id, items=items_list, overview_size=rt["overview_size"], roi_size=rt["roi_size"])
                            allowed_tools = None
                            spec_instr = f"{store.data['system_prompt']}\n\n【统一五模态联合诊断模式】你同时拥有 CT/MRI 空间导航、超声/动态时序分析与 WSI 多尺度浏览全部工具，请按需协同调用并整合跨尺度证据输出统一诊断。"
                        else:
                            triage_note = ""
                            if custom_path:
                                fpath = Path(custom_path)
                                modality, disease_cat, triage_ev = auto_triage_file(fpath)
                                triage_note = (
                                    f"\n【自主五类病种分诊结果】内容特征自动判定：模态={modality}，优先归属场景={disease_cat}（依据={json.dumps(triage_ev, ensure_ascii=False)}）。"
                                    f"请你在思考与最终诊断中自主确认本病例究竟属于以下 5 类中的哪一种："
                                    f"1) CT 肺结节/实质占位；2) MRI 颅脑/软组织占位；3) 超声低回声结节；4) 动态造影/搏动强化病变；5) WSI 病理细胞核异型增生，并调用对应工具核验后输出结构化结论。"
                                )
                            sb = UnifiedMultiModalSandbox(case_id=case_id, items=[(modality, fpath)], overview_size=rt["overview_size"], roi_size=rt["roi_size"])
                            allowed_tools = None if chat_mode == "unified_all" else (prof["allowed_tools"] if pl["minimal_tool_locking"] else None)
                            spec_instr = f"{store.data['system_prompt']}\n\n{prof['focused_instruction']}{triage_note}"

                        client = _build_client_from_store(store, case_id, modality)
                        harness = MedHarness(
                            model_plugin=client,
                            guard_plugin=AntiHallucinationGuardPlugin() if pl["anti_hallucination_guard"] else NoOpGuardPlugin(),
                            budget_plugin=VisualMemoryBudget(rt["max_images_in_context"]),
                            trajectory_plugin=JSONLTrajectoryLogger(traj_dir, case_id) if pl["jsonl_trajectory_logger"] else None,
                            max_steps=rt["max_steps"],
                            prune_after_commit=pl["visual_token_pruning"],
                            text_only_mode=bool(
                                pl.get("text_only_quant_mode", False)
                                or store.data.get("active_provider_id") == "deepseek"
                                or "deepseek" in str(getattr(client, "base_url", "")).lower()
                            ),
                            minimal_tools=allowed_tools,
                            specialty_instruction=spec_instr,
                        )
                        m = harness.run(
                            sb,
                            user_query=user_query,
                            event_callback=sse.emit,
                            prior_messages=prior_history,
                            on_content=sse.emit_token,
                        )
                        report_dict = dump_report(m.report)
                        report_json = json.dumps(report_dict, ensure_ascii=False)
                        chat_store.append_message(active_chat_id, {"role": "assistant", "content": report_json})
                        chat_store.record_turn_trace(
                            chat_id=active_chat_id,
                            user_id=uid,
                            case_id=case_id,
                            modality=modality,
                            steps=m.steps_used,
                            tool_chain=[{"step": st["step"], "tool": st["tool"], "latency_ms": st["latency_ms"]} for st in m.step_traces],
                            finish_reason=m.finish_reason,
                            prompt_tokens=m.api_prompt_tokens,
                            completion_tokens=m.api_completion_tokens,
                            visual_tokens=m.visual_tokens_used,
                            latency_ms=m.latency_ms,
                        )
                        sse.emit(
                            "final",
                            {
                                "chatId": active_chat_id,
                                "case_id": case_id,
                                "modality": modality,
                                "tool_calls": m.tool_calls_count,
                                "latency_ms": m.latency_ms,
                                "visual_tokens": m.visual_tokens_used,
                                "api_prompt_tokens": m.api_prompt_tokens,
                                "api_completion_tokens": m.api_completion_tokens,
                                "finish_reason": m.finish_reason,
                                "hallucination_guarded": m.hallucination_guarded,
                                "lesion_profile": m.lesion_profile,
                                "annotated_image_b64": m.annotated_image_b64,
                                "medical_report_markdown": m.medical_report_markdown,
                                "medical_report_html": m.medical_report_html,
                                "report": report_dict,
                            },
                        )
                        sse.emit_done(report_json, extra={"chatId": active_chat_id, "finish_reason": m.finish_reason})
                    except Exception as ex:
                        sse.emit("error", {"error": mask_sensitive_text(str(ex)), "message": mask_sensitive_text(str(ex))})
                    finally:
                        if active_chat_id:
                            chat_store.unlock_chat(active_chat_id)
                    return

                if self.path == "/api/run-case":
                    prof = store.data["profiles"].get(body.get("profile_key"))
                    if not prof:
                        self._send_json({"error": "未找到所选专病模板"}, status=400)
                        return
                    custom_path = str(body.get("custom_path", "")).strip()
                    if custom_path:
                        fpath = Path(custom_path)
                        case_id = fpath.stem
                        modality = prof["modality"]
                    else:
                        samples_dir = _get_samples_dir(wd)
                        samples = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
                        item = next((s for s in samples if s["case_id"] == body.get("sample_id")), samples[0])
                        fpath = samples_dir / item["file_path"]
                        case_id = item["case_id"]
                        modality = item["modality"]

                    rt = store.data["runtime"]
                    pl = store.data["plugins"]
                    sb = CaseSandbox(case_id, modality, fpath, overview_size=rt["overview_size"], roi_size=rt["roi_size"])
                    ov = sb.build_initial_overview()
                    client = _build_client_from_store(store, case_id, modality)
                    harness = MedHarness(
                        model_plugin=client,
                        guard_plugin=AntiHallucinationGuardPlugin() if pl["anti_hallucination_guard"] else NoOpGuardPlugin(),
                        budget_plugin=VisualMemoryBudget(rt["max_images_in_context"]),
                        trajectory_plugin=JSONLTrajectoryLogger(traj_dir, case_id) if pl["jsonl_trajectory_logger"] else None,
                        max_steps=rt["max_steps"],
                        prune_after_commit=pl["visual_token_pruning"],
                        text_only_mode=bool(
                            pl.get("text_only_quant_mode", False)
                            or store.data.get("active_provider_id") == "deepseek"
                            or "deepseek" in str(getattr(client, "base_url", "")).lower()
                        ),
                        minimal_tools=prof["allowed_tools"] if pl["minimal_tool_locking"] else None,
                        specialty_instruction=f"{store.data['system_prompt']}\n\n{prof['focused_instruction']}",
                    )
                    m = harness.run(sb, user_query=str(body.get("user_query", "")).strip() or None)
                    roi_b64 = next((st["image_b64"] for st in reversed(m.step_traces) if st.get("image_b64")), None)
                    clean_traces = [{k: v for k, v in st.items() if k != "image_b64"} for st in m.step_traces]
                    self._send_json(
                        {
                            "case_id": case_id,
                            "modality": modality,
                            "tool_calls": m.tool_calls_count,
                            "latency_ms": m.latency_ms,
                            "visual_tokens": m.visual_tokens_used,
                            "finish_reason": m.finish_reason,
                            "hallucination_guarded": m.hallucination_guarded,
                            "trajectory_path": m.trajectory_path,
                            "overview_b64": ov.image_b64,
                            "roi_b64": roi_b64,
                            "step_traces": clean_traces,
                            "lesion_profile": m.lesion_profile,
                            "annotated_image_b64": m.annotated_image_b64,
                            "medical_report_markdown": m.medical_report_markdown,
                            "medical_report_html": m.medical_report_html,
                            "report": dump_report(m.report),
                        }
                    )
                    return

                if self.path == "/api/bench":
                    samples_dir = _get_samples_dir(wd)
                    samples = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
                    rt = store.data["runtime"]
                    pl = store.data["plugins"]
                    results = []
                    for item in samples:
                        prof = next((p for p in store.data["profiles"].values() if p["modality"] == item["modality"]), None)
                        sb = CaseSandbox(item["case_id"], item["modality"], samples_dir / item["file_path"], rt["overview_size"], rt["roi_size"])
                        client = _build_client_from_store(store, item["case_id"], item["modality"])
                        harness = MedHarness(
                            model_plugin=client,
                            guard_plugin=AntiHallucinationGuardPlugin() if pl["anti_hallucination_guard"] else NoOpGuardPlugin(),
                            budget_plugin=VisualMemoryBudget(rt["max_images_in_context"]),
                            trajectory_plugin=JSONLTrajectoryLogger(traj_dir, item["case_id"]) if pl["jsonl_trajectory_logger"] else None,
                            max_steps=rt["max_steps"],
                            prune_after_commit=pl["visual_token_pruning"],
                            text_only_mode=bool(
                                pl.get("text_only_quant_mode", False)
                                or store.data.get("active_provider_id") == "deepseek"
                                or "deepseek" in str(getattr(client, "base_url", "")).lower()
                            ),
                            minimal_tools=prof["allowed_tools"] if (prof and pl["minimal_tool_locking"]) else None,
                            specialty_instruction=prof["focused_instruction"] if prof else None,
                        )
                        m = harness.run(sb)
                        iou = max((compute_iou(ev.bbox_norm, item["gt_bbox_norm"]) for ev in m.report.evidences), default=0.0)
                        saved = round((1.0 - m.visual_tokens_used / (item["naive_units"] * 256)) * 100.0, 1)
                        results.append(
                            {
                                "case_id": item["case_id"],
                                "modality": item["modality"],
                                "diag_hit": item["gt_diagnosis"] in m.report.primary_diagnosis,
                                "best_iou": iou,
                                "tool_calls": m.tool_calls_count,
                                "latency_ms": m.latency_ms,
                                "visual_tokens": m.visual_tokens_used,
                                "token_saved_pct": saved,
                                "primary_diagnosis": m.report.primary_diagnosis,
                            }
                        )
                    self._send_json({"status": "ok", "results": results})
                    return

                self._send_json({"error": "Unknown endpoint"}, status=404)
            except Exception as e:
                self._send_json({"error": mask_sensitive_text(str(e))}, status=500)

    try:
        return ThreadingHTTPServer((host, port), Handler)
    except OSError:
        return ThreadingHTTPServer((host, 0), Handler)


def _launch_standalone_desktop_window(url: str) -> bool:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and Path(exe).exists():
            try:
                subprocess.Popen([exe, f"--app={url}", "--window-size=1440,900"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except Exception:
                continue
    return False


def start_web_server(host: str = "127.0.0.1", port: int = 8088, open_browser: bool = True) -> None:
    server = create_studio_server(host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"

    if not open_browser:
        print(f"Med-Harness Studio running at {url} (Ctrl+C to stop)")
        server.serve_forever()
        return

    try:
        import webview  # type: ignore

        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        webview.create_window("Med-Harness Studio", url, width=1440, height=900, min_size=(1100, 700))
        webview.start()
        server.shutdown()
        return
    except Exception:
        pass

    def _open() -> None:
        if not _launch_standalone_desktop_window(url):
            webbrowser.open(url)

    threading.Timer(0.5, _open).start()
    server.serve_forever()
