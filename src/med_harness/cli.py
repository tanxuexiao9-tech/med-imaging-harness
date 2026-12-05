from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

from med_harness.agent.llm_client import MockVLMClient, OpenAICompatibleVLMClient
from med_harness.agent.memory_budget import VisualMemoryBudget
from med_harness.agent.trajectory_logger import JSONLTrajectoryLogger
from med_harness.core.harness import MedHarness
from med_harness.eval.benchmark_runner import compute_iou
from med_harness.eval.generate_synthetic import generate_ct_case, generate_dynamic_video_case, generate_wsi_case
from med_harness.schemas.diagnosis_output import dump_report
from med_harness.tools.sandbox import CaseSandbox
from med_harness.mcp_server import serve_mcp_stdio
from med_harness.web_server import start_web_server


def get_pkg_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "med_harness"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def get_work_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd()


PKG_ROOT = get_pkg_root()


def cmd_doctor() -> int:
    deps = ["numpy", "PIL", "cv2", "pydantic", "yaml", "pydicom"]
    opt_deps = ["nibabel", "openslide"]
    status = {"core": {}, "optional": {}}
    for d in deps:
        try:
            importlib.import_module(d)
            status["core"][d] = "OK"
        except Exception as e:
            status["core"][d] = f"MISSING: {e}"
    for d in opt_deps:
        try:
            importlib.import_module(d)
            status["optional"][d] = "OK"
        except Exception:
            status["optional"][d] = "not installed (optional)"
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0


def cmd_init_data(work_dir: Path) -> int:
    out_dir = work_dir / "data" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = [
        generate_ct_case(out_dir),
        generate_dynamic_video_case(out_dir),
        generate_wsi_case(out_dir),
    ]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} synthetic cases in {out_dir}")
    return 0


def cmd_bench(work_dir: Path, mock: bool) -> int:
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "model_config.yaml").read_text(encoding="utf-8"))
    profiles = yaml.safe_load((PKG_ROOT / "configs" / "specialty_profiles.yaml").read_text(encoding="utf-8"))["profiles"]
    data_dir = work_dir / "data" / "synthetic"
    if not (data_dir / "manifest.json").exists():
        cmd_init_data(work_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))

    results = []
    for item in manifest:
        prof = next((p for p in profiles.values() if p["modality"] == item["modality"]), None)
        sb = CaseSandbox(
            case_id=item["case_id"],
            modality=item["modality"],
            file_path=data_dir / item["file_path"],
            overview_size=cfg["agent"]["overview_size"],
            roi_size=cfg["agent"]["roi_size"],
        )
        if mock:
            client = MockVLMClient(item["case_id"], item["modality"])
        else:
            m_cfg = cfg["model"]
            client = OpenAICompatibleVLMClient(
                base_url=m_cfg["base_url"],
                model_name=m_cfg["model_name"],
                api_key_env=m_cfg["api_key_env"],
                temperature=m_cfg["temperature"],
                timeout=m_cfg["timeout_seconds"],
            )
        harness = MedHarness(
            model_plugin=client,
            budget_plugin=VisualMemoryBudget(cfg["agent"]["max_images_in_context"]),
            trajectory_plugin=JSONLTrajectoryLogger(work_dir / "logs" / "trajectories", item["case_id"]),
            max_steps=cfg["agent"]["max_steps"],
            minimal_tools=prof["allowed_tools"] if prof else None,
            specialty_instruction=prof["focused_instruction"] if prof else None,
        )
        m = harness.run(sb)
        iou = max(compute_iou(ev.bbox_norm, item["gt_bbox_norm"]) for ev in m.report.evidences)
        saved = round((1.0 - m.visual_tokens_used / (item["naive_units"] * 256)) * 100.0, 1)
        results.append(
            {
                "case_id": item["case_id"],
                "modality": item["modality"],
                "best_iou": iou,
                "tool_calls": m.tool_calls_count,
                "latency_ms": m.latency_ms,
                "visual_tokens": m.visual_tokens_used,
                "token_saved_pct": saved,
                "trajectory_path": m.trajectory_path,
                "primary_diagnosis": m.report.primary_diagnosis,
            }
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def cmd_run(case_id: str, modality: str, input_path: str, mock: bool, work_dir: Path) -> int:
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "model_config.yaml").read_text(encoding="utf-8"))
    profiles = yaml.safe_load((PKG_ROOT / "configs" / "specialty_profiles.yaml").read_text(encoding="utf-8"))["profiles"]
    prof = next((p for p in profiles.values() if p["modality"] == modality), None)
    sb = CaseSandbox(
        case_id=case_id,
        modality=modality,
        file_path=Path(input_path),
        overview_size=cfg["agent"]["overview_size"],
        roi_size=cfg["agent"]["roi_size"],
    )
    if mock:
        client = MockVLMClient(case_id, modality)
    else:
        m_cfg = cfg["model"]
        client = OpenAICompatibleVLMClient(
            base_url=m_cfg["base_url"],
            model_name=m_cfg["model_name"],
            api_key_env=m_cfg["api_key_env"],
            temperature=m_cfg["temperature"],
            timeout=m_cfg["timeout_seconds"],
        )
    harness = MedHarness(
        model_plugin=client,
        budget_plugin=VisualMemoryBudget(cfg["agent"]["max_images_in_context"]),
        trajectory_plugin=JSONLTrajectoryLogger(work_dir / "logs" / "trajectories", case_id),
        max_steps=cfg["agent"]["max_steps"],
        minimal_tools=prof["allowed_tools"] if prof else None,
        specialty_instruction=prof["focused_instruction"] if prof else None,
    )
    m = harness.run(sb)
    print(json.dumps(dump_report(m.report), ensure_ascii=False, indent=2))
    return 0


def cmd_build() -> int:
    spec_file = Path.cwd() / "med-harness.spec"
    if not spec_file.exists():
        print("[ERROR] 未在当前目录找到 med-harness.spec，请在项目根目录运行 med-harness build。")
        return 1
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", str(spec_file)]
    print("Building standalone executable:", " ".join(cmd))
    return subprocess.call(cmd)


def main() -> int:
    # 双击 med-harness.exe（无参数启动）时自动打开 Web 工作台
    if len(sys.argv) == 1:
        start_web_server(host="127.0.0.1", port=8088, open_browser=True)
        return 0

    parser = argparse.ArgumentParser(prog="med-harness", description="Med-Imaging-Harness CLI & Standalone EXE")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="检查核心与可选医学影像依赖")
    sub.add_parser("init-data", help="生成带真值的多模态合成测试集")
    sub.add_parser("build", help="基于 med-harness.spec 构建独立单文件可执行程序")
    p_mcp = sub.add_parser("mcp", help="以标准 MCP (stdio) 服务模式运行，可挂载至外部 Harness")
    p_mcp.add_argument("--text-only", action="store_true", help="纯文本定量特征模式（适配 DeepSeek 纯文本模型）")

    p_bench = sub.add_parser("bench", help="运行全模态专病基准评测")
    p_bench.add_argument("--mock", action="store_true", help="离线 Mock 模式")

    p_web = sub.add_parser("web", help="启动本地 Web 工作台")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8088)
    p_web.add_argument("--no-open", action="store_true")

    p_run = sub.add_parser("run", help="单病例推理")
    p_run.add_argument("--case-id", required=True)
    p_run.add_argument("--modality", required=True, choices=["ct_3d", "mri_3d", "ultrasound", "dynamic_video", "wsi_pathology"])
    p_run.add_argument("--input", required=True)
    p_run.add_argument("--mock", action="store_true")

    args = parser.parse_args()
    work_dir = get_work_dir()

    if args.command == "doctor":
        return cmd_doctor()
    if args.command == "init-data":
        return cmd_init_data(work_dir)
    if args.command == "build":
        return cmd_build()
    if args.command == "mcp":
        return serve_mcp_stdio(text_only=args.text_only)
    if args.command == "bench":
        return cmd_bench(work_dir, mock=args.mock)
    if args.command == "web":
        start_web_server(host=args.host, port=args.port, open_browser=not args.no_open)
        return 0
    if args.command == "run":
        return cmd_run(args.case_id, args.modality, args.input, mock=args.mock, work_dir=work_dir)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
