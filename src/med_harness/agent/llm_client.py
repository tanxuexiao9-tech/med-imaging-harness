from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class LLMResponse:
    content: Optional[str]
    tool_calls: List[Dict[str, Any]]
    reasoning_content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: Optional[str] = None


def _normalize_finish_reason(raw: Optional[str], has_tool_calls: bool) -> Optional[str]:
    if not raw:
        return "tool_calls" if has_tool_calls else None
    low = str(raw).strip().lower()
    if low in ("length", "max_tokens"):
        return "length"
    if low in ("tool_calls", "function_call") or has_tool_calls:
        return "tool_calls"
    if low in ("stop", "end_turn"):
        return "stop"
    return low


class OpenAICompatibleVLMClient:
    """
    核心模型层（对齐 core-model/ 职责）：
    - 只负责单次模型调用，不做 Agent Loop，不碰存储
    - 强制开启 stream_options.include_usage=True 以在流式模式下拿到真实 token 用量
    - 完整返回 finish_reason（tool_calls / length / stop），严格按 index 归并分片 tool_calls
    - 支持直接注入 api_key，彻底消除全局 os.environ 并发覆盖隐患
    """

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key_env: str = "",
        temperature: float = 0.1,
        timeout: int = 180,
        api_key: Optional[str] = None,
    ):
        cleaned_url = base_url.strip().rstrip("/")
        if cleaned_url.endswith("/chat/completions"):
            cleaned_url = cleaned_url[: -len("/chat/completions")]
        self.base_url = cleaned_url
        self.model_name = model_name
        self.api_key = api_key if api_key is not None else (os.environ.get(api_key_env, "") if api_key_env else "")
        self.temperature = temperature
        self.timeout = max(timeout, 120)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError("未检测到 API Key。请在「系统设置」中填写并保存。")

        if self._is_vertex_express():
            return self._chat_vertex_express(messages, tools=tools, on_content=on_content)

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        last_err: Optional[Exception] = None
        for attempt in range(2):
            try:
                return self._chat_stream_once(payload, on_reasoning=on_reasoning, on_content=on_content)
            except (http.client.IncompleteRead, http.client.RemoteDisconnected, urllib.error.URLError) as e:
                last_err = e
                if attempt == 0:
                    continue
                raise RuntimeError(f"流式连接中断（已重试 1 次）：{e}") from e
        raise RuntimeError(str(last_err))

    def call_once(self, messages: List[Dict[str, Any]]) -> str:
        """非工具单次调用，供上下文摘要压缩器复用。"""
        resp = self.chat(messages=messages, tools=None)
        return resp.content or ""

    def _chat_stream_once(
        self,
        payload: Dict[str, Any],
        on_reasoning: Optional[Callable[[str], None]] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"VLM API HTTP {e.code} [url={self.base_url}/chat/completions model={self.model_name}]: {err_body}"
            ) from e

        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
        prompt_tokens = 0
        completion_tokens = 0
        finish_reason: Optional[str] = None

        with resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except Exception:
                    continue

                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens))

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice0 = choices[0] or {}
                if choice0.get("finish_reason"):
                    finish_reason = str(choice0["finish_reason"])
                delta = choice0.get("delta") or {}

                r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if r_piece:
                    reasoning_parts.append(r_piece)
                    if on_reasoning:
                        on_reasoning(r_piece)

                c_piece = delta.get("content") or ""
                if c_piece:
                    content_parts.append(c_piece)
                    if on_content:
                        on_content(c_piece)

                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_by_idx.setdefault(
                        idx,
                        {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

        ordered_tcs = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx.keys())]
        return LLMResponse(
            content="".join(content_parts) or None,
            tool_calls=ordered_tcs,
            reasoning_content="".join(reasoning_parts),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=_normalize_finish_reason(finish_reason, bool(ordered_tcs)),
        )

    def _is_vertex_express(self) -> bool:
        return self.api_key.startswith("AQ.") or ("aiplatform.googleapis.com" in self.base_url.lower())

    @staticmethod
    def _to_gemini_contents(messages: List[Dict[str, Any]]) -> tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        system_texts: List[str] = []
        contents: List[Dict[str, Any]] = []
        call_id_to_name: Dict[str, str] = {}

        for m in messages:
            role = m.get("role", "user")
            content = m.get("content")
            if role == "system":
                if isinstance(content, str) and content.strip():
                    system_texts.append(content.strip())
                continue

            if role == "assistant":
                parts: List[Dict[str, Any]] = []
                if isinstance(content, str) and content.strip():
                    parts.append({"text": content})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    fname = str(fn.get("name", ""))
                    if tc.get("id") and fname:
                        call_id_to_name[str(tc["id"])] = fname
                    try:
                        fargs = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        fargs = {}
                    parts.append({"functionCall": {"name": fname, "args": fargs}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue

            if role == "tool":
                cid = str(m.get("tool_call_id", ""))
                fname = call_id_to_name.get(cid, "tool_response")
                try:
                    resp_obj = json.loads(content) if isinstance(content, str) else {"result": content}
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except Exception:
                    resp_obj = {"result": str(content)}
                contents.append(
                    {
                        "role": "user",
                        "parts": [{"functionResponse": {"name": fname, "response": resp_obj}}],
                    }
                )
                continue

            u_parts: List[Dict[str, Any]] = []
            if isinstance(content, str):
                u_parts.append({"text": content})
            elif isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    itype = item.get("type")
                    if itype == "text":
                        u_parts.append({"text": str(item.get("text", ""))})
                    elif itype == "image_url":
                        url_str = str((item.get("image_url") or {}).get("url", ""))
                        if url_str.startswith("data:") and ";base64," in url_str:
                            head, b64_data = url_str.split(";base64,", 1)
                            mime = head.replace("data:", "") or "image/png"
                            u_parts.append({"inlineData": {"mimeType": mime, "data": b64_data}})
            if u_parts:
                contents.append({"role": "user", "parts": u_parts})

        sys_instr = {"parts": [{"text": "\n\n".join(system_texts)}]} if system_texts else None
        return sys_instr, contents

    @staticmethod
    def _to_gemini_tools(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
        if not tools:
            return None
        decls: List[Dict[str, Any]] = []
        for t in tools:
            fn = t.get("function") or {}
            if not fn.get("name"):
                continue
            d: Dict[str, Any] = {
                "name": fn["name"],
                "description": fn.get("description", ""),
            }
            if fn.get("parameters"):
                d["parameters"] = fn["parameters"]
            decls.append(d)
        return [{"functionDeclarations": decls}] if decls else None

    def _build_vertex_express_request(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple[str, Dict[str, str], Dict[str, Any]]:
        url = f"https://aiplatform.googleapis.com/v1/publishers/google/models/{self.model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        sys_instr, contents = self._to_gemini_contents(messages)
        body: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": self.temperature},
        }
        if sys_instr:
            body["systemInstruction"] = sys_instr
        g_tools = self._to_gemini_tools(tools)
        if g_tools:
            body["tools"] = g_tools
        return url, headers, body

    def _chat_vertex_express(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        url, headers, body = self._build_vertex_express_request(messages, tools=tools)
        req = urllib.request.Request(
            url=url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Vertex Express API HTTP {e.code} [model={self.model_name}]: {err_body}") from e

        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount", 0))
        completion_tokens = int(usage.get("candidatesTokenCount", 0))

        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        raw_finish_reason: Optional[str] = None
        candidates = data.get("candidates") or []
        if candidates:
            raw_finish_reason = candidates[0].get("finishReason")
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            for idx, part in enumerate(parts):
                if "text" in part and part["text"]:
                    text_parts.append(str(part["text"]))
                    if on_content:
                        on_content(str(part["text"]))
                if "functionCall" in part and isinstance(part["functionCall"], dict):
                    fc = part["functionCall"]
                    tool_calls.append(
                        {
                            "id": f"vertex_call_{idx}",
                            "type": "function",
                            "function": {
                                "name": str(fc.get("name", "")),
                                "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False),
                            },
                        }
                    )

        return LLMResponse(
            content="".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=_normalize_finish_reason(raw_finish_reason, bool(tool_calls)),
        )


class MockVLMClient:
    """离线演练用确定性模拟大脑（带流式思考链与内容输出）：覆盖全部 5 类模态。"""

    def __init__(self, case_id: str, modality: str):
        self.case_id = case_id
        self.modality = modality
        self.turn = 0

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        self.turn += 1
        if self.modality == "unified_all":
            resp = self._unified_script(on_reasoning)
        elif self.modality == "ct_3d":
            resp = self._ct_script(on_reasoning)
        elif self.modality == "mri_3d":
            resp = self._mri_script(on_reasoning)
        elif self.modality == "ultrasound":
            resp = self._us_script(on_reasoning)
        elif self.modality == "dynamic_video":
            resp = self._video_script(on_reasoning)
        else:
            resp = self._wsi_script(on_reasoning)

        if resp.content and on_content:
            on_content(resp.content)
        if not resp.finish_reason:
            resp.finish_reason = "tool_calls" if resp.tool_calls else "stop"
        return resp

    def call_once(self, messages: List[Dict[str, Any]]) -> str:
        last = messages[-1].get("content", "") if messages else ""
        return f"已摘要早期诊断上下文（原文长度 {len(str(last))} 字符）。"

    def _emit_thought(self, text: str, on_reasoning: Optional[Callable[[str], None]]) -> str:
        if on_reasoning:
            on_reasoning(text)
        return text

    def _tc(self, call_id: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }

    def _ct_script(self, on_r: Optional[Callable[[str], None]]) -> LLMResponse:
        if self.turn == 1:
            r = self._emit_thought("1. 检查 CT 三维体数据概览与定量特征：发现 Z=28 层右肺上叶存在高密度实性异常区。\n2. 决策：调用 navigate_3d_volume 切换肺窗并放大 [540,320,740,520] 核验边界形态。\n", on_r)
            return LLMResponse(None, [self._tc("c1", "navigate_3d_volume", {"case_id": self.case_id, "axis": "axial", "slice_start": 24, "slice_end": 32, "window_preset": "lung", "roi_box": [540, 320, 740, 520]})], r, finish_reason="tool_calls")
        if self.turn == 2:
            r = self._emit_thought("3. 肺窗局部放大已确认类圆形高密度实性结节，边界尚清。\n4. 决策：调用 commit_evidence_and_measure 落盘归一化坐标 [560,340,720,500]。\n", on_r)
            return LLMResponse(None, [self._tc("c2", "commit_evidence_and_measure", {"case_id": self.case_id, "modality_anchor": "axial_slice_28", "bbox_norm": [560, 340, 720, 500], "finding": "右肺上叶见类圆形高密度实性结节，边界尚清"})], r, finish_reason="tool_calls")
        r = self._emit_thought("5. 证据 EV-01 已通过沙盒校验，输出最终结构化诊断报告。\n", on_r)
        return LLMResponse(json.dumps({"case_id": self.case_id, "modality": "ct_3d", "primary_diagnosis": "右肺孤立性实性肺结节（高度可疑）", "differential_diagnoses": ["炎性肉芽肿", "早期周围型肺腺癌"], "confidence": 0.89, "evidences": [{"evidence_id": "EV-01", "modality_anchor": "axial_slice_28", "bbox_norm": [560, 340, 720, 500], "finding": "右肺上叶见类圆形高密度实性结节，边界尚清"}], "reasoning_summary": "肺窗概览定位 Z=24-32 异常区间，第 28 层局部放大核验实性结节形态。"}, ensure_ascii=False), [], r, finish_reason="stop")

    def _mri_script(self, on_r: Optional[Callable[[str], None]]) -> LLMResponse:
        if self.turn == 1:
            r = self._emit_thought("1. 扫描颅脑 MRI 高信号异常灶，定位 Z=18 层右侧额叶异常区，发起 ROI 精查。\n", on_r)
            return LLMResponse(None, [self._tc("c1", "navigate_3d_volume", {"case_id": self.case_id, "axis": "axial", "slice_start": 15, "slice_end": 21, "window_preset": "default", "roi_box": [490, 260, 720, 490]})], r, finish_reason="tool_calls")
        if self.turn == 2:
            r = self._emit_thought("2. 确认核心高信号与周围水肿带，提交证据 EV-01。\n", on_r)
            return LLMResponse(None, [self._tc("c2", "commit_evidence_and_measure", {"case_id": self.case_id, "modality_anchor": "axial_slice_18", "bbox_norm": [510, 275, 710, 475], "finding": "右侧额叶见异常高信号占位灶伴周围片状水肿带"})], r, finish_reason="tool_calls")
        return LLMResponse(json.dumps({"case_id": self.case_id, "modality": "mri_3d", "primary_diagnosis": "右侧额叶占位性病变（伴周围水肿信号）", "differential_diagnoses": ["高级别胶质瘤", "颅内转移瘤"], "confidence": 0.88, "evidences": [{"evidence_id": "EV-01", "modality_anchor": "axial_slice_18", "bbox_norm": [510, 275, 710, 475], "finding": "右侧额叶见异常高信号占位灶伴周围片状水肿带"}], "reasoning_summary": "轴位 T2-FLAIR 概览锁定 Z=15-21 层右侧额叶高信号，第 18 层 ROI 放大确认核心区与水肿边界。"}, ensure_ascii=False), [], finish_reason="stop")

    def _us_script(self, on_r: Optional[Callable[[str], None]]) -> LLMResponse:
        if self.turn == 1:
            r = self._emit_thought("1. 定位超声切面低回声结节，局部放大核验纵横比与边界特征。\n", on_r)
            return LLMResponse(None, [self._tc("c1", "analyze_temporal_frames", {"case_id": self.case_id, "frame_start": 2, "frame_end": 10, "sample_mode": "uniform", "max_frames": 4, "track_box": [350, 380, 570, 650]})], r, finish_reason="tool_calls")
        if self.turn == 2:
            return LLMResponse(None, [self._tc("c2", "commit_evidence_and_measure", {"case_id": self.case_id, "modality_anchor": "frames_2_10", "bbox_norm": [370, 400, 550, 630], "finding": "切面中央偏左见纵横比大于 1 的实质性低回声结节"})], finish_reason="tool_calls")
        return LLMResponse(json.dumps({"case_id": self.case_id, "modality": "ultrasound", "primary_diagnosis": "实质性低回声结节（边界欠清，建议进一步穿刺）", "differential_diagnoses": ["良性腺瘤", "局限性炎症灶"], "confidence": 0.85, "evidences": [{"evidence_id": "EV-01", "modality_anchor": "frames_2_10", "bbox_norm": [370, 400, 550, 630], "finding": "切面中央偏左见纵横比大于 1 的实质性低回声结节"}], "reasoning_summary": "选取清晰切面局部放大核验纵横比与回声特征，排除探头伪影。"}, ensure_ascii=False), [], finish_reason="stop")

    def _video_script(self, on_r: Optional[Callable[[str], None]]) -> LLMResponse:
        if self.turn == 1:
            r = self._emit_thought("1. 分析动态序列亮度曲线，发现第 22 帧附近强化达峰，调用 motion_peak 追踪 12-30 帧。\n", on_r)
            return LLMResponse(None, [self._tc("c1", "analyze_temporal_frames", {"case_id": self.case_id, "frame_start": 12, "frame_end": 30, "sample_mode": "motion_peak", "max_frames": 9, "track_box": [360, 360, 640, 640]})], r, finish_reason="tool_calls")
        if self.turn == 2:
            return LLMResponse(None, [self._tc("c2", "commit_evidence_and_measure", {"case_id": self.case_id, "modality_anchor": "frames_18_26", "bbox_norm": [390, 390, 610, 610], "finding": "动态序列第 18-26 帧病灶回声明显增强且呈搏动性扩张"})], finish_reason="tool_calls")
        return LLMResponse(json.dumps({"case_id": self.case_id, "modality": "dynamic_video", "primary_diagnosis": "富血供动态占位性病变（造影峰值强化）", "differential_diagnoses": ["血管瘤", "富血供腺瘤"], "confidence": 0.86, "evidences": [{"evidence_id": "EV-01", "modality_anchor": "frames_18_26", "bbox_norm": [390, 390, 610, 610], "finding": "动态序列第 18-26 帧病灶回声明显增强且呈搏动性扩张"}], "reasoning_summary": "利用 motion_peak 在 12-30 帧追踪中央病灶，捕捉第 22 帧强化峰值。"}, ensure_ascii=False), [], finish_reason="stop")

    def _wsi_script(self, on_r: Optional[Callable[[str], None]]) -> LLMResponse:
        if self.turn == 1:
            r = self._emit_thought("1. 低倍缩略图排除大片空白玻片，核密度热点位于 (680, 350)，直接下钻 Level-0 高倍视野。\n", on_r)
            return LLMResponse(None, [self._tc("c1", "browse_wsi_pyramid", {"case_id": self.case_id, "level": 0, "center_x_norm": 680, "center_y_norm": 350, "tile_size": 448})], r, finish_reason="tool_calls")
        if self.turn == 2:
            return LLMResponse(None, [self._tc("c2", "commit_evidence_and_measure", {"case_id": self.case_id, "modality_anchor": "wsi_level0_cx680_cy350", "bbox_norm": [580, 250, 780, 450], "finding": "高倍视野下见深染细胞核密集簇状排列，核浆比增高"})], finish_reason="tool_calls")
        return LLMResponse(json.dumps({"case_id": self.case_id, "modality": "wsi_pathology", "primary_diagnosis": "局灶性上皮细胞异常增生 / 可疑浸润灶", "differential_diagnoses": ["反应性不典型增生", "原位癌"], "confidence": 0.91, "evidences": [{"evidence_id": "EV-01", "modality_anchor": "wsi_level0_cx680_cy350", "bbox_norm": [580, 250, 780, 450], "finding": "高倍视野下见深染细胞核密集簇状排列，核浆比增高"}], "reasoning_summary": "低倍缩略图过滤空白玻片后直接下钻 Level-0 高倍视野核验细胞核异型结构。"}, ensure_ascii=False), [], finish_reason="stop")

    def _unified_script(self, on_r: Optional[Callable[[str], None]]) -> LLMResponse:
        if self.turn == 1:
            r = self._emit_thought("【统一五模态协同】1. 空间导航：对 CT/MRI 三维体数据调肺窗放大 Z=28 结节区，同时对动态超声执行峰值帧追踪。\n", on_r)
            return LLMResponse(None, [
                self._tc("u1", "navigate_3d_volume", {"case_id": self.case_id, "axis": "axial", "slice_start": 24, "slice_end": 32, "window_preset": "lung", "roi_box": [540, 320, 740, 520]}),
                self._tc("u2", "analyze_temporal_frames", {"case_id": self.case_id, "frame_start": 12, "frame_end": 30, "sample_mode": "motion_peak", "max_frames": 9, "track_box": [360, 360, 640, 640]}),
            ], r, finish_reason="tool_calls")
        if self.turn == 2:
            r = self._emit_thought("【统一五模态协同】2. 多尺度病理核验：下钻 WSI 全视野病理切片 Level-0 核验细胞核异型，并统一提交跨模态证据链。\n", on_r)
            return LLMResponse(None, [
                self._tc("u3", "browse_wsi_pyramid", {"case_id": self.case_id, "level": 0, "center_x_norm": 680, "center_y_norm": 350, "tile_size": 448}),
                self._tc("u4", "commit_evidence_and_measure", {"case_id": self.case_id, "modality_anchor": "ct_z28+vid_f22+wsi_L0", "bbox_norm": [560, 340, 720, 500], "finding": "CT 实性结节 + 动态造影峰值强化 + WSI 高倍深染核异型三重证据一致"}),
            ], r, finish_reason="tool_calls")
        r = self._emit_thought("【统一五模态协同】3. 跨空间/跨时序/跨尺度证据整合完成，输出统一综合诊断报告。\n", on_r)
        return LLMResponse(json.dumps({
            "case_id": self.case_id,
            "modality": "ct_3d",
            "primary_diagnosis": "综合多模态诊断：高度可疑恶性占位（影像实性结节 + 富血供强化 + 病理核异型一致）",
            "differential_diagnoses": ["周围型早期肺腺癌", "富血供炎性肉芽肿"],
            "confidence": 0.94,
            "evidences": [{
                "evidence_id": "EV-01",
                "modality_anchor": "ct_z28+vid_f22+wsi_L0",
                "bbox_norm": [560, 340, 720, 500],
                "finding": "CT 实性结节 + 动态造影峰值强化 + WSI 高倍深染核异型三重证据一致"
            }],
            "reasoning_summary": "在同一诊断闭环中联合调用空间导航（CT/MRI）、时间序列分析（超声/动态影像）与多尺度病理浏览（WSI），完成跨尺度证据交叉印证并输出高置信度综合结论。"
        }, ensure_ascii=False), [], r, finish_reason="stop")
