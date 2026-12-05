from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol

from med_harness.agent.llm_client import LLMResponse
from med_harness.agent.memory_budget import VisualMemoryBudget
from med_harness.agent.prompts import SYSTEM_PROMPT
from med_harness.agent.trajectory_logger import JSONLTrajectoryLogger
from med_harness.core.task_state import ExplorationState, TaskStateMachine
from med_harness.evidence import EvidenceGuard, EvidenceManager, EvidenceValidationResult
from med_harness.reporting import (
    annotate_lesion_image,
    build_lesion_clinical_profile,
    extract_primary_lesion_image,
    generate_medical_report_html,
    generate_medical_report_markdown,
)
from med_harness.schemas.diagnosis_output import DiagnosisReport, dump_report, validate_report
from med_harness.tools import load_tool_schemas
from med_harness.tools.sandbox import CaseSandbox, ToolCallResult


class ModelPlugin(Protocol):
    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse: ...


class GuardPlugin(Protocol):
    def verify_and_fix(self, parsed: Dict[str, Any], sandbox: CaseSandbox) -> bool: ...


class AntiHallucinationGuardPlugin:
    """
    薄封装插件：委托给 med_harness.evidence.EvidenceGuard 执行严格 P0 证据校验，
    严禁自动补造证据或默认坐标，并返回完整 EvidenceValidationResult。
    """

    def __init__(self) -> None:
        self._guard = EvidenceGuard()
        self.last_result: Optional[EvidenceValidationResult] = None

    def verify_and_fix(self, parsed: Dict[str, Any], sandbox: Any) -> bool:
        mgr: Optional[EvidenceManager] = getattr(sandbox, "evidence_manager", None)
        if mgr is None:
            mgr = EvidenceManager()
        res = self._guard.validate_report_evidences(parsed, mgr)
        self.last_result = res
        return not res.valid


@dataclass
class HarnessRunResult:
    case_id: str
    modality: str
    tool_calls_count: int
    latency_ms: float
    visual_tokens_used: int
    pruned_images_count: int
    hallucination_guarded: bool
    trajectory_path: Optional[str]
    report: DiagnosisReport
    step_traces: List[Dict[str, Any]] = field(default_factory=list)
    api_prompt_tokens: int = 0
    api_completion_tokens: int = 0
    evidence_validation: Optional[EvidenceValidationResult] = None
    task_state: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    steps_used: int = 0
    final_messages: List[Dict[str, Any]] = field(default_factory=list)
    lesion_profile: Optional[Dict[str, Any]] = None
    annotated_image_b64: Optional[str] = None
    medical_report_markdown: str = ""
    medical_report_html: str = ""


@dataclass
class MedHarness:
    """
    医疗影像与病理精细化诊断 Agent Loop 核心（MedHarness）：
    - 自己掌控 while/step 循环，不依赖 SDK 自动工具调用
    - 严格区分 finish_reason（length 截断直接返回、无待执行工具即收工）
    - 工具参数解析与执行统一防御性异常契约，异常回填模型自纠
    - 输出全部通过回调收口到表现层（on_content / event_callback）
    """

    model_plugin: ModelPlugin
    guard_plugin: GuardPlugin = field(default_factory=AntiHallucinationGuardPlugin)
    budget_plugin: VisualMemoryBudget = field(default_factory=VisualMemoryBudget)
    trajectory_plugin: Optional[JSONLTrajectoryLogger] = None
    max_steps: int = 5
    prune_after_commit: bool = True
    text_only_mode: bool = False
    minimal_tools: Optional[List[str]] = None
    specialty_instruction: Optional[str] = None
    pre_tool_hooks: List[Callable[[str, Dict[str, Any]], None]] = field(default_factory=list)

    def run(
        self,
        sandbox: CaseSandbox,
        user_query: Optional[str] = None,
        event_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        prior_messages: Optional[List[Dict[str, Any]]] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> HarnessRunResult:
        t0 = time.perf_counter()
        task_sm = TaskStateMachine(case_id=sandbox.case_id, modality=sandbox.modality)
        explore_state = ExplorationState(case_id=sandbox.case_id, modality=sandbox.modality)
        task_sm.transition("TRIAGE", note="开始病例解析与初始概览提取")
        all_tools = load_tool_schemas()
        tools = (
            [t for t in all_tools if t["function"]["name"] in self.minimal_tools]
            if self.minimal_tools
            else all_tools
        )

        pruned_total = 0
        step_traces: List[Dict[str, Any]] = []
        if event_callback:
            event_callback("stage", {"text": f"正在解析病例 {sandbox.case_id} ({sandbox.modality}) 并执行本地定量病灶扫描..."})
        overview = sandbox.build_initial_overview()
        sandbox._last_quant_findings = overview.text_payload.get("quantitative_findings", {})
        if event_callback:
            event_callback(
                "overview",
                {
                    "meta": overview.text_payload,
                    "image_b64": overview.image_b64,
                    "all_overviews": getattr(overview, "all_overviews", None),
                },
            )
        assert overview.image is not None and overview.image_b64 is not None

        sys_prompt = SYSTEM_PROMPT
        if self.specialty_instruction:
            sys_prompt = f"{SYSTEM_PROMPT}\n\n{self.specialty_instruction.strip()}"

        messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        if prior_messages:
            for pm in prior_messages:
                if pm.get("role") in ("system", "user", "assistant", "tool"):
                    messages.append(dict(pm))

        if self.text_only_mode:
            user_content: Any = (
                f"请开始诊断病例 `{sandbox.case_id}`（模态 `{sandbox.modality}`）。"
                f"当前处于【纯文本定量特征模式（零视觉 Token）】，沙盒已提取完整定量特征与候选病灶坐标如下："
                f"{json.dumps(overview.text_payload, ensure_ascii=False)}。"
                f"请据此调用对应模态工具进行局部定量核验并提交证据。"
            )
            ov_tokens = 0
            if user_query:
                user_content += f"\n\n【用户当前提问/指令】：{user_query}"
        else:
            user_content = [
                {
                    "type": "text",
                    "text": f"请开始诊断病例 `{sandbox.case_id}`（模态 `{sandbox.modality}`）。初始元信息与全局概览图如下：{json.dumps(overview.text_payload, ensure_ascii=False)}",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{overview.image_b64}"},
                },
            ]
            if user_query:
                user_content[0]["text"] += f"\n\n【用户当前提问/指令】：{user_query}"
            ov_tokens = self.budget_plugin.record_image(*overview.image.size, msg_index=len(messages), is_overview=True)

        messages.append({"role": "user", "content": user_content})
        if self.trajectory_plugin:
            self.trajectory_plugin.log_event("overview_loaded", {"meta": overview.text_payload, "visual_tokens": ov_tokens})

        tool_calls_count = 0
        api_prompt_tokens = 0
        api_completion_tokens = 0
        final_text = ""
        last_finish_reason: Optional[str] = None
        steps_used = 0
        _tool_call_cache: Dict[str, ToolCallResult] = {}
        _abort_loop = False
        _evidence_nudged = False

        task_sm.transition("EXPLORING", note="进入 ReAct 自主工具探索阶段")
        task_sm.token_accounting.visual_tokens += ov_tokens

        step = 0
        while step < self.max_steps:
            step += 1
            steps_used = step
            active_tools = tools if step < self.max_steps else None
            if event_callback:
                event_callback("stage", {"text": f"第 {step} 轮：模型深度思考与工具规划中..."})

            def _on_r(chunk: str, s: int = step) -> None:
                if event_callback:
                    event_callback("thinking_delta", {"step": s, "text": chunk})

            def _on_c(chunk: str) -> None:
                if on_content:
                    on_content(chunk)

            resp = self._invoke_model(messages=messages, tools=active_tools, on_reasoning=_on_r, on_content=_on_c)

            p_tok = int(getattr(resp, "prompt_tokens", 0))
            c_tok = int(getattr(resp, "completion_tokens", 0))
            api_prompt_tokens += p_tok
            api_completion_tokens += c_tok
            last_finish_reason = getattr(resp, "finish_reason", None)
            is_mock_cli = self.model_plugin.__class__.__name__ == "MockVLMClient"
            task_sm.token_accounting.record_usage(p_tok, c_tok, from_api_usage=(p_tok > 0 or c_tok > 0), is_mock=is_mock_cli)

            # 工程规则 4：finish_reason == "length" 时直接返回已生成内容，不盲目续跑
            if last_finish_reason == "length":
                final_text = resp.content or ""
                if event_callback:
                    event_callback("stage", {"text": "检测到模型输出达到最大长度上限（finish_reason=length），直接返回已生成内容"})
                break

            # 工程规则 4：终止判定看「没有待执行工具」，不迷信 finish_reason === "done"
            if not resp.tool_calls:
                mgr = getattr(sandbox, "evidence_manager", None)
                has_committed = bool(mgr and mgr.all_records())
                has_commit_tool = any(t.get("function", {}).get("name") == "commit_evidence_and_measure" for t in (active_tools or []))
                if (
                    not has_committed
                    and has_commit_tool
                    and not _evidence_nudged
                    and len(task_sm.recovery_events) == 0
                    and step < self.max_steps - 1
                    and "暂无充分影像证据" not in (resp.content or "")
                ):
                    _evidence_nudged = True
                    messages.append({"role": "assistant", "content": resp.content or ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "系统证据核验提醒：你尚未调用 `commit_evidence_and_measure` 提交任何定位证据，"
                                "直接输出会被判为 `insufficient_evidence`。请立即调用 `commit_evidence_and_measure` "
                                "提交病灶大致位置框 `bbox_norm`（0-1000 归一化整数）与五维征象描述，拿到 `evidence_id` 后再输出最终 JSON 报告。"
                            ),
                        }
                    )
                    if event_callback:
                        event_callback("stage", {"text": "检测到模型尚未提交定位证据，正在引导补交 commit_evidence_and_measure..."})
                    continue
                final_text = resp.content or ""
                break

            assist_msg: Dict[str, Any] = {"role": "assistant", "content": resp.content or "", "tool_calls": resp.tool_calls}
            if getattr(resp, "reasoning_content", ""):
                assist_msg["reasoning_content"] = resp.reasoning_content
            messages.append(assist_msg)

            for tc in resp.tool_calls:
                tool_calls_count += 1
                fn_info = tc.get("function") or {}
                fn_name = str(fn_info.get("name", ""))
                raw_args = fn_info.get("arguments") or "{}"

                t_tool = time.perf_counter()
                parse_error: Optional[str] = None
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(parsed_args, dict):
                        parse_error = f"工具 `{fn_name}` 参数必须为 JSON 对象，实际收到 {type(parsed_args).__name__}"
                        fn_args: Dict[str, Any] = {}
                    else:
                        fn_args = parsed_args
                except Exception as exc:
                    parse_error = f"工具 `{fn_name}` 参数不是合法 JSON（{exc}），请修正为合法 JSON 对象后重试。"
                    fn_args = {}

                if parse_error:
                    explore_state.consecutive_invalid_calls += 1
                    explore_state.failed_actions.append({"step": step, "tool": fn_name, "error": parse_error})
                    task_sm.record_recovery(step, "JSONDecodeError", parse_error, "返回结构化参数错误契约引导模型自纠")
                    result = ToolCallResult(text_payload={"error": parse_error, "error_code": "INVALID_TOOL_ARGS", "recovered": True})
                else:
                    for hook in self.pre_tool_hooks:
                        hook(fn_name, fn_args)

                    cache_key = f"{fn_name}:{json.dumps(fn_args, sort_keys=True, ensure_ascii=False)}"
                    if fn_name != "commit_evidence_and_measure" and cache_key in _tool_call_cache:
                        explore_state.cache_hits += 1
                        explore_state.consecutive_invalid_calls += 1
                        cached = _tool_call_cache[cache_key]
                        result = ToolCallResult(
                            text_payload={**cached.text_payload, "cache_hit": True, "notice": "检测到重复相同参数工具调用，已直接返回缓存结果，请勿重复调用。"},
                            image=cached.image,
                            image_b64=cached.image_b64,
                            image_tag=cached.image_tag,
                            is_overview=cached.is_overview,
                        )
                    else:
                        try:
                            try:
                                result = sandbox.execute(fn_name, fn_args, tool_call_id=tc["id"])
                            except TypeError:
                                result = sandbox.execute(fn_name, fn_args)
                            if isinstance(result.text_payload, dict) and result.text_payload.get("error"):
                                explore_state.consecutive_invalid_calls += 1
                                explore_state.failed_actions.append({"step": step, "tool": fn_name, "error": result.text_payload.get("error")})
                            else:
                                explore_state.consecutive_invalid_calls = 0
                                if fn_name != "commit_evidence_and_measure":
                                    _tool_call_cache[cache_key] = result
                        except Exception as tool_exc:
                            explore_state.consecutive_invalid_calls += 1
                            explore_state.failed_actions.append({"step": step, "tool": fn_name, "error": str(tool_exc)})
                            task_sm.record_recovery(step, type(tool_exc).__name__, str(tool_exc), "返回结构化错误引导模型纠错")
                            result = ToolCallResult(
                                text_payload={"error": f"工具 `{fn_name}` 执行异常: {tool_exc}", "error_code": "TOOL_EXECUTION_ERROR", "recovered": True}
                            )

                if isinstance(result.text_payload, dict) and result.text_payload.get("view_id"):
                    vid = str(result.text_payload["view_id"])
                    if vid not in explore_state.observed_views:
                        explore_state.observed_views.append(vid)
                if explore_state.consecutive_invalid_calls >= 3:
                    _abort_loop = True
                tool_ms = round((time.perf_counter() - t_tool) * 1000.0, 2)
                trace_item = {
                    "step": step,
                    "tool": fn_name,
                    "args": fn_args,
                    "result_meta": result.text_payload,
                    "latency_ms": tool_ms,
                    "image_b64": result.image_b64,
                    "image_tag": result.image_tag,
                }
                step_traces.append(trace_item)
                if event_callback:
                    event_callback("tool_done", trace_item)

                if self.trajectory_plugin:
                    self.trajectory_plugin.log_event(
                        "tool_call",
                        {
                            "step": step,
                            "tool": fn_name,
                            "args": fn_args,
                            "result_meta": result.text_payload,
                            "latency_ms": tool_ms,
                        },
                    )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result.text_payload, ensure_ascii=False),
                    }
                )
                if (not self.text_only_mode) and result.image_b64 is not None and result.image is not None:
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"工具 `{fn_name}` 返回视图 `{result.image_tag}`："},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{result.image_b64}"}},
                            ],
                        }
                    )
                    self.budget_plugin.record_image(*result.image.size, msg_index=len(messages) - 1, is_overview=result.is_overview)

                if self.prune_after_commit and fn_name == "commit_evidence_and_measure":
                    pruned_total += self.budget_plugin.prune_messages_in_place(messages)

            if _abort_loop:
                if event_callback:
                    event_callback("stage", {"text": "检测到连续无效/重复工具调用，已安全停止探索并进入证据汇总"})
                break

        if not final_text and last_finish_reason != "length":
            if event_callback:
                event_callback("stage", {"text": "正在整合全部证据生成最终诊断报告..."})
            resp = self._invoke_model(messages=messages, tools=None, on_reasoning=None, on_content=on_content)
            final_text = resp.content or ""
            last_finish_reason = getattr(resp, "finish_reason", last_finish_reason) or "stop"
            p_tok = int(getattr(resp, "prompt_tokens", 0))
            c_tok = int(getattr(resp, "completion_tokens", 0))
            api_prompt_tokens += p_tok
            api_completion_tokens += c_tok
            is_mock_cli = self.model_plugin.__class__.__name__ == "MockVLMClient"
            task_sm.token_accounting.record_usage(p_tok, c_tok, from_api_usage=(p_tok > 0 or c_tok > 0), is_mock=is_mock_cli)

        parsed = None
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", final_text.strip(), re.DOTALL | re.IGNORECASE)
        candidates_txt = [fenced.group(1)] if fenced else []
        m = re.search(r"\{.*\}", final_text.strip(), re.DOTALL)
        if m:
            candidates_txt.append(m.group(0))
        for cand in candidates_txt:
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except Exception:
                continue
        if not isinstance(parsed, dict) or "primary_diagnosis" not in parsed:
            parsed = {
                "case_id": sandbox.case_id,
                "modality": sandbox.modality,
                "primary_diagnosis": (final_text.strip().splitlines()[0][:80] if final_text.strip() else "见详细推理摘要"),
                "differential_diagnoses": [],
                "confidence": 0.75,
                "evidences": [],
                "reasoning_summary": final_text.strip() or "模型已完成推理",
            }
        parsed.setdefault("case_id", sandbox.case_id)
        parsed.setdefault("modality", sandbox.modality)
        parsed.setdefault("confidence", 0.8)
        parsed.setdefault("reasoning_summary", final_text.strip()[:500])

        # 若模型已通过工具真实提交并核验通过了证据，但最终 JSON 遗漏了 evidences 字段，自动绑定这些真实证据（严禁伪造未提交证据）
        if not parsed.get("evidences"):
            mgr = getattr(sandbox, "evidence_manager", None)
            committed_verified = [dict(r) for r in (mgr.all_records() if mgr else []) if r.get("verified")]
            if committed_verified:
                parsed["evidences"] = committed_verified

        guarded = self.guard_plugin.verify_and_fix(parsed, sandbox)
        lesion_profile = build_lesion_clinical_profile(parsed, step_traces=step_traces)
        parsed["lesion_profile"] = lesion_profile
        report = validate_report(parsed)
        report_dict = dump_report(report)
        roi_fallback_b64 = next((st["image_b64"] for st in reversed(step_traces) if st.get("image_b64")), overview.image_b64)
        base_lesion_img = extract_primary_lesion_image(sandbox, report_dict, fallback_b64=roi_fallback_b64)
        annotated_b64: Optional[str] = None
        if base_lesion_img is not None:
            _, annotated_b64 = annotate_lesion_image(base_lesion_img, lesion_profile, evidences=report_dict.get("evidences"))
        med_report_md = generate_medical_report_markdown(report_dict, lesion_profile)
        med_report_html = generate_medical_report_html(report_dict, lesion_profile, annotated_image_b64=annotated_b64)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 修复原版 total_tokens_used 属性名拼写错误导致 visual_tokens 被清零的 Bug
        task_sm.token_accounting.visual_tokens = int(getattr(self.budget_plugin, "total_visual_tokens_used", 0))
        explore_state.current_stage = "COMPLETED"
        explore_state.exploration_complete = True
        explore_state.verified_evidence_ids = [ev["evidence_id"] for ev in parsed.get("evidences", []) if ev.get("verified")]
        explore_state.evidence_sufficient = len(explore_state.verified_evidence_ids) > 0
        task_sm.finalize(
            succeeded=True,
            note=f"verification={parsed.get('verification_status', '-')}",
            stop_reason="length_truncated" if last_finish_reason == "length" else ("aborted_invalid_calls" if _abort_loop else "evidence_sufficient"),
        )
        if self.trajectory_plugin:
            self.trajectory_plugin.log_event("task_state_summary", task_sm.snapshot())
            self.trajectory_plugin.log_event(
                "final_report",
                {
                    "hallucination_guarded": guarded,
                    "finish_reason": last_finish_reason,
                    "total_visual_tokens": self.budget_plugin.total_visual_tokens_used,
                    "latency_ms": elapsed_ms,
                    "report": dump_report(report),
                },
            )

        return HarnessRunResult(
            case_id=sandbox.case_id,
            modality=sandbox.modality,
            tool_calls_count=tool_calls_count,
            latency_ms=elapsed_ms,
            visual_tokens_used=self.budget_plugin.total_visual_tokens_used,
            api_prompt_tokens=api_prompt_tokens,
            api_completion_tokens=api_completion_tokens,
            pruned_images_count=pruned_total,
            hallucination_guarded=guarded,
            trajectory_path=str(self.trajectory_plugin.file_path) if self.trajectory_plugin else None,
            report=report,
            step_traces=step_traces,
            evidence_validation=getattr(self.guard_plugin, "last_result", None),
            task_state=task_sm.snapshot(),
            finish_reason=last_finish_reason or "stop",
            steps_used=steps_used,
            final_messages=messages,
            lesion_profile=lesion_profile,
            annotated_image_b64=annotated_b64,
            medical_report_markdown=med_report_md,
            medical_report_html=med_report_html,
        )

    def _invoke_model(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        on_reasoning: Optional[Callable[[str], None]],
        on_content: Optional[Callable[[str], None]],
    ) -> LLMResponse:
        try:
            return self.model_plugin.chat(
                messages=messages,
                tools=tools,
                on_reasoning=on_reasoning,
                on_content=on_content,
            )
        except TypeError:
            try:
                return self.model_plugin.chat(messages=messages, tools=tools, on_reasoning=on_reasoning)
            except TypeError:
                return self.model_plugin.chat(messages=messages, tools=tools)
