from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

TaskPhase = Literal[
    "INIT", "INGEST", "TRIAGE", "GLOBAL_VIEW", "CANDIDATE", "ROI_REVIEW",
    "ADJACENT_SLICE_CHECK", "MODEL_VERIFY", "EVIDENCE_COMMIT", "REPORT",
    "EXPLORING", "VERIFYING", "COMPLETED", "FAILED", "RECOVERED"
]


@dataclass
class TokenAccounting:
    """严格区分真实 API 计费 Token 与本地估算 Token，禁止混同。"""

    api_prompt_tokens: int = 0
    api_completion_tokens: int = 0
    estimated_prompt_tokens: int = 0
    estimated_completion_tokens: int = 0
    visual_tokens: int = 0
    api_calls: int = 0
    api_retries: int = 0
    api_failures: int = 0
    token_source: Literal["api_usage", "estimated", "mock"] = "mock"

    def record_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        from_api_usage: bool,
        is_mock: bool = False,
    ) -> None:
        self.api_calls += 1
        if is_mock:
            self.token_source = "mock"
            return
        if from_api_usage and (prompt_tokens > 0 or completion_tokens > 0):
            self.api_prompt_tokens += int(prompt_tokens)
            self.api_completion_tokens += int(completion_tokens)
            self.token_source = "api_usage"
        else:
            self.estimated_prompt_tokens += max(0, int(prompt_tokens))
            self.estimated_completion_tokens += max(0, int(completion_tokens))
            if self.token_source != "api_usage":
                self.token_source = "estimated"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "token_source": self.token_source,
            "api_prompt_tokens": self.api_prompt_tokens,
            "api_completion_tokens": self.api_completion_tokens,
            "api_total_tokens": self.api_prompt_tokens + self.api_completion_tokens,
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "estimated_completion_tokens": self.estimated_completion_tokens,
            "visual_tokens": self.visual_tokens,
            "api_calls": self.api_calls,
            "api_retries": self.api_retries,
            "api_failures": self.api_failures,
        }


@dataclass
class TaskStateMachine:
    """
    Agent 诊断任务状态机与阶段耗时/错误恢复追踪器：
    INIT -> TRIAGE -> EXPLORING -> VERIFYING -> COMPLETED / FAILED / RECOVERED
    """

    case_id: str
    modality: str
    phase: TaskPhase = "INIT"
    phase_history: List[Dict[str, Any]] = field(default_factory=list)
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    recovery_events: List[Dict[str, Any]] = field(default_factory=list)
    token_accounting: TokenAccounting = field(default_factory=TokenAccounting)
    stop_reason: str = ''
    _phase_t0: float = field(default_factory=time.perf_counter)

    def transition(self, next_phase: TaskPhase, note: str = "") -> None:
        now = time.perf_counter()
        elapsed = round((now - self._phase_t0) * 1000.0, 2)
        self.stage_timings_ms[self.phase] = round(self.stage_timings_ms.get(self.phase, 0.0) + elapsed, 2)
        self.phase_history.append({
            "from": self.phase,
            "to": next_phase,
            "elapsed_ms": elapsed,
            "note": note,
        })
        self.phase = next_phase
        self._phase_t0 = now

    def record_recovery(self, step: int, error_type: str, detail: str, action: str) -> None:
        self.recovery_events.append({
            "step": step,
            "error_type": error_type,
            "detail": detail,
            "recovery_action": action,
            "ts": round(time.time(), 3),
        })

    def finalize(self, succeeded: bool, note: str = "", stop_reason: str = "") -> None:
        self.stop_reason = stop_reason or ("evidence_sufficient" if succeeded else "execution_failed")
        if succeeded:
            target: TaskPhase = "RECOVERED" if self.recovery_events else "COMPLETED"
        else:
            target = "FAILED"
        self.transition(target, note=note)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "modality": self.modality,
            "phase": self.phase,
            "stop_reason": self.stop_reason,
            "stage_timings_ms": dict(self.stage_timings_ms),
            "recovery_count": len(self.recovery_events),
            "recovery_events": list(self.recovery_events),
            "token_accounting": self.token_accounting.to_dict(),
            "phase_history": list(self.phase_history),
        }


@dataclass
class ExplorationState:
    """任务 7：ReAct Agent 自主探索状态追踪与重复/无效调用保护。"""

    case_id: str
    modality: str
    current_stage: str = "INIT"
    observed_views: List[str] = field(default_factory=list)
    candidate_findings: List[Dict[str, Any]] = field(default_factory=list)
    verified_evidence_ids: List[str] = field(default_factory=list)
    pending_actions: List[str] = field(default_factory=list)
    failed_actions: List[Dict[str, Any]] = field(default_factory=list)
    consecutive_invalid_calls: int = 0
    cache_hits: int = 0
    exploration_complete: bool = False
    evidence_sufficient: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "modality": self.modality,
            "current_stage": self.current_stage,
            "observed_views": list(self.observed_views),
            "candidate_findings_count": len(self.candidate_findings),
            "verified_evidence_ids": list(self.verified_evidence_ids),
            "pending_actions": list(self.pending_actions),
            "failed_actions_count": len(self.failed_actions),
            "consecutive_invalid_calls": self.consecutive_invalid_calls,
            "cache_hits": self.cache_hits,
            "exploration_complete": self.exploration_complete,
            "evidence_sufficient": self.evidence_sufficient,
        }
