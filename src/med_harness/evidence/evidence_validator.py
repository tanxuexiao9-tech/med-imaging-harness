from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from med_harness.evidence.evidence_manager import EvidenceManager


@dataclass
class EvidenceValidationResult:
    valid: bool
    status: str  # verified | unverified | invalid_reference | coordinate_mismatch | source_missing | insufficient_evidence
    errors: List[str] = field(default_factory=list)
    verified_evidence_ids: List[str] = field(default_factory=list)
    rejected_evidence_ids: List[str] = field(default_factory=list)


class EvidenceGuard:
    """
    P0 任务 1 重构后的反幻觉证据校验器：
    1. 严禁无证据时自动补录或伪造默认坐标 -> 直接返回 status='insufficient_evidence'；
    2. 严禁引用不存在的 Evidence ID -> 拒绝并记录 invalid_reference；
    3. 模型篡改已提交证据坐标 -> 恢复沙盒原始坐标并记录 coordinate_mismatch；
    4. 缺失真实视图来源（source_view_id 无效）-> 拒绝标为 verified，记录 source_missing。
    """

    def validate_report_evidences(self, parsed_report: Dict[str, Any], manager: EvidenceManager) -> EvidenceValidationResult:
        raw_evs = parsed_report.get("evidences") or []
        all_committed = manager.all_records()

        if not all_committed:
            # 严禁自动造证据！将报告中的引用全部拒绝，状态标记为 insufficient_evidence
            rejected = [str(item.get("evidence_id", f"UNREF-{i+1}")) for i, item in enumerate(raw_evs)]
            parsed_report["evidences"] = []
            parsed_report["verification_status"] = "insufficient_evidence"
            return EvidenceValidationResult(
                valid=False,
                status="insufficient_evidence",
                errors=["没有任何通过工具真实提交并关联视图的证据，拒绝标记为已验证诊断。"],
                verified_evidence_ids=[],
                rejected_evidence_ids=rejected,
            )

        if not raw_evs:
            parsed_report["evidences"] = []
            parsed_report["verification_status"] = "insufficient_evidence"
            return EvidenceValidationResult(
                valid=False,
                status="insufficient_evidence",
                errors=["模型最终报告未引用任何已提交的 Evidence ID。"],
                verified_evidence_ids=[],
                rejected_evidence_ids=[],
            )

        errors: List[str] = []
        verified_ids: List[str] = []
        rejected_ids: List[str] = []
        reconciled: List[Dict[str, Any]] = []
        primary_status = "verified"

        for item in raw_evs:
            eid = str(item.get("evidence_id", ""))
            real_ev = manager.get(eid)
            if real_ev is None:
                rejected_ids.append(eid or "UNKNOWN")
                errors.append(f"invalid_reference: 报告引用了不存在的 Evidence ID '{eid}'")
                primary_status = "invalid_reference"
                continue

            if real_ev["verification_status"] == "source_missing" or not real_ev.get("source_view_id"):
                rejected_ids.append(eid)
                errors.append(f"source_missing: 证据 '{eid}' 缺少真实影像视图来源")
                if primary_status == "verified":
                    primary_status = "source_missing"
                reconciled.append(dict(real_ev))
                continue

            if not real_ev.get("verified", False):
                rejected_ids.append(eid)
                errors.append(f"unverified: 证据 '{eid}' 未通过空间校验 ({real_ev.get('validation_reason')})")
                if primary_status == "verified":
                    primary_status = "unverified"
                reconciled.append(dict(real_ev))
                continue

            # 核对模型是否篡改了已提交证据的坐标
            reported_box = item.get("bbox_norm")
            if reported_box is not None and list(reported_box) != list(real_ev["bbox_norm"]):
                errors.append(
                    f"coordinate_mismatch: 证据 '{eid}' 报告坐标 {reported_box} 与沙盒真实坐标 {real_ev['bbox_norm']} 不一致，已恢复原始坐标"
                )
                if primary_status == "verified":
                    primary_status = "coordinate_mismatch"

            # 始终以沙盒真实记录为准，保留模型补充的临床征象描述
            fixed = dict(real_ev)
            if item.get("finding"):
                fixed["finding"] = item["finding"]
            reconciled.append(fixed)
            verified_ids.append(eid)

        parsed_report["evidences"] = reconciled
        is_valid = len(verified_ids) > 0 and len(errors) == 0
        final_status = "verified" if is_valid else primary_status
        parsed_report["verification_status"] = final_status

        return EvidenceValidationResult(
            valid=is_valid,
            status=final_status,
            errors=errors,
            verified_evidence_ids=verified_ids,
            rejected_evidence_ids=rejected_ids,
        )
