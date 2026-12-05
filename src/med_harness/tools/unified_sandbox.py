from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from med_harness.evidence import EvidenceManager, ViewRegistry
from med_harness.loaders.auto_triage import auto_triage_file
from med_harness.tools.sandbox import CaseSandbox, ToolCallResult


def infer_modality_from_path(path: Path) -> str:
    mod, _, _ = auto_triage_file(path)
    return mod


@dataclass
class UnifiedMultiModalSandbox:
    """
    统一多模态诊断沙盒：在同一病例会话中无缝整合 CT、MRI、超声、动态影像与 WSI 全视野病理切片，
    自动将空间导航、时序分析、多尺度浏览与证据核验路由至对应模态引擎，实现跨尺度/跨模态联合诊断。
    """

    case_id: str
    items: List[Tuple[str, Path]]  # list of (modality, file_path)
    overview_size: int = 896
    roi_size: int = 448
    sandboxes: Dict[str, CaseSandbox] = field(init=False, default_factory=dict)
    view_registry: ViewRegistry = field(default_factory=ViewRegistry)
    evidence_manager: EvidenceManager = field(init=False)
    _last_quant_findings: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.evidence_manager = EvidenceManager(view_registry=self.view_registry)
        for idx, (mod, fpath) in enumerate(self.items):
            key = mod if mod not in self.sandboxes else f"{mod}_{idx}"
            self.sandboxes[key] = CaseSandbox(
                case_id=f"{self.case_id}_{key}",
                modality=mod,
                file_path=fpath,
                overview_size=self.overview_size,
                roi_size=self.roi_size,
                view_registry=self.view_registry,
            )
            self.sandboxes[key].evidence_manager = self.evidence_manager

    @property
    def modality(self) -> str:
        # Primary modality for schema compatibility (first loaded modality)
        return self.items[0][0] if self.items else "ct_3d"

    @property
    def active_modalities(self) -> List[str]:
        return [m for m, _ in self.items]

    def build_initial_overview(self) -> ToolCallResult:
        combined_meta: Dict[str, Any] = {
            "case_id": self.case_id,
            "unified_modalities": self.active_modalities,
            "modality_overviews": {},
        }
        first_img = None
        first_b64 = None
        all_overviews: List[Dict[str, Any]] = []

        for key, sb in self.sandboxes.items():
            ov = sb.build_initial_overview()
            combined_meta["modality_overviews"][key] = ov.text_payload
            if first_img is None:
                first_img = ov.image
                first_b64 = ov.image_b64
                self._last_quant_findings = ov.text_payload.get("quantitative_findings", {})
            all_overviews.append({"modality": key, "image_b64": ov.image_b64, "meta": ov.text_payload})

        combined_meta["quantitative_findings"] = self._last_quant_findings
        res = ToolCallResult(
            text_payload=combined_meta,
            image=first_img,
            image_b64=first_b64,
            image_tag=f"{self.case_id}_unified_overview",
            is_overview=True,
        )
        res.all_overviews = all_overviews  # type: ignore[attr-defined]
        return res

    def _pick_sandbox_for_tool(self, tool_name: str, args: Dict[str, Any]) -> Optional[CaseSandbox]:
        if tool_name == "navigate_3d_volume":
            # Prefer MRI if explicitly mentioned, else CT/MRI
            hint = json.dumps(args, ensure_ascii=False).lower()
            if "mri" in hint and "mri_3d" in self.sandboxes:
                return self.sandboxes["mri_3d"]
            for k, sb in self.sandboxes.items():
                if sb.modality in ("ct_3d", "mri_3d"):
                    return sb
        elif tool_name == "analyze_temporal_frames":
            hint = json.dumps(args, ensure_ascii=False).lower()
            if "ultrasound" in hint and "ultrasound" in self.sandboxes:
                return self.sandboxes["ultrasound"]
            for k, sb in self.sandboxes.items():
                if sb.modality in ("dynamic_video", "ultrasound"):
                    return sb
        elif tool_name == "browse_wsi_pyramid":
            for k, sb in self.sandboxes.items():
                if sb.modality == "wsi_pathology":
                    return sb
        return None

    @property
    def evidences(self) -> List[Dict[str, Any]]:
        return self.evidence_manager.all_records()

    def execute(self, tool_name: str, args: Dict[str, Any], tool_call_id: str = 'tool_call') -> ToolCallResult:
        if tool_name == "commit_evidence_and_measure":
            # 路由到最新渲染过真实视图的子沙盒执行 SpatialValidator 严格溯源校验
            target_sb = next((sb for sb in reversed(list(self.sandboxes.values())) if sb.view_registry.latest_detailed_view()), next(iter(self.sandboxes.values())))
            return target_sb.execute(tool_name, args, tool_call_id=tool_call_id)

        target_sb = self._pick_sandbox_for_tool(tool_name, args)
        if target_sb is None:
            return ToolCallResult(text_payload={"error": f"路由边界拦截：当前会话未载入支持 `{tool_name}` 的模态文件。", "active_modalities": self.active_modalities, "hint": "请根据 active_modalities 选择匹配的模态工具重试。"})
        return target_sb.execute(tool_name, args, tool_call_id=tool_call_id)
