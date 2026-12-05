from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from med_harness.evidence.provenance import ViewRecord, ViewRegistry
from med_harness.spatial.spatial_validator import SpatialValidator


class EvidenceManager:
    """
    统一证据管理器：
    - 管理会话内全部已提交证据（覆盖 CT/MRI/超声/动态影像/WSI 统一结构）；
    - 提交时强制校验 source_view_id 必须存在于 ViewRegistry，并通过 SpatialValidator 完成原图与物理坐标映射；
    - 严禁自动补造默认坐标或将无视图来源坐标标为 verified。
    """

    def __init__(self, view_registry: Optional[ViewRegistry] = None, spatial_validator: Optional[SpatialValidator] = None) -> None:
        self.view_registry = view_registry or ViewRegistry()
        self.spatial_validator = spatial_validator or SpatialValidator()
        self._evidences: Dict[str, Dict[str, Any]] = {}
        self._counter = 0

    def commit(
        self,
        case_id: str,
        modality: str,
        modality_anchor: str,
        bbox_norm: Optional[List[int]],
        finding: str,
        source_view_id: Optional[str] = None,
        source_tool_call_id: str = "commit_evidence",
        coord_space: str = "global",
        confidence: Optional[float] = None,
        mask_path: Optional[str] = None,
        evidence_source_type: str = 'observed',
        model_id: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._counter += 1
        ev_id = f"EV-{self._counter:02d}"

        view: Optional[ViewRecord] = self.view_registry.get(source_view_id)
        if view is None:
            record = {
                "evidence_id": ev_id,
                "case_id": case_id,
                "modality": modality,
                "source_file": "",
                "source_view_id": source_view_id or "",
                "source_tool_call_id": source_tool_call_id,
                "finding": finding,
                "modality_anchor": modality_anchor,
                "bbox_norm": bbox_norm,
                "orig_pixel_bbox": None,
                "voxel_coordinate": None,
                "physical_coordinate_mm": None,
                "coordinate_system": None,
                "slice_index": None,
                "frame_index": None,
                "mask_path": mask_path,
                "confidence": confidence,
                "verified": False,
                "verification_status": "source_missing",
                "validation_reason": f"source_missing: 找不到真实视图来源 '{source_view_id}'（已注册视图：{self.view_registry.list_ids()}）",
            }
            self._evidences[ev_id] = record
            return record

        if bbox_norm is None:
            record = {
                "evidence_id": ev_id,
                "case_id": case_id,
                "modality": modality,
                "source_file": view.source_file,
                "source_view_id": view.view_id,
                "source_tool_call_id": source_tool_call_id,
                "finding": finding,
                "modality_anchor": modality_anchor,
                "bbox_norm": None,
                "orig_pixel_bbox": None,
                "voxel_coordinate": None,
                "physical_coordinate_mm": None,
                "coordinate_system": view.geometry.coordinate_system if view.geometry else None,
                "slice_index": view.slice_index,
                "frame_index": view.frame_index,
                "mask_path": mask_path,
                "confidence": confidence,
                "verified": False,
                "verification_status": "unverified",
                "validation_reason": "unverified: 未提供 bbox_norm 空间坐标",
            }
            self._evidences[ev_id] = record
            return record

        check = self.spatial_validator.validate_and_map(
            bbox_norm=bbox_norm,
            orig_frame_size=view.orig_frame_size,
            roi_transform=view.roi_transform,
            coord_space=coord_space,
            geometry=view.geometry,
            axis=view.axis,
            slice_index=view.slice_index,
        )

        record = {
            "evidence_id": ev_id,
            "case_id": case_id,
            "modality": view.modality,
            "source_file": view.source_file,
            "source_view_id": view.view_id,
            "source_tool_call_id": source_tool_call_id,
            "finding": finding,
            "modality_anchor": modality_anchor or view.anchor,
            "bbox_norm": check.orig_bbox_norm if check.valid else bbox_norm,
            "orig_pixel_bbox": check.orig_pixel_bbox,
            "voxel_coordinate": check.voxel_coordinate,
            "physical_coordinate_mm": check.physical_coordinate_mm,
            "coordinate_system": check.coordinate_system,
            "slice_index": view.slice_index,
            "frame_index": view.frame_index,
            "mask_path": mask_path,
            "confidence": confidence,
            "evidence_source_type": evidence_source_type,
            "model_id": model_id,
            "model_version": model_version,
            "created_at": round(time.time(), 3),
            "verified": check.valid,
            "verification_status": "verified" if check.valid else "coordinate_mismatch",
            "validation_reason": f"verified: 溯源至 {view.view_id} ({view.source_tool} @ {view.anchor})" if check.valid else check.reason,
        }
        self._evidences[ev_id] = record
        return record

    def get(self, evidence_id: str) -> Optional[Dict[str, Any]]:
        return self._evidences.get(evidence_id)

    def all_records(self) -> List[Dict[str, Any]]:
        return list(self._evidences.values())
