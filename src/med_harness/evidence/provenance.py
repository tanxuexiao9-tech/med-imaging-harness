from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from med_harness.spatial.geometry import ROITransform, VolumeGeometry


@dataclass
class ViewRecord:
    """每次沙盒渲染真实影像视图时登记的不可变溯源凭证。"""

    view_id: str
    case_id: str
    modality: str
    source_file: str
    source_tool: str
    source_tool_call_id: str
    anchor: str
    image_size: Tuple[int, int]
    orig_frame_size: Tuple[int, int]
    axis: str = "axial"
    slice_index: Optional[int] = None
    frame_index: Optional[int] = None
    wsi_level: Optional[int] = None
    roi_transform: Optional[ROITransform] = None
    geometry: Optional[VolumeGeometry] = None
    is_overview: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


class ViewRegistry:
    """病例会话级真实视图注册表：无注册视图记录的坐标严禁标记为 verified。"""

    def __init__(self) -> None:
        self._views: Dict[str, ViewRecord] = {}
        self._counter = 0

    def register(
        self,
        case_id: str,
        modality: str,
        source_file: str,
        source_tool: str,
        anchor: str,
        image_size: Tuple[int, int],
        orig_frame_size: Tuple[int, int],
        source_tool_call_id: str = "init_overview",
        axis: str = "axial",
        slice_index: Optional[int] = None,
        frame_index: Optional[int] = None,
        wsi_level: Optional[int] = None,
        roi_transform: Optional[ROITransform] = None,
        geometry: Optional[VolumeGeometry] = None,
        is_overview: bool = False,
        meta: Optional[Dict[str, Any]] = None,
    ) -> ViewRecord:
        self._counter += 1
        vid = f"VW-{self._counter:02d}"
        rec = ViewRecord(
            view_id=vid,
            case_id=case_id,
            modality=modality,
            source_file=source_file,
            source_tool=source_tool,
            source_tool_call_id=source_tool_call_id,
            anchor=anchor,
            image_size=image_size,
            orig_frame_size=orig_frame_size,
            axis=axis,
            slice_index=slice_index,
            frame_index=frame_index,
            wsi_level=wsi_level,
            roi_transform=roi_transform,
            geometry=geometry,
            is_overview=is_overview,
            meta=meta or {},
        )
        self._views[vid] = rec
        return rec

    def get(self, view_id: Optional[str]) -> Optional[ViewRecord]:
        if not view_id:
            return None
        return self._views.get(view_id)

    def latest_detailed_view(self) -> Optional[ViewRecord]:
        for rec in reversed(list(self._views.values())):
            if not rec.is_overview:
                return rec
        return next(reversed(list(self._views.values())), None) if self._views else None

    def list_ids(self) -> List[str]:
        return list(self._views.keys())
