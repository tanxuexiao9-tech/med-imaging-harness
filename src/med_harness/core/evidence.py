from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ViewRecord:
    """每一次沙盒向模型渲染真实视图时落盘的不可变视图凭证。"""

    view_id: str
    source_tool: str
    modality: str
    anchor: str  # e.g. axial_slice_28 / frames_12_30 / wsi_level0
    image_size: Tuple[int, int]  # (width, height)
    orig_frame_size: Tuple[int, int]  # (orig_w, orig_h)
    parent_crop_norm: List[int] = field(default_factory=lambda: [0, 0, 1000, 1000])
    spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    is_overview: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    def map_norm_box_to_orig_norm(self, local_bbox_norm: List[int]) -> List[int]:
        """将当前视图内的归一化坐标映射回原始全图归一化坐标 [0, 1000]。"""
        px1, py1, px2, py2 = self.parent_crop_norm
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)
        x1 = int(round(px1 + local_bbox_norm[0] / 1000.0 * pw))
        y1 = int(round(py1 + local_bbox_norm[1] / 1000.0 * ph))
        x2 = int(round(px1 + local_bbox_norm[2] / 1000.0 * pw))
        y2 = int(round(py1 + local_bbox_norm[3] / 1000.0 * ph))
        return [max(0, min(1000, v)) for v in (x1, y1, x2, y2)]

    def map_norm_box_to_orig_pixels(self, orig_bbox_norm: List[int]) -> List[int]:
        ow, oh = self.orig_frame_size
        return [
            max(0, min(ow, int(round(orig_bbox_norm[0] / 1000.0 * ow)))),
            max(0, min(oh, int(round(orig_bbox_norm[1] / 1000.0 * oh)))),
            max(0, min(ow, int(round(orig_bbox_norm[2] / 1000.0 * ow)))),
            max(0, min(oh, int(round(orig_bbox_norm[3] / 1000.0 * oh)))),
        ]

    def estimate_physical_mm(self, orig_pixel_bbox: List[int]) -> Tuple[float, float]:
        pw = max(1, orig_pixel_bbox[2] - orig_pixel_bbox[0])
        ph = max(1, orig_pixel_bbox[3] - orig_pixel_bbox[1])
        # spacing_mm = (z_mm, y_mm, x_mm)
        return round(pw * self.spacing_mm[2], 2), round(ph * self.spacing_mm[1], 2)


class ViewRegistry:
    """病例会话级真实视图注册表：严禁任何未注册的 view_id 通过证据校验。"""

    def __init__(self) -> None:
        self._views: Dict[str, ViewRecord] = {}
        self._counter = 0

    def register(
        self,
        source_tool: str,
        modality: str,
        anchor: str,
        image_size: Tuple[int, int],
        orig_frame_size: Tuple[int, int],
        parent_crop_norm: Optional[List[int]] = None,
        spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        is_overview: bool = False,
        meta: Optional[Dict[str, Any]] = None,
    ) -> ViewRecord:
        self._counter += 1
        vid = f"VW-{self._counter:02d}"
        rec = ViewRecord(
            view_id=vid,
            source_tool=source_tool,
            modality=modality,
            anchor=anchor,
            image_size=image_size,
            orig_frame_size=orig_frame_size,
            parent_crop_norm=parent_crop_norm or [0, 0, 1000, 1000],
            spacing_mm=spacing_mm,
            is_overview=is_overview,
            meta=meta or {},
        )
        self._views[vid] = rec
        return rec

    def get(self, view_id: str) -> Optional[ViewRecord]:
        return self._views.get(view_id)

    def latest_detailed_view(self) -> Optional[ViewRecord]:
        for rec in reversed(list(self._views.values())):
            if not rec.is_overview:
                return rec
        return next(reversed(list(self._views.values())), None) if self._views else None

    def list_ids(self) -> List[str]:
        return list(self._views.keys())


@dataclass
class ValidationResult:
    verified: bool
    reason: str
    source_view_id: Optional[str]
    orig_bbox_norm: List[int]
    orig_pixel_bbox: List[int]
    physical_size_mm: Tuple[float, float]


class SpatialValidator:
    """
    空间与证据来源校验器（硬铁律）：
    1. 必须关联 ViewRegistry 中真实存在的 source_view_id；无真实视图来源一律 verified=False；
    2. 校验归一化坐标合法性（0<=x1<x2<=1000, 0<=y1<y2<=1000，且面积不为退化点/整图敷衍框）；
    3. 完成局部 ROI 视图坐标 -> 原图全局坐标 -> 物理毫米尺寸映射。
    """

    def validate(
        self,
        registry: ViewRegistry,
        source_view_id: Optional[str],
        bbox_norm: List[int],
        coord_space: str = "global",
    ) -> ValidationResult:
        if not source_view_id or registry.get(source_view_id) is None:
            return ValidationResult(
                verified=False,
                reason=f"UNVERIFIED: 缺少或无效的真实视图来源 source_view_id='{source_view_id}'（已注册视图：{registry.list_ids()}）",
                source_view_id=None,
                orig_bbox_norm=[0, 0, 0, 0],
                orig_pixel_bbox=[0, 0, 0, 0],
                physical_size_mm=(0.0, 0.0),
            )

        if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) != 4:
            return ValidationResult(
                verified=False,
                reason="UNVERIFIED: bbox_norm 格式非法，必须为 4 元整数列表 [x1, y1, x2, y2]",
                source_view_id=source_view_id,
                orig_bbox_norm=[0, 0, 0, 0],
                orig_pixel_bbox=[0, 0, 0, 0],
                physical_size_mm=(0.0, 0.0),
            )

        x1, y1, x2, y2 = [int(v) for v in bbox_norm]
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            return ValidationResult(
                verified=False,
                reason=f"UNVERIFIED: 坐标越界或反向 [{x1}, {y1}, {x2}, {y2}]",
                source_view_id=source_view_id,
                orig_bbox_norm=[x1, y1, x2, y2],
                orig_pixel_bbox=[0, 0, 0, 0],
                physical_size_mm=(0.0, 0.0),
            )

        area_pct = ((x2 - x1) * (y2 - y1)) / 10000.0
        if area_pct < 0.05 or area_pct > 95.0:
            return ValidationResult(
                verified=False,
                reason=f"UNVERIFIED: 定位框面积占比异常（{area_pct:.2f}%），疑似退化点或整图敷衍框",
                source_view_id=source_view_id,
                orig_bbox_norm=[x1, y1, x2, y2],
                orig_pixel_bbox=[0, 0, 0, 0],
                physical_size_mm=(0.0, 0.0),
            )

        view = registry.get(source_view_id)
        assert view is not None
        orig_norm = view.map_norm_box_to_orig_norm([x1, y1, x2, y2]) if coord_space == "local" else [x1, y1, x2, y2]
        orig_px = view.map_norm_box_to_orig_pixels(orig_norm)
        phys_mm = view.estimate_physical_mm(orig_px)

        return ValidationResult(
            verified=True,
            reason=f"VERIFIED: 已溯源至真实视图 {view.view_id} ({view.source_tool} @ {view.anchor})",
            source_view_id=view.view_id,
            orig_bbox_norm=orig_norm,
            orig_pixel_bbox=orig_px,
            physical_size_mm=phys_mm,
        )
