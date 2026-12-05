from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from med_harness.spatial.coordinate_transform import CoordinateTransformer
from med_harness.spatial.geometry import ROITransform, VolumeGeometry


@dataclass
class SpatialCheckResult:
    valid: bool
    status: str  # verified | coordinate_mismatch | out_of_bounds | invalid_format
    reason: str
    orig_bbox_norm: Optional[List[int]] = None
    orig_pixel_bbox: Optional[List[int]] = None
    voxel_coordinate: Optional[List[float]] = None
    physical_coordinate_mm: Optional[List[float]] = None
    coordinate_system: Optional[str] = None


class SpatialValidator:
    """
    空间边界与坐标一致性校验器：
    - 严禁静默裁剪越界坐标；
    - 验证归一化框 [x1, y1, x2, y2] 合法性（长度=4、顺序正确、范围 [0, 1000]、面积非退化）；
    - 若具备三维 VolumeGeometry，则精确计算中心点 Voxel 与 Physical(mm) 坐标并校验是否越界。
    """

    def __init__(self, transformer: Optional[CoordinateTransformer] = None) -> None:
        self.transformer = transformer or CoordinateTransformer()

    def validate_bbox_norm(self, bbox_norm: List[int]) -> Tuple[bool, str]:
        if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) != 4:
            return False, "bbox_norm 必须为 4 元整数列表 [x1, y1, x2, y2]"
        try:
            x1, y1, x2, y2 = [int(v) for v in bbox_norm]
        except Exception:
            return False, f"bbox_norm 包含非整数项: {bbox_norm}"
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            return False, f"bbox_norm 越界或顺序非法: [{x1}, {y1}, {x2}, {y2}]"
        area_pct = ((x2 - x1) * (y2 - y1)) / 10000.0
        if area_pct < 0.05 or area_pct > 95.0:
            return False, f"bbox_norm 面积占比异常 ({area_pct:.2f}%)"
        return True, "ok"

    def validate_and_map(
        self,
        bbox_norm: List[int],
        orig_frame_size: Tuple[int, int],
        roi_transform: Optional[ROITransform] = None,
        coord_space: str = "global",
        geometry: Optional[VolumeGeometry] = None,
        axis: str = "axial",
        slice_index: Optional[int] = None,
    ) -> SpatialCheckResult:
        ok, msg = self.validate_bbox_norm(bbox_norm)
        if not ok:
            return SpatialCheckResult(valid=False, status="out_of_bounds", reason=msg)

        x1, y1, x2, y2 = [int(v) for v in bbox_norm]
        ow, oh = orig_frame_size

        if coord_space == "local" and roi_transform is not None:
            try:
                p1 = self.transformer.roi_to_original((x1 / 1000.0 * roi_transform.roi_width, y1 / 1000.0 * roi_transform.roi_height), roi_transform)
                p2 = self.transformer.roi_to_original((x2 / 1000.0 * roi_transform.roi_width, y2 / 1000.0 * roi_transform.roi_height), roi_transform)
            except ValueError as e:
                return SpatialCheckResult(valid=False, status="out_of_bounds", reason=str(e))
            orig_px = [int(round(p1[0])), int(round(p1[1])), int(round(p2[0])), int(round(p2[1]))]
            orig_norm = [
                int(round(orig_px[0] / max(ow, 1) * 1000)),
                int(round(orig_px[1] / max(oh, 1) * 1000)),
                int(round(orig_px[2] / max(ow, 1) * 1000)),
                int(round(orig_px[3] / max(oh, 1) * 1000)),
            ]
        else:
            orig_norm = [x1, y1, x2, y2]
            orig_px = [
                int(round(x1 / 1000.0 * ow)),
                int(round(y1 / 1000.0 * oh)),
                int(round(x2 / 1000.0 * ow)),
                int(round(y2 / 1000.0 * oh)),
            ]

        if not (0 <= orig_px[0] < orig_px[2] <= ow and 0 <= orig_px[1] < orig_px[3] <= oh):
            return SpatialCheckResult(
                valid=False,
                status="out_of_bounds",
                reason=f"映射后原图像素框 {orig_px} 超出图像尺寸 ({ow}, {oh})",
            )

        voxel_coord = None
        phys_coord = None
        coord_sys = None
        if geometry is not None and slice_index is not None:
            cx_px = (orig_px[0] + orig_px[2]) / 2.0
            cy_px = (orig_px[1] + orig_px[3]) / 2.0
            try:
                vox = self.transformer.slice_2d_to_voxel(axis, slice_index, cx_px, cy_px, geometry)
                phys = self.transformer.voxel_to_physical(vox, geometry)
            except ValueError as e:
                return SpatialCheckResult(valid=False, status="out_of_bounds", reason=str(e))
            voxel_coord = [round(v, 3) for v in vox]
            phys_coord = [round(v, 4) for v in phys]
            coord_sys = geometry.coordinate_system

        return SpatialCheckResult(
            valid=True,
            status="verified",
            reason="空间边界与物理坐标校验通过",
            orig_bbox_norm=orig_norm,
            orig_pixel_bbox=orig_px,
            voxel_coordinate=voxel_coord,
            physical_coordinate_mm=phys_coord,
            coordinate_system=coord_sys,
        )
