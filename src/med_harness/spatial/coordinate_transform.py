from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from med_harness.spatial.geometry import ROITransform, VolumeGeometry


@dataclass
class TransformRecord:
    input_system: str
    output_system: str
    input_point: Tuple[float, ...]
    output_point: Tuple[float, ...]
    params: Dict[str, Any] = field(default_factory=dict)


class CoordinateTransformer:
    """
    双精度（float64）医学空间坐标转换引擎：
    - 支持 Voxel Index (ix, iy, iz) <-> Physical Coordinate (mm)
    - 支持 LPS <-> RAS 患者物理坐标系互转
    - 支持 ROI 局部像素坐标 <-> 原图二维像素坐标
    - 支持不同解剖切面（axial / coronal / sagittal）2D 坐标 -> 3D Voxel 索引
    - 严禁静默裁剪越界坐标：越界一律抛出 ValueError，并记录每次转换审计日志。
    """

    def __init__(self) -> None:
        self.history: List[TransformRecord] = []

    def _check_voxel_bounds(self, voxel_xyz: Sequence[float], geometry: VolumeGeometry, eps: float = 1e-6) -> None:
        nz, ny, nx = geometry.shape
        ix, iy, iz = [float(v) for v in voxel_xyz]
        if not (-eps <= ix <= nx - 1 + eps and -eps <= iy <= ny - 1 + eps and -eps <= iz <= nz - 1 + eps):
            raise ValueError(
                f"Voxel coordinate ({ix:.4f}, {iy:.4f}, {iz:.4f}) out of volume bounds "
                f"(X:[0,{nx-1}], Y:[0,{ny-1}], Z:[0,{nz-1}])"
            )

    def voxel_to_physical(self, voxel: Sequence[float], geometry: VolumeGeometry, check_bounds: bool = True) -> Tuple[float, float, float]:
        """将体素坐标 (ix, iy, iz) 转换为患者物理坐标 (px, py, pz) mm。"""
        if len(voxel) != 3:
            raise ValueError(f"Expected 3D voxel coordinate (ix, iy, iz), got {voxel}")
        if check_bounds:
            self._check_voxel_bounds(voxel, geometry)
        aff = geometry.affine_matrix()
        vec = np.array([float(voxel[0]), float(voxel[1]), float(voxel[2]), 1.0], dtype=np.float64)
        phys = aff @ vec
        out = (float(phys[0]), float(phys[1]), float(phys[2]))
        self.history.append(
            TransformRecord(
                input_system="voxel_xyz",
                output_system=f"physical_{geometry.coordinate_system}",
                input_point=(float(voxel[0]), float(voxel[1]), float(voxel[2])),
                output_point=out,
                params={"spacing_zyx": geometry.spacing, "origin": geometry.origin},
            )
        )
        return out

    def physical_to_voxel(self, physical: Sequence[float], geometry: VolumeGeometry, check_bounds: bool = True) -> Tuple[float, float, float]:
        """将患者物理坐标 (px, py, pz) mm 逆映射为体素坐标 (ix, iy, iz)。"""
        if len(physical) != 3:
            raise ValueError(f"Expected 3D physical coordinate (px, py, pz), got {physical}")
        aff = geometry.affine_matrix()
        inv_aff = np.linalg.inv(aff)
        vec = np.array([float(physical[0]), float(physical[1]), float(physical[2]), 1.0], dtype=np.float64)
        vox = inv_aff @ vec
        out = (float(vox[0]), float(vox[1]), float(vox[2]))
        if check_bounds:
            self._check_voxel_bounds(out, geometry)
        self.history.append(
            TransformRecord(
                input_system=f"physical_{geometry.coordinate_system}",
                output_system="voxel_xyz",
                input_point=(float(physical[0]), float(physical[1]), float(physical[2])),
                output_point=out,
                params={"spacing_zyx": geometry.spacing, "origin": geometry.origin},
            )
        )
        return out

    def lps_to_ras(self, point: Sequence[float]) -> Tuple[float, float, float]:
        """LPS (Left, Posterior, Superior) -> RAS (Right, Anterior, Superior)：翻转 X 与 Y 符号。"""
        if len(point) != 3:
            raise ValueError(f"Expected 3D LPS point, got {point}")
        out = (-float(point[0]), -float(point[1]), float(point[2]))
        self.history.append(TransformRecord("physical_LPS", "physical_RAS", tuple(float(v) for v in point), out))
        return out

    def ras_to_lps(self, point: Sequence[float]) -> Tuple[float, float, float]:
        """RAS -> LPS：翻转 X 与 Y 符号。"""
        if len(point) != 3:
            raise ValueError(f"Expected 3D RAS point, got {point}")
        out = (-float(point[0]), -float(point[1]), float(point[2]))
        self.history.append(TransformRecord("physical_RAS", "physical_LPS", tuple(float(v) for v in point), out))
        return out

    def roi_to_original(self, point: Sequence[float], roi_transform: ROITransform) -> Tuple[float, float]:
        """将局部 ROI 图像内像素坐标 (rx, ry) 映射回原始二维切面像素坐标 (ox, oy)。"""
        roi_transform.validate()
        rx, ry = float(point[0]), float(point[1])
        if not (0.0 <= rx <= roi_transform.roi_width and 0.0 <= ry <= roi_transform.roi_height):
            raise ValueError(f"ROI point ({rx}, {ry}) out of ROI bounds ({roi_transform.roi_width}, {roi_transform.roi_height})")
        crop_w = float(roi_transform.crop_x2 - roi_transform.crop_x1)
        crop_h = float(roi_transform.crop_y2 - roi_transform.crop_y1)
        ox = roi_transform.crop_x1 + (rx / float(roi_transform.roi_width)) * crop_w
        oy = roi_transform.crop_y1 + (ry / float(roi_transform.roi_height)) * crop_h
        out = (float(ox), float(oy))
        self.history.append(TransformRecord("roi_px", "original_2d_px", (rx, ry), out, {"crop": [roi_transform.crop_x1, roi_transform.crop_y1, roi_transform.crop_x2, roi_transform.crop_y2]}))
        return out

    def original_to_roi(self, point: Sequence[float], roi_transform: ROITransform) -> Tuple[float, float]:
        """将原始二维切面像素坐标 (ox, oy) 映射至局部 ROI 图像内像素坐标 (rx, ry)。"""
        roi_transform.validate()
        ox, oy = float(point[0]), float(point[1])
        if not (roi_transform.crop_x1 <= ox <= roi_transform.crop_x2 and roi_transform.crop_y1 <= oy <= roi_transform.crop_y2):
            raise ValueError(f"Original point ({ox}, {oy}) outside ROI crop window")
        crop_w = float(roi_transform.crop_x2 - roi_transform.crop_x1)
        crop_h = float(roi_transform.crop_y2 - roi_transform.crop_y1)
        rx = ((ox - roi_transform.crop_x1) / crop_w) * float(roi_transform.roi_width)
        ry = ((oy - roi_transform.crop_y1) / crop_h) * float(roi_transform.roi_height)
        out = (float(rx), float(ry))
        self.history.append(TransformRecord("original_2d_px", "roi_px", (ox, oy), out))
        return out

    def slice_2d_to_voxel(self, axis: str, slice_idx: int, px: float, py: float, geometry: VolumeGeometry) -> Tuple[float, float, float]:
        """将指定解剖切面（axial/coronal/sagittal）上的二维像素 (px, py) 映射为三维体素坐标 (ix, iy, iz)。"""
        if axis == "axial":
            vox = (float(px), float(py), float(slice_idx))
        elif axis == "coronal":
            vox = (float(px), float(slice_idx), float(py))
        elif axis == "sagittal":
            vox = (float(slice_idx), float(px), float(py))
        else:
            raise ValueError(f"Unsupported anatomical axis: {axis}")
        self._check_voxel_bounds(vox, geometry)
        self.history.append(TransformRecord(f"slice_2d_{axis}", "voxel_xyz", (float(px), float(py), float(slice_idx)), vox))
        return vox
