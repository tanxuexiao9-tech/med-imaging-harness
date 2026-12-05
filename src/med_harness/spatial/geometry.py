from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class VolumeGeometry:
    """
    三维医学体数据完整物理几何描述（双精度 float64）：
    - shape: (Z, Y, X) 数组维度
    - spacing: (sz, sy, sx) 单位 mm（分别对应 Z/Y/X 轴）
    - origin: (ox, oy, oz) 患者物理空间原点（mm，对应 coordinate_system）
    - direction: 3x3 方向余弦矩阵（行主序 9 元组或 3x3 ndarray，列对应 X/Y/Z 轴方向）
    - coordinate_system: "LPS"（DICOM / SimpleITK 默认）或 "RAS"（NIfTI 默认）
    """

    shape: Tuple[int, int, int]
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: Tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    coordinate_system: str = "LPS"
    affine: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def direction_matrix(self) -> np.ndarray:
        mat = np.asarray(self.direction, dtype=np.float64).reshape((3, 3))
        return mat

    def affine_matrix(self) -> np.ndarray:
        """返回将 (ix, iy, iz, 1) 映射到物理空间 (px, py, pz, 1) 的 4x4 双精度仿射矩阵。"""
        if self.affine is not None:
            return np.asarray(self.affine, dtype=np.float64).reshape((4, 4))
        d = self.direction_matrix()
        # spacing is stored as (sz, sy, sx); scale columns by (sx, sy, sz)
        sz, sy, sx = [float(v) for v in self.spacing]
        scales = np.diag([sx, sy, sz])
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = d @ scales
        aff[:3, 3] = np.asarray(self.origin, dtype=np.float64)
        return aff


@dataclass(frozen=True)
class ROITransform:
    """局部 ROI 视图与原始二维切面/图像之间的精确像素级映射参数。"""

    orig_width: int
    orig_height: int
    crop_x1: int
    crop_y1: int
    crop_x2: int
    crop_y2: int
    roi_width: int
    roi_height: int

    def validate(self) -> None:
        if not (0 <= self.crop_x1 < self.crop_x2 <= self.orig_width):
            raise ValueError(f"Invalid ROI X bounds: [{self.crop_x1}, {self.crop_x2}] vs width {self.orig_width}")
        if not (0 <= self.crop_y1 < self.crop_y2 <= self.orig_height):
            raise ValueError(f"Invalid ROI Y bounds: [{self.crop_y1}, {self.crop_y2}] vs height {self.orig_height}")
        if self.roi_width <= 0 or self.roi_height <= 0:
            raise ValueError("ROI output dimensions must be positive")
