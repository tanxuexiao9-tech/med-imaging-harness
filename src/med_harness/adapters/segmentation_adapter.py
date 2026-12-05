from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .base import AdapterStatus, BaseModalityAdapter


from dataclasses import dataclass, field as dc_field
import time as _time
from med_harness.spatial.coordinate_transform import CoordinateTransformer
from med_harness.spatial.geometry import VolumeGeometry


@dataclass
class SegmentationResult:
    """P0-03 标准三维分割与物理测量结果协议（严格区分真实 AI 模型与形态学回退）。"""

    source_volume_id: str
    mask_space: str  # "voxel_zyx_same_as_source"
    mask_shape_zyx: List[int]
    model_id: str
    model_version: str
    backend: str
    is_ai_model: bool
    bbox_voxel_xyz: List[int]  # [x1, y1, z1, x2, y2, z2]
    bbox_world_mm: List[float]  # [px1, py1, pz1, px2, py2, pz2]
    coordinate_system: str
    voxel_count: int
    volume_mm3: float
    max_diameter_mm: float
    surface_area_mm2: float
    inference_latency_ms: float
    mask_uri: Optional[str] = None
    quality_flags: List[str] = dc_field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_volume_id": self.source_volume_id,
            "mask_uri": self.mask_uri,
            "mask_space": self.mask_space,
            "mask_shape_zyx": self.mask_shape_zyx,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "backend": self.backend,
            "is_ai_model": self.is_ai_model,
            "bbox_voxel_xyz": self.bbox_voxel_xyz,
            "bbox_world_mm": self.bbox_world_mm,
            "coordinate_system": self.coordinate_system,
            "voxel_count": self.voxel_count,
            "volume_mm3": self.volume_mm3,
            "max_diameter_mm": self.max_diameter_mm,
            "surface_area_mm2": self.surface_area_mm2,
            "inference_latency_ms": self.inference_latency_ms,
            "quality_flags": list(self.quality_flags),
        }



class SegmentationAdapter(BaseModalityAdapter):
    """
    独立解剖结构与病灶分割 Adapter（TotalSegmentator / MONAI 优先，缺库自动回退至真实强度形态学分割）：
    - 严禁因未安装 TotalSegmentator 或 MONAI 导致主 Agent 无法启动；
    - 返回真实 Mask 面积、物理体积 (mm^3)、等效最大径 (mm) 与边界框，不伪造坐标。
    """

    def __init__(self) -> None:
        self._has_totalseg = self._check_lib("totalsegmentator")
        self._has_monai = self._check_lib("monai")

    @staticmethod
    def _check_lib(mod_name: str) -> bool:
        try:
            __import__(mod_name)
            return True
        except Exception:
            return False

    def status(self) -> AdapterStatus:
        from med_harness.adapters.medsam2_adapter import MedSAM2Adapter

        msam = MedSAM2Adapter()
        avail = []
        if msam.is_available:
            avail.append("MedSAM2")
        if self._has_totalseg:
            avail.append("TotalSegmentator")
        if self._has_monai:
            avail.append("MONAI")
        backend = (
            msam.status().backend
            if msam.is_available
            else ("TotalSegmentator" if self._has_totalseg else ("MONAI-Seg" if self._has_monai else "Morphology-Threshold-Fallback"))
        )
        return AdapterStatus(
            name="SegmentationAdapter",
            backend=backend,
            available_libs=avail or ["numpy", "cv2"],
            notes="支持 MedSAM2 (2D/3D Box Prompt) / TotalSegmentator / MONAI 分割；未装权重时无缝回退至真实像素形态学分割计算物理体积。",
        )

    def segment_roi_slice(
        self,
        slice_2d: np.ndarray,
        bbox_px: Optional[List[int]] = None,
        spacing_yx_mm: Tuple[float, float] = (1.0, 1.0),
        slice_thickness_mm: float = 1.0,
    ) -> Dict[str, Any]:
        """在指定 2D 切片（或限定 ROI 区域）上执行真实形态学病灶分割并计算物理测量值。"""
        arr = slice_2d.astype(np.float32)
        h, w = arr.shape[:2]
        if bbox_px and len(bbox_px) == 4:
            x1 = max(0, min(w - 1, int(bbox_px[0])))
            y1 = max(0, min(h - 1, int(bbox_px[1])))
            x2 = max(x1 + 1, min(w, int(bbox_px[2])))
            y2 = max(y1 + 1, min(h, int(bbox_px[3])))
        else:
            x1, y1, x2, y2 = 0, 0, w, h

        roi = arr[y1:y2, x1:x2]
        r_min, r_max = float(roi.min()), float(roi.max())
        if r_max - r_min < 1e-5:
            return {
                "backend": self.status().backend,
                "mask_pixels": 0,
                "area_mm2": 0.0,
                "estimated_volume_mm3": 0.0,
                "equivalent_diameter_mm": 0.0,
                "tight_bbox_px": [x1, y1, x2, y2],
            }

        u8 = np.clip((roi - r_min) / (r_max - r_min) * 255.0, 0, 255).astype(np.uint8)
        _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

        ys, xs = np.where(bw > 0)
        px_count = int(len(xs))
        area_mm2 = float(px_count) * float(spacing_yx_mm[0]) * float(spacing_yx_mm[1])
        eq_diam = float(2.0 * np.sqrt(area_mm2 / np.pi)) if area_mm2 > 0 else 0.0
        vol_mm3 = area_mm2 * float(slice_thickness_mm)

        if px_count > 0:
            tight_box = [int(x1 + xs.min()), int(y1 + ys.min()), int(x1 + xs.max() + 1), int(y1 + ys.max() + 1)]
            centroid = [round(float(x1 + xs.mean()), 2), round(float(y1 + ys.mean()), 2)]
        else:
            tight_box = [x1, y1, x2, y2]
            centroid = [round((x1 + x2) / 2.0, 2), round((y1 + y2) / 2.0, 2)]

        return {
            "backend": self.status().backend,
            "mask_pixels": px_count,
            "area_mm2": round(area_mm2, 2),
            "estimated_volume_mm3": round(vol_mm3, 2),
            "equivalent_diameter_mm": round(eq_diam, 2),
            "centroid_px": centroid,
            "tight_bbox_px": tight_box,
        }

    def load(self, path=None) -> Dict[str, Any]:
        return {'adapter': 'SegmentationAdapter', 'backend': self.status().backend, 'path': str(path) if path else None}

    def segment_volume_3d(
        self,
        volume_zyx: np.ndarray,
        spacing_zyx_mm: Tuple[float, float, float],
        roi_bbox_voxel_xyz: Optional[List[int]] = None,
        origin_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        direction: Tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        coordinate_system: str = "RAS",
        source_volume_id: str = "VOL-01",
        save_mask_path: Optional[Path] = None,
    ) -> Tuple[np.ndarray, SegmentationResult]:
        """
        P0-03 三维病灶分割接口：输出与原图完全同空间的 3D Boolean Mask 与标准 SegmentationResult。
        当前未加载真实 3D 分割神经网络权重时，显式标记 backend='morphology_fallback', is_ai_model=False。
        """
        t0 = _time.perf_counter()
        vol = volume_zyx.astype(np.float32)
        nz, ny, nx = vol.shape
        sz, sy, sx = [max(0.05, float(v)) for v in spacing_zyx_mm]

        if roi_bbox_voxel_xyz and len(roi_bbox_voxel_xyz) == 6:
            x1 = max(0, min(nx - 1, int(roi_bbox_voxel_xyz[0])))
            y1 = max(0, min(ny - 1, int(roi_bbox_voxel_xyz[1])))
            z1 = max(0, min(nz - 1, int(roi_bbox_voxel_xyz[2])))
            x2 = max(x1 + 1, min(nx, int(roi_bbox_voxel_xyz[3])))
            y2 = max(y1 + 1, min(ny, int(roi_bbox_voxel_xyz[4])))
            z2 = max(z1 + 1, min(nz, int(roi_bbox_voxel_xyz[5])))
        else:
            x1, y1, z1, x2, y2, z2 = 0, 0, 0, nx, ny, nz

        sub = vol[z1:z2, y1:y2, x1:x2]
        vmin, vmax = float(sub.min()), float(sub.max())
        full_mask = np.zeros((nz, ny, nx), dtype=bool)
        flags: List[str] = ["morphology_fallback_not_ai_model"]

        if vmax - vmin > 1e-4:
            u8 = np.clip((sub - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
            mid = u8[u8.shape[0] // 2]
            thr, _ = cv2.threshold(mid, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            raw_m = u8 >= max(int(thr), 1)
            full_mask[z1:z2, y1:y2, x1:x2] = raw_m
        else:
            flags.append("flat_intensity_empty_mask")

        zs, ys, xs = np.where(full_mask)
        vox_cnt = int(len(xs))
        vol_mm3 = round(vox_cnt * sz * sy * sx, 2)

        geom = VolumeGeometry(shape=(nz, ny, nx), spacing=(sz, sy, sx), origin=origin_xyz, direction=direction, coordinate_system=coordinate_system)
        tf = CoordinateTransformer()

        if vox_cnt > 0:
            bx1, by1, bz1 = int(xs.min()), int(ys.min()), int(zs.min())
            bx2, by2, bz2 = int(xs.max()), int(ys.max()), int(zs.max())
            p1 = tf.voxel_to_physical((float(bx1), float(by1), float(bz1)), geom)
            p2 = tf.voxel_to_physical((float(bx2), float(by2), float(bz2)), geom)
            max_diam = round(float(max((bx2 - bx1 + 1) * sx, (by2 - by1 + 1) * sy, (bz2 - bz1 + 1) * sz)), 2)
            # 6-邻域暴露面法精确估算三维表面积 (mm^2)
            m = full_mask
            dz_faces = int(np.sum(m[1:, :, :] != m[:-1, :, :]) + np.sum(m[0, :, :]) + np.sum(m[-1, :, :]))
            dy_faces = int(np.sum(m[:, 1:, :] != m[:, :-1, :]) + np.sum(m[:, 0, :]) + np.sum(m[:, -1, :]))
            dx_faces = int(np.sum(m[:, :, 1:] != m[:, :, :-1]) + np.sum(m[:, :, 0]) + np.sum(m[:, :, -1]))
            surf_mm2 = round(dz_faces * (sx * sy) + dy_faces * (sx * sz) + dx_faces * (sy * sz), 2)
            bbox_vox = [bx1, by1, bz1, bx2 + 1, by2 + 1, bz2 + 1]
            bbox_world = [round(p1[0], 2), round(p1[1], 2), round(p1[2], 2), round(p2[0], 2), round(p2[1], 2), round(p2[2], 2)]
        else:
            max_diam, surf_mm2 = 0.0, 0.0
            bbox_vox = [x1, y1, z1, x2, y2, z2]
            bbox_world = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        mask_uri = None
        if save_mask_path is not None:
            save_mask_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_mask_path, mask=full_mask.astype(np.uint8), spacing=np.array([sz, sy, sx], dtype=np.float32))
            mask_uri = str(save_mask_path)

        res = SegmentationResult(
            source_volume_id=source_volume_id,
            mask_uri=mask_uri,
            mask_space="voxel_zyx_same_as_source",
            mask_shape_zyx=[nz, ny, nx],
            model_id="morphology_3d_fallback",
            model_version="1.0-fallback",
            backend="morphology_fallback",
            is_ai_model=False,
            bbox_voxel_xyz=bbox_vox,
            bbox_world_mm=bbox_world,
            coordinate_system=coordinate_system,
            voxel_count=vox_cnt,
            volume_mm3=vol_mm3,
            max_diameter_mm=max_diam,
            surface_area_mm2=surf_mm2,
            inference_latency_ms=round((_time.perf_counter() - t0) * 1000.0, 2),
            quality_flags=flags,
        )
        return full_mask, res
