from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from med_harness.adapters.base import AdapterStatus, BaseModalityAdapter
from med_harness.adapters.segmentation_adapter import SegmentationResult
from med_harness.loaders.volume_loader import apply_window, encode_pil_base64
from med_harness.spatial.anatomy_locator import _compute_3d_feret_max_diameter, _erode_3d, _label_3d_26
from med_harness.spatial.coordinate_transform import CoordinateTransformer
from med_harness.spatial.geometry import VolumeGeometry


def find_medsam2_checkpoint(explicit_path: Optional[UnionPath] = None) -> Optional[Path]:
    """按优先级自动探测 MedSAM2 权重文件（环境变量 -> 项目目录 -> 用户目录）。"""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_ckpt = os.environ.get("MEDSAM2_CHECKPOINT", "").strip()
    if env_ckpt:
        candidates.append(Path(env_ckpt))
    cwd = Path.cwd()
    home = Path.home()
    for base in (cwd, home / ".med_harness"):
        for rel in (
            "models/MedSAM2_latest.pt",
            "checkpoints/MedSAM2_latest.pt",
            "checkpoints/medsam2_vit_t.pt",
            "MedSAM2_latest.pt",
        ):
            candidates.append(base / rel)
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


UnionPath = Path | str


class MedSAM2Adapter(BaseModalityAdapter):
    """
    MedSAM2 (Segment Anything in 3D Medical Images & Videos) 提示分割适配器：
    - 输入：VLM 或医生给出的病灶「大致位置框 (Box Prompt)」
    - 输出：与原图严格同空间的 2D/3D 精确病灶掩码、3D Feret 最大径、体积、表面积、核心 HU 统计与边缘圆形度
    - 运行模式：
      1) 检测到 torch + sam2 + MedSAM2 权重时，自动启用真实 MedSAM2 神经网络推理（is_ai_model=True）
      2) 离线/无权重/无 PyTorch 环境下，透明回退至本地 Box-Prompted 3D 种子形态学分割（is_ai_model=False），绝不崩溃或伪造
    """

    def __init__(
        self,
        checkpoint_path: Optional[UnionPath] = None,
        model_cfg: str = "configs/sam2.1_hiera_t512.yaml",
        device: Optional[str] = None,
        predictor_override: Any = None,
    ) -> None:
        self.model_cfg = os.environ.get("MEDSAM2_MODEL_CFG", model_cfg)
        self.remote_url = os.environ.get("MEDSAM2_REMOTE_URL", "").strip()
        self.checkpoint_path = find_medsam2_checkpoint(checkpoint_path)
        self._has_torch = self._check_lib("torch")
        self._has_sam2 = self._check_lib("sam2")
        self._device = device or self._detect_device()
        self._predictor: Any = predictor_override
        self._video_predictor: Any = None
        self.last_error: Optional[str] = None

    @staticmethod
    def _check_lib(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    def _detect_device(self) -> str:
        if not self._has_torch:
            return "cpu"
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    @property
    def is_available(self) -> bool:
        if self._predictor is not None:
            return True
        return bool(self._has_torch and self._has_sam2 and self.checkpoint_path is not None)

    def status(self) -> AdapterStatus:
        avail: List[str] = []
        if self._has_torch:
            avail.append("torch")
        if self._has_sam2:
            avail.append("sam2")
        if self.checkpoint_path is not None:
            avail.append(f"ckpt:{self.checkpoint_path.name}")
        if self.is_available:
            return AdapterStatus(
                name="MedSAM2Adapter",
                backend=f"MedSAM2 ({self._device})",
                available_libs=avail or ["medsam2_injected"],
                notes=f"MedSAM2 真实提示分割模型已就绪（device={self._device}，ckpt={self.checkpoint_path}）。",
            )
        return AdapterStatus(
            name="MedSAM2Adapter",
            backend="MedSAM2-Fallback (Morphology-3D)",
            available_libs=avail or ["numpy", "cv2"],
            notes=(
                "未检测到 MedSAM2 权重或 sam2 库，当前自动使用本地 3D 种子形态学兜底。"
                "安装 torch + sam2 并将权重放入 models/MedSAM2_latest.pt（或设置 MEDSAM2_CHECKPOINT）后自动激活真实 MedSAM2。"
            ),
        )

    def load(self, path: Optional[UnionPath] = None) -> Dict[str, Any]:
        if path is not None:
            self.checkpoint_path = find_medsam2_checkpoint(path)
        return {
            "adapter": "MedSAM2Adapter",
            "available": self.is_available,
            "has_torch": self._has_torch,
            "has_sam2": self._has_sam2,
            "device": self._device,
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "remote_url": self.remote_url or None,
            "model_cfg": self.model_cfg,
            "last_error": self.last_error,
            "install_hint": "双击项目根目录 setup_medsam2.bat（免 Git、免 C++ 编译）自动安装并下载 models/MedSAM2_latest.pt",
        }

    def _ensure_image_predictor(self) -> Any:
        if self._predictor is not None:
            return self._predictor
        if not self.is_available:
            return None
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        try:
            from sam2.build_sam import build_sam2  # type: ignore
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
        except Exception as exc:
            self.last_error = f"导入 sam2 失败: {exc}"
            return None

        cfg_candidates = [
            self.model_cfg,
            "configs/sam2.1_hiera_t512.yaml",
            "configs/sam2.1/sam2.1_hiera_t512.yaml",
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            "sam2.1_hiera_t.yaml",
        ]
        seen = set()
        errors: List[str] = []
        for cfg in cfg_candidates:
            if not cfg or cfg in seen:
                continue
            seen.add(cfg)
            try:
                # 兼容官方 PyPI SAM-2 (默认 1024) 与 MedSAM2_latest.pt (512 分辨率)
                if "512" not in cfg:
                    try:
                        model = build_sam2(cfg, str(self.checkpoint_path), device=self._device, hydra_overrides_extra=["++model.image_size=512"])
                    except TypeError:
                        model = build_sam2(cfg, str(self.checkpoint_path), device=self._device)
                else:
                    model = build_sam2(cfg, str(self.checkpoint_path), device=self._device)
                self._predictor = SAM2ImagePredictor(model)
                self.model_cfg = cfg
                self.last_error = None
                return self._predictor
            except Exception as exc:
                errors.append(f"{cfg}: {exc}")
        self.last_error = "MedSAM2 模型初始化失败 -> " + " | ".join(errors[:2])
        return None

    def segment_2d_with_box(
        self,
        image_2d: np.ndarray,
        bbox_px: List[int],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """基于大致位置框 bbox_px=[x1,y1,x2,y2] 对单张 2D 医学影像执行精确病灶分割。"""
        t0 = time.perf_counter()
        if image_2d.ndim == 2:
            rgb = np.stack([image_2d, image_2d, image_2d], axis=-1)
        else:
            rgb = image_2d[:, :, :3]
        if rgb.dtype != np.uint8:
            rmin, rmax = float(rgb.min()), float(rgb.max())
            rgb = np.clip((rgb.astype(np.float32) - rmin) / max(rmax - rmin, 1e-5) * 255.0, 0, 255).astype(np.uint8)

        h, w = rgb.shape[:2]
        x1 = max(0, min(w - 1, int(bbox_px[0])))
        y1 = max(0, min(h - 1, int(bbox_px[1])))
        x2 = max(x1 + 1, min(w, int(bbox_px[2])))
        y2 = max(y1 + 1, min(h, int(bbox_px[3])))

        predictor = self._ensure_image_predictor()
        if predictor is not None:
            try:
                if self._has_torch:
                    import torch  # type: ignore

                    with torch.inference_mode():
                        predictor.set_image(rgb)
                        masks, scores, _ = predictor.predict(
                            box=np.array([x1, y1, x2, y2], dtype=np.float32),
                            multimask_output=False,
                        )
                else:
                    predictor.set_image(rgb)
                    masks, scores, _ = predictor.predict(
                        box=np.array([x1, y1, x2, y2], dtype=np.float32),
                        multimask_output=False,
                    )
            except Exception as exc:
                self.last_error = f"MedSAM2 推理异常，已自动回退形态学兜底: {exc}"
                predictor = None
        if predictor is not None:
            mask = np.asarray(masks[0]).astype(bool)
            score = float(scores[0]) if len(scores) > 0 else 0.9
            return mask, {
                "backend": "medsam2_2d",
                "model_id": "MedSAM2",
                "is_ai_model": True,
                "mask_score": round(score, 4),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 无权重时：局部 ROI 精分兜底（Otsu + 最大中心连通域）
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        roi = gray[y1:y2, x1:x2]
        mask = np.zeros((h, w), dtype=bool)
        if roi.size > 0 and int(roi.max()) > int(roi.min()):
            _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg = roi[bw > 0]
            bg = roi[bw == 0]
            if fg.size > 0 and bg.size > 0 and float(fg.mean()) < float(bg.mean()):
                # 如果前景更亮则取 bw>0，否则按对比度保留偏离背景的一侧
                pass
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            mask[y1:y2, x1:x2] = bw > 0
        return mask, {
            "backend": "morphology_2d_fallback",
            "model_id": "morphology_box_fallback",
            "is_ai_model": False,
            "mask_score": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def segment_3d_volume_with_box(
        self,
        volume_zyx: np.ndarray,
        spacing_zyx_mm: Tuple[float, float, float],
        bbox_px: List[int],
        anchor_slice_z: int,
        *,
        window_preset: str = "lung",
        origin_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        direction: Tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        coordinate_system: str = "LPS",
        source_volume_id: str = "VOL-01",
        is_hu: bool = True,
    ) -> Tuple[np.ndarray, SegmentationResult, Dict[str, Any]]:
        """
        基于锚点切片的大致位置框执行 3D 病灶分割与精细临床测量：
        - 有 MedSAM2 时，在锚点切片上下邻层执行双向框传播分割，输出真实 AI 3D 掩码
        - 无 MedSAM2 时，自动使用 3D 26-邻域种子连通域精准测量兜底
        """
        t0 = time.perf_counter()
        vol = volume_zyx.astype(np.float32)
        nz, ny, nx = vol.shape
        sz, sy, sx = [max(0.05, float(v)) for v in spacing_zyx_mm]
        zc = max(0, min(nz - 1, int(anchor_slice_z)))

        x1 = max(0, min(nx - 1, int(bbox_px[0])))
        y1 = max(0, min(ny - 1, int(bbox_px[1])))
        x2 = max(x1 + 1, min(nx, int(bbox_px[2])))
        y2 = max(y1 + 1, min(ny, int(bbox_px[3])))

        max_span = max(2, int(round(max(x2 - x1, y2 - y1) * max(sx, sy) / sz)))
        if self._device == 'cpu' and self.is_available:
            max_span = min(max_span, 8)
        z1 = max(0, zc - max_span)
        z2 = min(nz, zc + max_span + 1)

        full_mask = np.zeros((nz, ny, nx), dtype=bool)
        is_ai = False
        backend = "morphology_3d_fallback"
        model_id = "morphology_3d_fallback"
        model_ver = "1.0-fallback"
        flags: List[str] = []

        predictor = self._ensure_image_predictor()
        if predictor is not None:
            # 真实 MedSAM2 双向逐层传播分割（以锚点层大致框为起点，向上/向下自动收紧传播框）
            is_ai = True
            backend = f"medsam2_3d_{self._device}"
            model_id = "MedSAM2"
            model_ver = self.checkpoint_path.name if self.checkpoint_path else "2.1-hiera"

            def _run_slice(z_idx: int, cur_box: List[int]) -> Optional[List[int]]:
                sl_u8 = apply_window(vol[z_idx], preset=window_preset) if is_hu else np.clip(
                    (vol[z_idx] - float(vol[z_idx].min())) / max(float(vol[z_idx].max() - vol[z_idx].min()), 1e-5) * 255.0,
                    0,
                    255,
                ).astype(np.uint8)
                m2d, _ = self.segment_2d_with_box(sl_u8, cur_box)
                if int(m2d.sum()) < 6:
                    return None
                full_mask[z_idx] = m2d
                ys_m, xs_m = np.where(m2d)
                pad = 4
                return [
                    max(0, int(xs_m.min()) - pad),
                    max(0, int(ys_m.min()) - pad),
                    min(nx, int(xs_m.max()) + pad + 1),
                    min(ny, int(ys_m.max()) + pad + 1),
                ]

            seed_box = _run_slice(zc, [x1, y1, x2, y2])
            if seed_box is not None:
                # 向上传播
                cur_b = list(seed_box)
                for zi in range(zc + 1, z2):
                    nxt = _run_slice(zi, cur_b)
                    if nxt is None:
                        break
                    cur_b = nxt
                # 向下传播
                cur_b = list(seed_box)
                for zi in range(zc - 1, z1 - 1, -1):
                    nxt = _run_slice(zi, cur_b)
                    if nxt is None:
                        break
                    cur_b = nxt
        else:
            flags.append("morphology_fallback_not_ai_model")
            sub = vol[z1:z2, y1:y2, x1:x2]
            rel_zc = zc - z1
            cur_roi = sub[rel_zc]
            rmin, rmax = float(cur_roi.min()), float(cur_roi.max())
            if rmax - rmin > 1e-4:
                u8 = np.clip((cur_roi - rmin) / (rmax - rmin) * 255.0, 0, 255).astype(np.uint8)
                _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                fg = cur_roi[bw > 0]
                bg = cur_roi[bw == 0]
                cutoff = (float(fg.mean()) + float(bg.mean())) / 2.0 if (fg.size > 0 and bg.size > 0) else float(np.percentile(cur_roi, 55))
                fg_higher = (float(fg.mean()) >= float(bg.mean())) if (fg.size > 0 and bg.size > 0) else True
                raw_3d = (sub >= cutoff) if fg_higher else (sub <= cutoff)
                labeled_3d, num_cc = _label_3d_26(raw_3d)
                if num_cc > 0:
                    cy_l, cx_l = cur_roi.shape[0] // 2, cur_roi.shape[1] // 2
                    seed_lbl = int(labeled_3d[rel_zc, cy_l, cx_l])
                    if seed_lbl == 0:
                        ys_nz, xs_nz = np.where(labeled_3d[rel_zc] > 0)
                        if xs_nz.size > 0:
                            nearest = int(np.argmin((ys_nz - cy_l) ** 2 + (xs_nz - cx_l) ** 2))
                            seed_lbl = int(labeled_3d[rel_zc, ys_nz[nearest], xs_nz[nearest]])
                    target_sub = (labeled_3d == seed_lbl) if seed_lbl > 0 else raw_3d
                else:
                    target_sub = raw_3d
                full_mask[z1:z2, y1:y2, x1:x2] = target_sub
            else:
                flags.append("flat_intensity_empty_mask")

        zs, ys, xs = np.where(full_mask)
        vox_cnt = int(xs.size)
        vol_mm3 = round(vox_cnt * sz * sy * sx, 2)
        vol_cm3 = round(vol_mm3 / 1000.0, 3)

        geom = VolumeGeometry(
            shape=(nz, ny, nx),
            spacing=(sz, sy, sx),
            origin=origin_xyz,
            direction=direction,
            coordinate_system=coordinate_system,
        )
        tf = CoordinateTransformer()

        extra_metrics: Dict[str, Any] = {
            "volume_mm3": vol_mm3,
            "volume_cm3": vol_cm3,
            "max_diameter_mm": 0.0,
            "circularity_2d": 1.0,
            "refined_bbox_norm": None,
            "density_stats": {},
            "segmentation_backend": backend,
            "is_ai_model": is_ai,
        }

        if vox_cnt > 0:
            bx1, by1, bz1 = int(xs.min()), int(ys.min()), int(zs.min())
            bx2, by2, bz2 = int(xs.max()), int(ys.max()), int(zs.max())
            p1 = tf.voxel_to_physical((float(bx1), float(by1), float(bz1)), geom, check_bounds=False)
            p2 = tf.voxel_to_physical((float(bx2), float(by2), float(bz2)), geom, check_bounds=False)
            max_diam = _compute_3d_feret_max_diameter(zs, ys, xs, sz, sy, sx)
            m = full_mask
            dz_f = int(np.sum(m[1:, :, :] != m[:-1, :, :]) + np.sum(m[0, :, :]) + np.sum(m[-1, :, :]))
            dy_f = int(np.sum(m[:, 1:, :] != m[:, :-1, :]) + np.sum(m[:, 0, :]) + np.sum(m[:, -1, :]))
            dx_f = int(np.sum(m[:, :, 1:] != m[:, :, :-1]) + np.sum(m[:, :, 0]) + np.sum(m[:, :, -1]))
            surf_mm2 = round(dz_f * (sx * sy) + dy_f * (sx * sz) + dx_f * (sy * sz), 2)
            bbox_vox = [bx1, by1, bz1, bx2 + 1, by2 + 1, bz2 + 1]
            bbox_world = [round(p1[0], 2), round(p1[1], 2), round(p1[2], 2), round(p2[0], 2), round(p2[1], 2), round(p2[2], 2)]

            eroded = _erode_3d(full_mask)
            core_vals = vol[eroded] if int(eroded.sum()) >= 8 else vol[full_mask]
            all_vals = vol[full_mask]
            c_mask_2d = full_mask[zc].astype(np.uint8) * 255
            contours, _ = cv2.findContours(c_mask_2d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            circ = 1.0
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                a2 = float(cv2.contourArea(cnt))
                p2d = float(cv2.arcLength(cnt, True))
                if p2d > 1e-4:
                    circ = round(min(1.0, float(4.0 * np.pi * a2 / (p2d * p2d))), 3)

            extra_metrics.update(
                {
                    "max_diameter_mm": max_diam,
                    "circularity_2d": circ,
                    "refined_bbox_norm": [
                        max(0, min(1000, int(round(bx1 / max(1, nx - 1) * 1000)))),
                        max(0, min(1000, int(round(by1 / max(1, ny - 1) * 1000)))),
                        max(0, min(1000, int(round(bx2 / max(1, nx - 1) * 1000)))),
                        max(0, min(1000, int(round(by2 / max(1, ny - 1) * 1000)))),
                    ],
                    "density_stats": {
                        "mean": round(float(core_vals.mean()), 2),
                        "std": round(float(core_vals.std()), 2),
                        "min": round(float(all_vals.min()), 2),
                        "max": round(float(all_vals.max()), 2),
                        "voxel_count": vox_cnt,
                        "slices_spanned": int(len(np.unique(zs))),
                    },
                }
            )
        else:
            max_diam, surf_mm2 = 0.0, 0.0
            bbox_vox = [x1, y1, z1, x2, y2, z2]
            bbox_world = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        seg_res = SegmentationResult(
            source_volume_id=source_volume_id,
            mask_uri=None,
            mask_space="voxel_zyx_same_as_source",
            mask_shape_zyx=[nz, ny, nx],
            model_id=model_id,
            model_version=model_ver,
            backend=backend,
            is_ai_model=is_ai,
            bbox_voxel_xyz=bbox_vox,
            bbox_world_mm=bbox_world,
            coordinate_system=coordinate_system,
            voxel_count=vox_cnt,
            volume_mm3=vol_mm3,
            max_diameter_mm=max_diam,
            surface_area_mm2=surf_mm2,
            inference_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            quality_flags=flags,
        )
        return full_mask, seg_res, extra_metrics


def render_mask_overlay_b64(
    slice_u8: np.ndarray,
    mask_2d: np.ndarray,
    bbox_px: Optional[List[int]] = None,
    out_size: int = 512,
) -> str:
    """将病灶精确掩码（半透明青蓝色）与大致提示框（琥珀黄）叠加到 CT/MRI 切面上返回 Base64 PNG。"""
    rgb = cv2.cvtColor(slice_u8, cv2.COLOR_GRAY2RGB) if slice_u8.ndim == 2 else slice_u8[:, :, :3].copy()
    overlay = rgb.copy()
    if mask_2d is not None and mask_2d.shape[:2] == rgb.shape[:2]:
        overlay[mask_2d] = (56, 189, 248)
        rgb = cv2.addWeighted(rgb, 0.65, overlay, 0.35, 0)
        contours, _ = cv2.findContours(mask_2d.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (0, 230, 255), 1)
    if bbox_px and len(bbox_px) == 4:
        cv2.rectangle(rgb, (int(bbox_px[0]), int(bbox_px[1])), (int(bbox_px[2]), int(bbox_px[3])), (255, 196, 0), 2)
    pil = Image.fromarray(rgb).resize((out_size, out_size), Image.Resampling.BILINEAR)
    return encode_pil_base64(pil)
