from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from med_harness.loaders.volume_loader import VolumeCase


def infer_mri_sequence_name(name: str) -> str:
    low = name.lower()
    if "t1ce" in low or "t1c" in low or "t1+c" in low or "t1_ce" in low:
        return "T1CE"
    if "flair" in low:
        return "FLAIR"
    if "dwi" in low:
        return "DWI"
    if "adc" in low:
        return "ADC"
    if "t2" in low:
        return "T2"
    if "t1" in low:
        return "T1"
    return name.upper()[:12] or "SEQ"


class MultiSequenceMRICase:
    """
    MRI 多序列联合读取器：
    - 支持传入目录（自动扫描 .nii/.nii.gz/.npz 或多个 DICOM 序列子目录）或 {序列名: 路径} 字典
    - 自动识别 T1 / T1CE / T2 / FLAIR / DWI / ADC 序列
    - 支持按归一化层深对齐切片并渲染多序列对照视图，输出空间几何一致性检查结果
    """

    def __init__(self, source: Path | Dict[str, Path]):
        self.sequences: Dict[str, VolumeCase] = {}
        if isinstance(source, dict):
            for seq_key, p in source.items():
                self.sequences[infer_mri_sequence_name(seq_key)] = VolumeCase(Path(p))
        else:
            root = Path(source)
            if root.is_file():
                self.sequences[infer_mri_sequence_name(root.stem)] = VolumeCase(root)
            elif root.is_dir():
                candidates: List[Path] = []
                for p in sorted(root.iterdir()):
                    if p.is_dir() and list(p.glob("*.dcm")):
                        candidates.append(p)
                    elif p.is_file() and (
                        p.name.lower().endswith(".nii.gz")
                        or p.suffix.lower() in (".nii", ".npz")
                    ):
                        candidates.append(p)
                if not candidates and list(root.glob("*.dcm")):
                    candidates.append(root)
                for p in candidates:
                    vc = VolumeCase(p)
                    desc = str(vc.dicom_metadata.get("SeriesDescription", "")) or p.stem
                    key = infer_mri_sequence_name(desc)
                    if key in self.sequences:
                        key = f"{key}_{len(self.sequences) + 1}"
                    self.sequences[key] = vc

        if not self.sequences:
            raise ValueError(f"未在路径中发现有效 MRI 序列: {source}")

    @property
    def sequence_names(self) -> List[str]:
        return list(self.sequences.keys())

    def check_spatial_alignment(self) -> Dict[str, object]:
        shapes = {k: v.shape for k, v in self.sequences.items()}
        spacings = {k: tuple(round(float(x), 3) for x in v.spacing) for k, v in self.sequences.items()}
        unique_shapes = set(shapes.values())
        unique_spacings = set(spacings.values())
        return {
            "sequence_count": len(self.sequences),
            "sequences": self.sequence_names,
            "shapes": shapes,
            "spacings": spacings,
            "geometry_aligned": len(unique_shapes) == 1 and len(unique_spacings) == 1,
            "note": (
                "所有 MRI 序列体素维度与间距完全一致"
                if (len(unique_shapes) == 1 and len(unique_spacings) == 1)
                else "不同序列存在维度或层厚差异，联查时自动按归一化物理比例对齐切片"
            ),
        }

    def get_aligned_slices(
        self,
        slice_ratio: float = 0.5,
        axis: str = "axial",
        window_preset: str = "brain",
    ) -> Dict[str, Tuple[int, np.ndarray]]:
        ratio = max(0.0, min(1.0, float(slice_ratio)))
        out: Dict[str, Tuple[int, np.ndarray]] = {}
        axis_idx = {"axial": 0, "coronal": 1, "sagittal": 2}.get(axis, 0)
        for seq_name, vc in self.sequences.items():
            dim_len = vc.shape[axis_idx]
            idx = int(round(ratio * max(0, dim_len - 1)))
            out[seq_name] = (idx, vc.get_slice_2d(axis, idx, window_preset))
        return out

    def render_multi_sequence_panel(
        self,
        slice_ratio: float = 0.5,
        axis: str = "axial",
        window_preset: str = "brain",
        cell_size: int = 384,
    ) -> Tuple[Image.Image, Dict[str, int]]:
        aligned = self.get_aligned_slices(slice_ratio=slice_ratio, axis=axis, window_preset=window_preset)
        n = len(aligned)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cell_size, rows * cell_size), (11, 15, 20))
        draw = ImageDraw.Draw(canvas)
        slice_map: Dict[str, int] = {}

        for i, (seq_name, (idx, arr)) in enumerate(aligned.items()):
            r, c = divmod(i, cols)
            x0, y0 = c * cell_size, r * cell_size
            pil_sl = Image.fromarray(arr).convert("RGB").resize((cell_size, cell_size), Image.Resampling.BILINEAR)
            canvas.paste(pil_sl, (x0, y0))
            draw.rectangle([x0 + 6, y0 + 6, x0 + 138, y0 + 28], fill=(11, 15, 20))
            draw.text((x0 + 10, y0 + 10), f"{seq_name} #{idx}", fill=(45, 212, 191))
            slice_map[seq_name] = idx

        return canvas, slice_map
