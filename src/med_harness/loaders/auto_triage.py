from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:  # pragma: no cover
    _scipy_ndimage = None


def _label_2d(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    if _scipy_ndimage is not None:
        return _scipy_ndimage.label(mask)
    num_labels, labeled = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    return labeled, max(0, int(num_labels) - 1)


from med_harness.loaders.volume_loader import VolumeCase


def infer_ct_body_part(
    volume_zyx: np.ndarray,
    dicom_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, str, Dict[str, Any]]:
    """
    基于 DICOM 元数据与真实三维 HU 解剖分布自动判定 CT 检查部位（不依赖文件名）：
    返回 (body_part_code, body_part_label, suggested_profile, metrics)
    - ct_chest   -> 胸部 CT（肺部/纵隔）      -> ct_lung_nodule
    - ct_brain   -> 颅脑 CT（脑实质/颅骨）    -> ct_brain_hemorrhage
    - ct_abdomen -> 腹部 CT（肝/脾/肾实质）   -> ct_abdomen_lesion
    """
    meta = dicom_metadata or {}
    tag_text = f"{meta.get('BodyPartExamined', '')} {meta.get('SeriesDescription', '')} {meta.get('StudyDescription', '')}".lower()
    if any(k in tag_text for k in ("head", "brain", "skull", "cranial", "颅", "脑")):
        return "ct_brain", "颅脑 CT（脑实质/颅骨）", "ct_brain_hemorrhage", {"source": "dicom_tag", "tag": tag_text.strip()}
    if any(k in tag_text for k in ("chest", "lung", "thorax", "pulmonary", "胸", "肺")):
        return "ct_chest", "胸部 CT（肺部/纵隔）", "ct_lung_nodule", {"source": "dicom_tag", "tag": tag_text.strip()}
    if any(k in tag_text for k in ("abdomen", "liver", "kidney", "pelvis", "腹", "肝", "盆")):
        return "ct_abdomen", "腹部/盆腔 CT（肝/实质脏器）", "ct_abdomen_lesion", {"source": "dicom_tag", "tag": tag_text.strip()}

    # 无 DICOM 部位标签时，采样代表性切片分析真实 HU 组织构成
    vol = volume_zyx.astype(np.float32)
    nz = vol.shape[0]
    sample_indices = np.linspace(max(0, nz // 5), max(0, nz - 1 - nz // 5), num=min(9, max(1, nz)), dtype=int).tolist()

    lung_ratios = []
    bone_ratios = []
    brain_ratios = []
    soft_ratios = []

    for zi in sample_indices:
        sl = vol[int(zi)]
        # 区分体外空气与人体躯干/头颅内部
        air = sl < -300.0
        labeled, num = _label_2d(air)
        outside = np.zeros_like(air, dtype=bool)
        if num > 0:
            b_lbls = set(np.unique(labeled[0, :]).tolist())
            b_lbls.update(np.unique(labeled[-1, :]).tolist())
            b_lbls.update(np.unique(labeled[:, 0]).tolist())
            b_lbls.update(np.unique(labeled[:, -1]).tolist())
            b_lbls.discard(0)
            for bl in b_lbls:
                outside |= (labeled == bl)
        inside = ~outside
        inside_cnt = max(1, int(inside.sum()))
        vals = sl[inside]

        lung_ratios.append(float(np.mean((vals >= -950.0) & (vals <= -400.0))))
        bone_ratios.append(float(np.mean(vals >= 300.0)))
        brain_ratios.append(float(np.mean((vals >= 15.0) & (vals <= 65.0))))
        soft_ratios.append(float(np.mean((vals >= -150.0) & (vals <= 150.0))))

    lung_r = round(float(np.mean(lung_ratios)), 4)
    bone_r = round(float(np.mean(bone_ratios)), 4)
    brain_r = round(float(np.mean(brain_ratios)), 4)
    soft_r = round(float(np.mean(soft_ratios)), 4)
    metrics = {
        "source": "hu_anatomy_distribution",
        "lung_air_ratio": lung_r,
        "bone_ratio": bone_r,
        "brain_parenchyma_ratio": brain_r,
        "soft_tissue_ratio": soft_r,
    }

    # 1. 体内存在大片双肺含气实质 -> 胸部 CT
    if lung_r >= 0.08:
        return "ct_chest", "胸部 CT（肺部/纵隔）", "ct_lung_nodule", metrics
    # 2. 高密度厚颅骨环 + 大面积均匀脑实质且无肺气 -> 颅脑 CT
    if bone_r >= 0.06 and brain_r >= 0.35 and lung_r < 0.03:
        return "ct_brain", "颅脑 CT（脑实质/颅骨）", "ct_brain_hemorrhage", metrics
    # 3. 其余大面积实体脏器/脂肪为主 -> 腹部/盆腔 CT
    return "ct_abdomen", "腹部/盆腔 CT（肝/实质脏器）", "ct_abdomen_lesion", metrics


def auto_triage_file(path: Path) -> Tuple[str, str, Dict[str, Any]]:
    """
    基于真实像素/体素数值分布与元数据自动判定「模态 + 检查部位 + 推荐专病」（不依赖文件名猜测）：
    返回 (modality, disease_category, evidence_dict)
    """
    # 1. DICOM 序列文件夹或单张 .dcm
    if path.is_dir() or path.suffix.lower() == ".dcm":
        try:
            import pydicom  # type: ignore

            dcm_file = sorted(path.glob("*.dcm"))[0] if path.is_dir() else path
            ds = pydicom.dcmread(str(dcm_file), stop_before_pixels=True)
            mod_tag = str(getattr(ds, "Modality", "")).upper()
            meta_tags = {
                "BodyPartExamined": str(getattr(ds, "BodyPartExamined", "")),
                "SeriesDescription": str(getattr(ds, "SeriesDescription", "")),
                "StudyDescription": str(getattr(ds, "StudyDescription", "")),
            }
            if mod_tag == "MR":
                return (
                    "mri_3d",
                    "颅脑/软组织 MRI 占位性病变",
                    {
                        "signal": f"DICOM Modality={mod_tag}",
                        "body_part": "mri_brain",
                        "body_part_label": "颅脑/软组织 MRI",
                        "suggested_profile": "mri_brain_lesion",
                        **meta_tags,
                    },
                )
            if mod_tag == "US":
                n_frames = int(getattr(ds, "NumberOfFrames", 1))
                if n_frames > 15:
                    return (
                        "dynamic_video",
                        "动态超声/造影时相病变",
                        {
                            "signal": f"DICOM US frames={n_frames}",
                            "body_part": "dynamic_contrast",
                            "body_part_label": "动态超声/造影影像",
                            "suggested_profile": "us_dynamic_lesion",
                        },
                    )
                return (
                    "ultrasound",
                    "超声占位切面病变",
                    {
                        "signal": "DICOM Modality=US",
                        "body_part": "ultrasound_lesion",
                        "body_part_label": "静态超声切面图",
                        "suggested_profile": "ultrasound_mass",
                    },
                )
            if mod_tag == "SM":
                return (
                    "wsi_pathology",
                    "全视野病理切片（WSI）细胞核异型",
                    {
                        "signal": "DICOM Modality=SM",
                        "body_part": "wsi_histopathology",
                        "body_part_label": "H&E 全视野病理切片",
                        "suggested_profile": "wsi_nuclear_atypia",
                    },
                )
            vc = VolumeCase(path)
            bp_code, bp_label, prof_key, bp_metrics = infer_ct_body_part(vc.volume, meta_tags)
            return (
                "ct_3d",
                f"{bp_label} 精细化诊断",
                {
                    "signal": f"DICOM Modality={mod_tag or 'CT'}",
                    "body_part": bp_code,
                    "body_part_label": bp_label,
                    "suggested_profile": prof_key,
                    **bp_metrics,
                },
            )
        except Exception:
            return (
                "ct_3d",
                "胸部 CT（肺部/纵隔）精细化诊断",
                {
                    "signal": "DICOM fallback -> ct_3d",
                    "body_part": "ct_chest",
                    "body_part_label": "胸部 CT（肺部/纵隔）",
                    "suggested_profile": "ct_lung_nodule",
                },
            )

    low = path.name.lower()

    # 2. NIfTI (.nii / .nii.gz) 或 .npz 三维体数据：先区分 CT vs MRI，再自动识别 CT 检查部位
    if low.endswith((".nii", ".nii.gz", ".npz")):
        vc = VolumeCase(path)
        vol = vc.volume.astype(np.float32)
        vmin, vmax = float(vol.min()), float(vol.max())
        neg_ratio = float(np.mean(vol < -200.0))
        if vmin < -200.0 and neg_ratio > 0.05:
            bp_code, bp_label, prof_key, bp_metrics = infer_ct_body_part(vol, vc.dicom_metadata)
            return (
                "ct_3d",
                f"{bp_label} 精细化诊断",
                {
                    "signal": f"检测到标准负值 HU 分布，自动识别部位：{bp_label}",
                    "hu_min": round(vmin, 1),
                    "hu_max": round(vmax, 1),
                    "body_part": bp_code,
                    "body_part_label": bp_label,
                    "suggested_profile": prof_key,
                    **bp_metrics,
                },
            )
        return (
            "mri_3d",
            "颅脑/软组织 MRI 占位性病变",
            {
                "signal": "体素为非负磁共振信号强度分布（无负 HU 空气背景）",
                "sig_min": round(vmin, 1),
                "sig_max": round(vmax, 1),
                "body_part": "mri_brain",
                "body_part_label": "颅脑/软组织 MRI",
                "suggested_profile": "mri_brain_lesion",
            },
        )

    # 3. 视频文件 (.mp4 / .avi / .mov)
    if low.endswith((".mp4", ".avi", ".mov")):
        cap = cv2.VideoCapture(str(path))
        frames = []
        while len(frames) < 60:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
        cap.release()
        n = len(frames)
        if n >= 2:
            luma_curve = np.array([f.mean() for f in frames])
            luma_span = float(luma_curve.max() - luma_curve.min())
            if n >= 20 or luma_span >= 4.0:
                return (
                    "dynamic_video",
                    "动态影像/造影峰值强化占位病变",
                    {
                        "signal": "检测到显著跨帧强化/时相动态变化",
                        "frames": n,
                        "luma_span": round(luma_span, 2),
                        "body_part": "dynamic_contrast",
                        "body_part_label": "动态超声/造影视频",
                        "suggested_profile": "us_dynamic_lesion",
                    },
                )
        return (
            "ultrasound",
            "超声低回声结节/占位切面病变",
            {
                "signal": "短序列稳定超声切面（无显著造影峰值波动）",
                "frames": n,
                "body_part": "ultrasound_lesion",
                "body_part_label": "静态超声切面图",
                "suggested_profile": "ultrasound_mass",
            },
        )

    # 4. 病理切片或高分辨率图像
    if low.endswith((".svs", ".ndpi", ".tif", ".tiff")):
        return (
            "wsi_pathology",
            "全视野病理切片（WSI）细胞核异型增生",
            {
                "signal": "多尺度病理切片格式",
                "body_part": "wsi_histopathology",
                "body_part_label": "H&E 全视野病理切片",
                "suggested_profile": "wsi_nuclear_atypia",
            },
        )

    if low.endswith((".png", ".jpg", ".jpeg", ".bmp")):
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img).astype(np.float32)
        color_diff = float(np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 2] - arr[:, :, 1])))
        if color_diff > 18.0:
            return (
                "wsi_pathology",
                "全视野病理切片（WSI）细胞核异型增生",
                {
                    "signal": "检测到彩色病理染色通道特征",
                    "color_diff": round(color_diff, 1),
                    "body_part": "wsi_histopathology",
                    "body_part_label": "H&E 病理染色切片图",
                    "suggested_profile": "wsi_nuclear_atypia",
                },
            )
        return (
            "ct_3d",
            "灰度 CT/放射科断层影像",
            {
                "signal": "灰度医学影像截图",
                "size": list(img.size),
                "body_part": "ct_chest",
                "body_part_label": "灰度断层影像（CT）",
                "suggested_profile": "ct_lung_nodule",
            },
        )

    return (
        "ct_3d",
        "胸部 CT（肺部/纵隔）精细化诊断",
        {
            "signal": "default",
            "body_part": "ct_chest",
            "body_part_label": "胸部 CT（肺部/纵隔）",
            "suggested_profile": "ct_lung_nodule",
        },
    )
