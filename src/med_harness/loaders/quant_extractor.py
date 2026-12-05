from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np

from med_harness.loaders.video_loader import VideoCase
from med_harness.loaders.volume_loader import VolumeCase
from med_harness.loaders.wsi_loader import WSICase


def _px_box_to_norm(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> list[int]:
    return [
        max(0, min(1000, int(round(x1 / max(w, 1) * 1000)))),
        max(0, min(1000, int(round(y1 / max(h, 1) * 1000)))),
        max(0, min(1000, int(round(x2 / max(w, 1) * 1000)))),
        max(0, min(1000, int(round(y2 / max(h, 1) * 1000)))),
    ]


def analyze_ct_3d(case: VolumeCase) -> Dict[str, Any]:
    from med_harness.spatial.anatomy_locator import extract_lung_parenchyma_mask_2d

    vol = case.volume.astype(np.float32)
    z_dim, h, w = vol.shape
    is_hu = float(vol.min()) < -200.0
    yy, xx = np.ogrid[:h, :w]
    med_mask = ((xx - w // 2) ** 2) / ((w * 0.14) ** 2) + ((yy - h // 2) ** 2) / ((h * 0.18) ** 2) <= 1.0
    body_mask = ((xx - w // 2) ** 2 + (yy - h // 2) ** 2) <= (min(w, h) * 0.44) ** 2

    best_score = -1.0
    best_z = z_dim // 2
    best_box = None
    best_stats: Dict[str, Any] = {}

    for z in range(z_dim):
        sl = vol[z]
        if is_hu:
            lung_mask = extract_lung_parenchyma_mask_2d(sl)
            # 若真实肺实质掩码有效，直接在其内部找孤立实性/磨玻璃结节（自动避开胸壁与纵隔）
            use_lung = 0.03 <= float(lung_mask.mean()) <= 0.70
            search_mask = lung_mask & (~med_mask) if use_lung else (body_mask & (~med_mask))
            # 同时覆盖实性 (> -200 HU) 与磨玻璃 (> -620 HU 且显著高于局部肺气背景)
            cand = ((sl > -200.0) | ((sl > -620.0) & (sl < -200.0) & use_lung)) & search_mask
            # 去除与 search_mask 外部紧贴的极细噪点
            if use_lung:
                eroded_search = cv2.erode(search_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
                cand_solid = (sl > -200.0) & search_mask
                cand_ggo = (sl > -620.0) & (sl <= -200.0) & eroded_search
                cand = cand_solid | cand_ggo
        else:
            # 非 HU 灰度图（如直接上传的 PNG/JPG 影像截图）：基于局部高斯背景差分定位孤立异常高/低密度灶
            blur_bg = cv2.GaussianBlur(sl, (0, 0), sigmaX=max(5.0, min(h, w) * 0.06))
            diff = np.abs(sl - blur_bg)
            border_margin = max(8, int(min(h, w) * 0.08))
            inner = np.zeros((h, w), dtype=bool)
            inner[border_margin : h - border_margin, border_margin : w - border_margin] = True
            thr = float(np.percentile(diff[inner], 97.5)) if np.any(inner) else 30.0
            cand = (diff >= max(thr, 18.0)) & inner

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
        min_area = max(20, int(h * w * 0.0004))
        max_area = int(h * w * 0.18)
        for i in range(1, n_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if min_area <= area <= max_area:
                x, y, bw, bh = (
                    int(stats[i, cv2.CC_STAT_LEFT]),
                    int(stats[i, cv2.CC_STAT_TOP]),
                    int(stats[i, cv2.CC_STAT_WIDTH]),
                    int(stats[i, cv2.CC_STAT_HEIGHT]),
                )
                aspect = max(bw / max(bh, 1), bh / max(bw, 1))
                if aspect > 4.0:
                    continue  # 排除细长血管/胸膜条索伪影
                region = sl[labels == i]
                compactness = float(area) / max(1.0, float(bw * bh))
                contrast = max(1.0, float(region.mean() + 700.0)) if is_hu else max(1.0, float(np.abs(region.mean() - sl.mean())))
                score = float(area) * contrast * (0.4 + compactness)
                if score > best_score:
                    best_score = score
                    best_z = z
                    best_box = _px_box_to_norm(x, y, x + bw, y + bh, w, h)
                    best_stats = {
                        "area_px": area,
                        "mean_hu": round(float(region.mean()), 1),
                        "max_hu": round(float(region.max()), 1),
                        "aspect_ratio": round(bh / max(bw, 1), 2),
                        "compactness": round(compactness, 2),
                    }

    return {
        "extractor": "ct_hu_connected_component",
        "peak_slice_z": best_z,
        "recommended_slice_range": [max(0, best_z - 4), min(z_dim - 1, best_z + 4)],
        "candidate_bbox_norm": best_box,
        "quantitative_metrics": best_stats,
        "detection_note": "已定位孤立候选病灶" if best_box else "自动扫描未发现明显高对比度孤立灶，请结合原始影像视觉判读并定位真实病灶坐标，切勿填写居中占位框",
    }


def analyze_mri_3d(case: VolumeCase) -> Dict[str, Any]:
    vol = case.volume.astype(np.float32)
    z_dim, h, w = vol.shape
    thresh = float(np.percentile(vol[vol > 0], 96)) if np.any(vol > 0) else 180.0

    best_area = -1
    best_z = z_dim // 2
    best_box = [400, 400, 600, 600]
    best_stats: Dict[str, Any] = {}

    for z in range(z_dim):
        sl = vol[z]
        mask = (sl >= max(140.0, thresh * 0.82)).astype(np.uint8)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area > best_area and area >= 60:
                x, y, bw, bh = (
                    int(stats[i, cv2.CC_STAT_LEFT]),
                    int(stats[i, cv2.CC_STAT_TOP]),
                    int(stats[i, cv2.CC_STAT_WIDTH]),
                    int(stats[i, cv2.CC_STAT_HEIGHT]),
                )
                region = sl[labels == i]
                best_area = area
                best_z = z
                best_box = _px_box_to_norm(x, y, x + bw, y + bh, w, h)
                best_stats = {
                    "area_px": area,
                    "mean_signal": round(float(region.mean()), 1),
                    "max_signal": round(float(region.max()), 1),
                    "aspect_ratio": round(bh / max(bw, 1), 2),
                }

    return {
        "extractor": "mri_hyperintense_lesion_scan",
        "peak_slice_z": best_z,
        "recommended_slice_range": [max(0, best_z - 3), min(z_dim - 1, best_z + 3)],
        "candidate_bbox_norm": best_box,
        "quantitative_metrics": best_stats,
    }


def analyze_ultrasound(case: VideoCase) -> Dict[str, Any]:
    mid = case.num_frames // 2
    gray = cv2.cvtColor(case.frames[mid], cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # 排除超声扇形视野外的纯黑背景边框
    valid_fan = blur > 8
    valid_vals = blur[valid_fan]
    dark_thr = max(25, int(np.percentile(valid_vals, 15))) if valid_vals.size > 100 else 45
    dark_mask = ((blur < dark_thr) & valid_fan).astype(np.uint8)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask)
    best_area = -1
    best_box = None
    best_stats: Dict[str, Any] = {}
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 80 <= area <= (h * w) // 2 and area > best_area:
            x, y, bw, bh = (
                int(stats[i, cv2.CC_STAT_LEFT]),
                int(stats[i, cv2.CC_STAT_TOP]),
                int(stats[i, cv2.CC_STAT_WIDTH]),
                int(stats[i, cv2.CC_STAT_HEIGHT]),
            )
            best_area = area
            best_box = _px_box_to_norm(x, y, x + bw, y + bh, w, h)
            best_stats = {
                "area_px": area,
                "mean_echo": round(float(gray[labels == i].mean()), 1),
                "height_width_ratio": round(bh / max(bw, 1), 2),
            }

    return {
        "extractor": "ultrasound_hypoechoic_mass_detector",
        "reference_frame": mid,
        "candidate_bbox_norm": best_box,
        "quantitative_metrics": best_stats,
    }


def analyze_dynamic_video(case: VideoCase) -> Dict[str, Any]:
    frames = case.frames.astype(np.float32)
    t_len, h, w, _ = frames.shape
    luma_curve = frames.mean(axis=(1, 2, 3))
    peak_t = int(np.argmax(luma_curve))

    peak_gray = cv2.cvtColor(case.frames[peak_t], cv2.COLOR_RGB2GRAY)
    base_gray = cv2.cvtColor(case.frames[0], cv2.COLOR_RGB2GRAY)
    diff = np.clip(peak_gray.astype(np.int16) - base_gray.astype(np.int16), 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(diff, max(30, int(np.percentile(diff, 95))), 255, cv2.THRESH_BINARY)
    ys, xs = np.where(mask > 0)
    if len(xs) > 20:
        bbox = _px_box_to_norm(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), w, h)
    else:
        bbox = [380, 380, 620, 620]

    return {
        "extractor": "dynamic_temporal_enhancement_tracker",
        "peak_frame": peak_t,
        "recommended_frame_range": [max(0, peak_t - 6), min(t_len - 1, peak_t + 6)],
        "candidate_bbox_norm": bbox,
        "quantitative_metrics": {
            "baseline_luma": round(float(luma_curve[0]), 2),
            "peak_luma": round(float(luma_curve[peak_t]), 2),
            "enhancement_delta": round(float(luma_curve[peak_t] - luma_curve[0]), 2),
        },
    }


def analyze_wsi(case: WSICase) -> Dict[str, Any]:
    ov = case.render_overview(out_size=448)
    arr = np.asarray(ov).astype(np.float32)
    h, w, _ = arr.shape
    # Deep hematoxylin nuclear staining => low G channel & non-blank background
    non_blank = np.any(arr < 235, axis=-1)
    darkness = (255.0 - arr[:, :, 1]) * non_blank
    # 32x32 sliding hotspot density via box filter
    density = cv2.boxFilter(darkness, ddepth=-1, ksize=(45, 45))
    cy, cx = np.unravel_index(int(np.argmax(density)), density.shape)
    half = 40
    bbox = _px_box_to_norm(max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half), w, h)

    return {
        "extractor": "wsi_hematoxylin_nuclear_hotspot",
        "hotspot_center_norm": [int(round(cx / w * 1000)), int(round(cy / h * 1000))],
        "candidate_bbox_norm": bbox,
        "quantitative_metrics": {
            "peak_nuclear_stain_score": round(float(density[cy, cx]), 1),
            "mean_tissue_stain_score": round(float(darkness[non_blank].mean()) if np.any(non_blank) else 0.0, 1),
            "tissue_coverage_pct": round(float(non_blank.mean() * 100.0), 1),
        },
    }


def extract_quantitative_summary(case_obj: Any, modality: str) -> Dict[str, Any]:
    if modality == "ct_3d" and isinstance(case_obj, VolumeCase):
        return analyze_ct_3d(case_obj)
    if modality == "mri_3d" and isinstance(case_obj, VolumeCase):
        return analyze_mri_3d(case_obj)
    if modality == "ultrasound" and isinstance(case_obj, VideoCase):
        return analyze_ultrasound(case_obj)
    if modality == "dynamic_video" and isinstance(case_obj, VideoCase):
        return analyze_dynamic_video(case_obj)
    if modality == "wsi_pathology" and isinstance(case_obj, WSICase):
        return analyze_wsi(case_obj)
    return {"extractor": "generic", "note": "No specialized extractor matched"}


def extract_top_k_candidates(image_2d: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    精准校准版多候选区域提取器（Top-K 候选病灶列表）：
    - 对真实 HU CT 切片自动提取肺实质掩码，排除胸壁、脊柱与肋骨高密度伪影；
    - 兼顾实性结节与磨玻璃结节（GGO，-750~-250 HU）；
    - 自动过滤细长管状血管结构（aspect_ratio > 3.2 且 circularity < 0.25）；
    - 严禁绕过工具核验直接标记为 verified=True。
    """
    from med_harness.spatial.anatomy_locator import extract_lung_parenchyma_mask_2d

    arr = image_2d.astype(np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    h, w = arr.shape[:2]
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax - vmin < 1e-5:
        return []

    is_hu = vmin < -200.0
    if is_hu:
        lung_mask = extract_lung_parenchyma_mask_2d(arr)
        # 在肺实质内部，高于正常肺实质 (-750 HU) 且低于极端骨骼钙化 (+350 HU) 的结节/GGO区域
        bw = (lung_mask & (arr >= -680.0) & (arr <= 350.0)).astype(np.uint8) * 255
        bg_vals = arr[lung_mask & (arr < -680.0)]
        bg_mean = float(bg_vals.mean()) if bg_vals.size else float(arr.mean())
        bg_std = max(float(bg_vals.std()) if bg_vals.size else float(arr.std()), 1e-4)
    else:
        u8 = np.clip((arr - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
        thresh_val = int(np.percentile(u8, 88))
        bw = (u8 >= max(thresh_val, 30)).astype(np.uint8) * 255
        bg_mean = float(arr.mean())
        bg_std = max(float(arr.std()), 1e-4)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    cands: List[Dict[str, Any]] = []
    for lbl in range(1, num_labels):
        x, y, cw, ch, area = [int(v) for v in stats[lbl]]
        if area < 9 or area > int(h * w * 0.45):
            continue
        aspect = max(cw / max(1, ch), ch / max(1, cw))
        comp_mask = (labels[y : y + ch, x : x + cw] == lbl).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        peri = float(cv2.arcLength(cnts[0], True)) if cnts else 0.0
        circ = min(1.0, float(4.0 * np.pi * area / (peri * peri))) if peri > 1e-4 else 0.5
        # 过滤细长管状肺血管结构
        if aspect > 3.2 and circ < 0.25:
            continue

        patch = arr[y : y + ch, x : x + cw][comp_mask > 0]
        score = float(patch.mean() - bg_mean) / bg_std
        cands.append({
            "rank": 0,
            "bbox_norm": [
                int(round(x / w * 1000)),
                int(round(y / h * 1000)),
                int(round((x + cw) / w * 1000)),
                int(round((y + ch) / h * 1000)),
            ],
            "bbox_px": [x, y, x + cw, y + ch],
            "area_px": area,
            "circularity": round(circ, 3),
            "contrast_zscore": round(score, 3),
            "source": "heuristic_candidate",
            "verified": False,
            "note": "肺实质校准候选线索（已排除胸壁/细长血管），须经工具核验",
        })

    cands.sort(key=lambda c: (c["contrast_zscore"] * (0.5 + 0.5 * c["circularity"]), c["area_px"]), reverse=True)
    top = cands[: max(1, int(top_k))]
    for i, c in enumerate(top, start=1):
        c["rank"] = i
    return top
