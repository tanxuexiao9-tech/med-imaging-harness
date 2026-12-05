from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:  # pragma: no cover - lightweight runtime fallback without scipy
    _scipy_ndimage = None


def _label_2d(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    if _scipy_ndimage is not None:
        return _scipy_ndimage.label(mask)
    num_labels, labeled = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    return labeled, max(0, int(num_labels) - 1)


def _fill_holes_2d(mask: np.ndarray) -> np.ndarray:
    if _scipy_ndimage is not None:
        return _scipy_ndimage.binary_fill_holes(mask)
    u8 = (mask.astype(np.uint8)) * 255
    h, w = u8.shape[:2]
    padded = cv2.copyMakeBorder(u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 255)
    inv = cv2.bitwise_not(padded[1:-1, 1:-1])
    return (u8 | inv) > 0


def _label_3d_26(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    if _scipy_ndimage is not None:
        return _scipy_ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=int))
    nz, ny, nx = mask.shape
    labeled = np.zeros((nz, ny, nx), dtype=np.int32)
    cur_label = 0
    coords = np.argwhere(mask)
    for cz, cy, cx in coords:
        z0, y0, x0 = int(cz), int(cy), int(cx)
        if labeled[z0, y0, x0] != 0:
            continue
        cur_label += 1
        stack = [(z0, y0, x0)]
        labeled[z0, y0, x0] = cur_label
        while stack:
            z, y, x = stack.pop()
            for dz in (-1, 0, 1):
                zz = z + dz
                if zz < 0 or zz >= nz:
                    continue
                for dy in (-1, 0, 1):
                    yy = y + dy
                    if yy < 0 or yy >= ny:
                        continue
                    for dx in (-1, 0, 1):
                        xx = x + dx
                        if xx < 0 or xx >= nx:
                            continue
                        if mask[zz, yy, xx] and labeled[zz, yy, xx] == 0:
                            labeled[zz, yy, xx] = cur_label
                            stack.append((zz, yy, xx))
    return labeled, cur_label


def _erode_3d(mask: np.ndarray) -> np.ndarray:
    if _scipy_ndimage is not None:
        return _scipy_ndimage.binary_erosion(mask, iterations=1)
    if mask.ndim != 3 or min(mask.shape) < 3:
        return np.zeros_like(mask, dtype=bool)
    out = np.zeros_like(mask, dtype=bool)
    out[1:-1, 1:-1, 1:-1] = (
        mask[1:-1, 1:-1, 1:-1]
        & mask[:-2, 1:-1, 1:-1]
        & mask[2:, 1:-1, 1:-1]
        & mask[1:-1, :-2, 1:-1]
        & mask[1:-1, 2:, 1:-1]
        & mask[1:-1, 1:-1, :-2]
        & mask[1:-1, 1:-1, 2:]
    )
    return out



def extract_lung_parenchyma_mask_2d(slice_hu: np.ndarray) -> np.ndarray:
    """
    从真实 HU CT 轴位切片提取双肺实质掩码：
    - 自动剔除体外空气（与图像边界连通的 <-300 HU 区域）
    - 自动剔除胸壁软组织、脊柱与肋骨（>-250 HU 外部结构）
    - 通过闭运算把肺内实性/贴胸膜结节重新包含进肺实质掩码中
    """
    arr = slice_hu.astype(np.float32)
    h, w = arr.shape[:2]
    # 判断是否处于真实 CT HU 量纲（存在明显负值如 <-300）
    if float(arr.min()) > -200.0:
        # 非 HU 合成/灰度图回退为中央有效区域掩码
        return np.ones((h, w), dtype=bool)

    air_and_lung = (arr >= -1050.0) & (arr <= -250.0)
    labeled, num = _label_2d(air_and_lung)
    if num == 0:
        return np.ones((h, w), dtype=bool)

    # 识别与四条图像边界接触的体外空气标签并清除
    border_labels = set(np.unique(labeled[0, :]).tolist())
    border_labels.update(np.unique(labeled[-1, :]).tolist())
    border_labels.update(np.unique(labeled[:, 0]).tolist())
    border_labels.update(np.unique(labeled[:, -1]).tolist())
    border_labels.discard(0)

    lung_mask = air_and_lung.copy()
    for bl in border_labels:
        lung_mask[labeled == bl] = False

    if int(lung_mask.sum()) < int(h * w * 0.02):
        return np.ones((h, w), dtype=bool)

    # 填补肺内实性结节/血管留下的空洞，并做适度闭运算平滑胸膜边缘
    lung_u8 = (lung_mask.astype(np.uint8)) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    lung_u8 = cv2.morphologyEx(lung_u8, cv2.MORPH_CLOSE, kernel)
    lung_filled = _fill_holes_2d(lung_u8 > 0)
    return lung_filled


def compute_lung_z_bounds(volume_zyx: np.ndarray) -> Tuple[int, int, float]:
    """
    扫描 3D CT 体数据定位真实肺野上下界 [z_min, z_max] 与胸腔中线 x_mid_norm，
    消除扫描包含多余颈部/腹部切片或患者偏移导致的肺叶误判。
    """
    nz, ny, nx = volume_zyx.shape
    if nz <= 2 or float(volume_zyx.min()) > -200.0:
        return 0, max(0, nz - 1), 0.5

    lung_slices: List[int] = []
    x_centers: List[float] = []
    step = max(1, nz // 24)
    for zi in range(0, nz, step):
        lm = extract_lung_parenchyma_mask_2d(volume_zyx[zi])
        area_ratio = float(lm.mean())
        if 0.03 <= area_ratio <= 0.65:
            lung_slices.append(zi)
            _, xs = np.where(lm)
            if xs.size > 0:
                x_centers.append(float(xs.mean()) / max(1.0, float(nx)))

    if not lung_slices:
        return 0, max(0, nz - 1), 0.5

    z_min = max(0, min(lung_slices) - step)
    z_max = min(nz - 1, max(lung_slices) + step)
    mid_x = float(np.median(x_centers)) if x_centers else 0.5
    return z_min, z_max, mid_x


def map_coordinate_to_anatomy(
    modality: str,
    bbox_norm: Optional[List[int]],
    slice_index: Optional[int],
    volume_shape_zyx: Optional[Tuple[int, int, int]] = None,
    physical_coordinate_mm: Optional[List[float]] = None,
    coordinate_system: Optional[str] = None,
    case_hint: str = "",
    volume_zyx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    精准校准版解剖部位映射：
    - 当传入 3D CT 体数据时，先提取真实肺野上下界 [z_lung_min, z_lung_max] 与胸腔中线，
      消除扫描范围多出腹部/颈部切片及患者左右偏移导致的肺叶定位误差；
    - 结合 RAS/LPS 物理坐标符号与相对肺野坐标给出精准解剖分区描述。
    """
    if not bbox_norm or len(bbox_norm) != 4:
        return {
            "anatomical_location": "位置未知（缺少有效病灶定位框）",
            "laterality": "unknown",
            "anatomy_source": "unknown",
        }

    cx_norm = (bbox_norm[0] + bbox_norm[2]) / 2.0 / 1000.0
    cy_norm = (bbox_norm[1] + bbox_norm[3]) / 2.0 / 1000.0
    nz = float(volume_shape_zyx[0]) if volume_shape_zyx and volume_shape_zyx[0] > 0 else 1.0

    anatomy_source = "geometric_atlas_estimate"
    mid_x = 0.5
    if volume_zyx is not None and modality == "ct_3d" and slice_index is not None:
        z_min, z_max, mid_x = compute_lung_z_bounds(volume_zyx)
        z_span = max(1.0, float(z_max - z_min))
        z_norm = max(0.0, min(1.0, (float(slice_index) - float(z_min)) / z_span))
        anatomy_source = "lung_parenchyma_calibrated"
    else:
        z_norm = (float(slice_index) / max(1.0, nz - 1.0)) if slice_index is not None else 0.5

    # 左右侧判定：优先结合 RAS/LPS 物理坐标，其次以校准后的胸腔中线 mid_x 判定
    if physical_coordinate_mm and len(physical_coordinate_mm) == 3 and coordinate_system:
        px = float(physical_coordinate_mm[0])
        if coordinate_system.upper() == "RAS" and abs(px) > 5.0:
            side = "右侧" if px > 0 else "左侧"
        elif coordinate_system.upper() == "LPS" and abs(px) > 5.0:
            side = "左侧" if px > 0 else "右侧"
        else:
            side = "右侧" if cx_norm < (mid_x - 0.04) else ("左侧" if cx_norm > (mid_x + 0.04) else "中线/纵隔区")
    else:
        side = "右侧" if cx_norm < (mid_x - 0.04) else ("左侧" if cx_norm > (mid_x + 0.04) else "中线/纵隔区")

    hint_low = f"{modality} {case_hint}".lower()
    if "abdomen" in hint_low or "liver" in hint_low or "腹" in hint_low or "肝" in hint_low:
        organ = "肝脏右叶/右上腹实质脏器" if side == "右侧" else ("脾脏/左上腹实质脏器" if side == "左侧" else "上腹中线/肝左叶区")
        level_desc = "上腹膈顶平面" if z_norm > 0.65 else ("下腹/盆腔平面" if z_norm < 0.30 else "肝门/中腹平面")
        loc = f"{organ}（{level_desc}）"
    elif modality == "mri_3d" or "brain" in hint_low or "颅" in hint_low or "脑" in hint_low:
        ap = "额叶" if cy_norm < 0.38 else ("枕叶" if cy_norm > 0.68 else "顶颞叶")
        level_desc = "颅顶/半卵圆中心平面" if z_norm > 0.68 else ("颅底平面" if z_norm < 0.30 else "侧脑室/基底节平面")
        loc = f"{side}大脑{ap}（{level_desc}）" if "中线" not in side else f"中线/脑室旁区（{level_desc}）"
    elif modality == "ct_3d" or "lung" in hint_low or "肺" in hint_low or "chest" in hint_low:
        if "中线" in side:
            loc = "纵隔/肺门旁区域"
        else:
            lat_en = "右肺" if side == "右侧" else "左肺"
            if z_norm < 0.38:
                lobe = "下叶"
            elif z_norm > 0.65:
                lobe = "上叶"
            else:
                lobe = "中叶/下叶背段" if side == "右侧" else "上叶舌段/下叶"
            ap_pos = "前部" if cy_norm < 0.38 else ("后部" if cy_norm > 0.62 else "外周/中部")
            loc = f"{lat_en}{lobe}（{ap_pos}）"
    else:
        ap = "前部" if cy_norm < 0.4 else ("后部" if cy_norm > 0.6 else "中央区")
        loc = f"{side}{ap}区域"

    return {
        "anatomical_location": loc,
        "laterality": side,
        "z_norm": round(z_norm, 3),
        "anatomy_source": anatomy_source,
    }


def _compute_3d_feret_max_diameter(zs: np.ndarray, ys: np.ndarray, xs: np.ndarray, sz: float, sy: float, sx: float) -> float:
    """计算三维病灶表面点云的真实物理最大径（3D Feret Max Diameter, mm），消除斜向病灶的轴对齐误差。"""
    if xs.size == 0:
        return 0.0
    if xs.size == 1:
        return round(float(max(sx, sy, sz)), 2)

    pts = np.stack([xs.astype(np.float64) * sx, ys.astype(np.float64) * sy, zs.astype(np.float64) * sz], axis=1)
    # 采样极值与代表点控制计算复杂度 O(N) -> 毫秒级
    if len(pts) > 400:
        # 保留 26 个方向极值点 + 均匀子采样
        dirs = np.array([
            [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
            [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1],
        ], dtype=np.float64)
        proj = pts @ dirs.T
        ext_idx = np.unique(np.concatenate([np.argmax(proj, axis=0), np.argmin(proj, axis=0)]))
        step = max(1, len(pts) // 200)
        sub_idx = np.unique(np.concatenate([ext_idx, np.arange(0, len(pts), step)]))
        pts = pts[sub_idx]

    diff = pts[:, None, :] - pts[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    # 加上单个体素等效直径修正（中心到边缘半体素×2）
    voxel_diag = float(np.mean([sx, sy, sz]))
    return round(float(np.sqrt(dist_sq.max())) + voxel_diag, 2)


def measure_lesion_3d(
    volume: np.ndarray,
    spacing_zyx_mm: Tuple[float, float, float],
    orig_pixel_bbox: List[int],
    slice_index: int,
    axis: str = "axial",
    is_hu: bool = True,
) -> Dict[str, Any]:
    """
    精准校准版三维病灶测量引擎：
    1. 3D 26-邻域种子连通域约束：自动剔除 ROI 边缘误切入的胸壁、肋骨或相邻无关血管；
    2. 支持实性结节、部分实性（混杂磨玻璃）、纯磨玻璃（Pure GGO，-750~-250 HU）与钙化识别；
    3. 计算真实 3D Feret 最大径（抗斜向旋转误差）与三维体素精确体积；
    4. 剔除 1 像素部分容积效应边缘后再评估内部密度均匀性，避免均匀病灶被边缘过渡带误判。
    """
    if volume.ndim != 3 or len(orig_pixel_bbox) != 4 or axis != "axial":
        return {}

    z_len, y_len, x_len = volume.shape
    sz, sy, sx = [max(0.05, float(v)) for v in spacing_zyx_mm]
    z_center = max(0, min(z_len - 1, int(slice_index)))

    x1 = max(0, min(x_len - 1, int(orig_pixel_bbox[0])))
    y1 = max(0, min(y_len - 1, int(orig_pixel_bbox[1])))
    x2 = max(x1 + 1, min(x_len, int(orig_pixel_bbox[2])))
    y2 = max(y1 + 1, min(y_len, int(orig_pixel_bbox[3])))

    max_span_slices = max(2, int(round(max(x2 - x1, y2 - y1) * max(sx, sy) / sz)))
    z1 = max(0, z_center - max_span_slices)
    z2 = min(z_len, z_center + max_span_slices + 1)

    sub_vol = volume[z1:z2, y1:y2, x1:x2].astype(np.float32)
    rel_zc = z_center - z1
    cur_roi = sub_vol[rel_zc]
    r_min, r_max = float(cur_roi.min()), float(cur_roi.max())
    if r_max - r_min < 1e-4:
        return {
            "volume_mm3": 0.0,
            "volume_cm3": 0.0,
            "max_diameter_mm": 0.0,
            "lesion_density_type": "不可评估",
            "density_uniformity": "不可评估（ROI 内灰度无变化）",
            "density_stats": {"mean": round(r_min, 2), "std": 0.0},
        }

    # 用中心切片 Otsu 得到局部前景/背景分界阈值（兼顾实性结节与低对比度纯 GGO）
    u8 = np.clip((cur_roi - r_min) / (r_max - r_min) * 255.0, 0, 255).astype(np.uint8)
    _, bw_c = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_c = cur_roi[bw_c > 0]
    bg_c = cur_roi[bw_c == 0]
    if fg_c.size > 0 and bg_c.size > 0:
        cutoff = (float(fg_c.mean()) + float(bg_c.mean())) / 2.0
        fg_higher = float(fg_c.mean()) >= float(bg_c.mean())
    else:
        cutoff = float(np.percentile(cur_roi, 55))
        fg_higher = True

    raw_3d = (sub_vol >= cutoff) if fg_higher else (sub_vol <= cutoff)

    # 3D 26-邻域连通域约束：仅保留包含 ROI 中心种子点（或距中心最近）的单一目标病灶，自动排除角落胸壁/血管！
    labeled_3d, num_cc = _label_3d_26(raw_3d)
    target_mask = np.zeros_like(raw_3d, dtype=bool)

    if num_cc > 0:
        rh, rw = cur_roi.shape
        cy_l, cx_l = rh // 2, rw // 2
        seed_lbl = int(labeled_3d[rel_zc, cy_l, cx_l])
        if seed_lbl == 0:
            # 中心点恰好落在前景边缘外时，选取中心切片内离中心最近的非零连通域
            c_slice_lbl = labeled_3d[rel_zc]
            ys_nz, xs_nz = np.where(c_slice_lbl > 0)
            if xs_nz.size > 0:
                d2 = (ys_nz - cy_l) ** 2 + (xs_nz - cx_l) ** 2
                nearest = int(np.argmin(d2))
                seed_lbl = int(c_slice_lbl[ys_nz[nearest], xs_nz[nearest]])
        if seed_lbl > 0:
            target_mask = labeled_3d == seed_lbl
        else:
            target_mask = raw_3d
    else:
        target_mask = raw_3d

    zs, ys, xs = np.where(target_mask)
    total_voxels = int(xs.size)
    if total_voxels == 0:
        return {
            "volume_mm3": 0.0,
            "volume_cm3": 0.0,
            "max_diameter_mm": 0.0,
            "lesion_density_type": "未检出有效前景",
            "density_uniformity": "不可评估",
            "density_stats": {"mean": round(float(cur_roi.mean()), 2), "std": 0.0},
        }

    # 计算精确三维体积与真实 3D Feret 最大径
    vol_mm3 = round(total_voxels * sz * sy * sx, 2)
    vol_cm3 = round(vol_mm3 / 1000.0, 3)
    max_diam_mm = _compute_3d_feret_max_diameter(zs, ys, xs, sz, sy, sx)

    # 内部核心体素统计（先腐蚀 1 像素消除部分容积效应边缘；若病灶过小则保留全掩码）
    eroded = _erode_3d(target_mask)
    core_vals = sub_vol[eroded] if int(eroded.sum()) >= 8 else sub_vol[target_mask]
    all_vals = sub_vol[target_mask]

    mean_v = float(core_vals.mean())
    std_v = float(core_vals.std())
    p25, p75 = float(np.percentile(core_vals, 25)), float(np.percentile(core_vals, 75))
    iqr_v = p75 - p25

    # 结节密度成分临床分型（仅当处于真实 HU 量纲）
    has_hu_scale = is_hu and (float(volume.min()) < -200.0)
    if has_hu_scale:
        solid_ratio = float(np.mean(core_vals >= -200.0))
        ggo_ratio = float(np.mean((core_vals >= -750.0) & (core_vals < -200.0)))
        calc_ratio = float(np.mean(core_vals >= 200.0))
        if calc_ratio >= 0.15:
            density_type = "含钙化高密度结节"
        elif solid_ratio >= 0.80:
            density_type = "实性结节 (Solid)"
        elif ggo_ratio >= 0.80:
            density_type = "纯磨玻璃结节 (Pure GGO)"
        else:
            density_type = "部分实性/混杂磨玻璃结节 (Part-Solid)"
    else:
        density_type = "软组织/占位密度"

    if std_v < 25.0 and iqr_v < 35.0:
        uniformity_label = "均匀"
    elif std_v < 65.0:
        uniformity_label = "欠均匀"
    else:
        uniformity_label = "明显不均匀（混杂密度/内部成分差异显著）"

    unit = "HU" if has_hu_scale else "灰度值"
    density_desc = (
        f"{density_type} · 密度{uniformity_label}"
        f"（核心均值 {mean_v:.1f} {unit}，标准差 {std_v:.1f}，范围 {float(all_vals.min()):.1f}~{float(all_vals.max()):.1f}）"
    )

    # 形态圆形度与血管排除参考指标（中心切片）
    c_mask_2d = target_mask[rel_zc].astype(np.uint8) * 255
    contours, _ = cv2.findContours(c_mask_2d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 1.0
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area_2d = float(cv2.contourArea(cnt))
        peri_2d = float(cv2.arcLength(cnt, True))
        if peri_2d > 1e-4:
            circularity = round(min(1.0, float(4.0 * np.pi * area_2d / (peri_2d * peri_2d))), 3)

    return {
        "volume_mm3": vol_mm3,
        "volume_cm3": vol_cm3,
        "max_diameter_mm": max_diam_mm,
        "lesion_density_type": density_type,
        "density_uniformity": density_desc,
        "density_uniformity_level": uniformity_label,
        "circularity_2d": circularity,
        "vessel_interference_filtered": num_cc > 1,
        "density_stats": {
            "mean": round(mean_v, 2),
            "std": round(std_v, 2),
            "min": round(float(all_vals.min()), 2),
            "max": round(float(all_vals.max()), 2),
            "iqr": round(iqr_v, 2),
            "voxel_count": total_voxels,
            "slices_spanned": int(len(np.unique(zs))),
        },
    }
