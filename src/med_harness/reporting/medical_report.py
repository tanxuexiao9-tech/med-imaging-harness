from __future__ import annotations

import base64
import html
import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from med_harness.loaders.video_loader import VideoCase
from med_harness.loaders.volume_loader import VolumeCase, encode_pil_base64
from med_harness.loaders.wsi_loader import WSICase


def _load_cjk_font(size: int = 16, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            "/System/Library/Fonts/PingFang.ttc",
        ]
        if bold
        else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simsun.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _infer_lesion_nature(modality: str, primary_diag: str, finding: str, quant_density_type: str) -> str:
    if quant_density_type and quant_density_type not in ("不可评估", "未检出有效前景"):
        return quant_density_type
    text = f"{primary_diag} {finding}"
    if "纯磨玻璃" in text or "GGO" in text:
        return "纯磨玻璃结节 (Pure GGO)"
    if "部分实性" in text or "混杂" in text:
        return "部分实性/混杂磨玻璃结节 (Part-Solid)"
    if "实性" in text:
        return "实性占位/结节性病变"
    if "囊性" in text:
        return "囊性病变"
    if "低回声" in text:
        return "实质性低回声结节"
    if "富血供" in text or "造影" in text:
        return "富血供动态占位性病变"
    if "增生" in text or "异型" in text or modality == "wsi_pathology":
        return "局灶性细胞核异型增生灶"
    if modality == "mri_3d":
        return "实质性占位性病变（伴信号异常）"
    return "待定性局灶性占位病变"


def _infer_density_level(modality: str, finding: str, density_uniformity: str, density_stats: Dict[str, Any]) -> str:
    mean_v = density_stats.get("mean")
    std_v = density_stats.get("std")
    text = f"{finding} {density_uniformity}"
    if modality == "ct_3d":
        if mean_v is not None:
            mv = float(mean_v)
            if mv >= 200.0:
                level = "极高密度（钙化/骨样密度）"
            elif mv >= -100.0:
                level = "高密度（软组织/实性密度）"
            elif mv >= -500.0:
                level = "中等偏低密度（磨玻璃样密度）"
            else:
                level = "低密度（含气/轻度磨玻璃密度）"
            extra = f"，核心均值 {mv:.1f} HU" + (f" ± {float(std_v):.1f}" if std_v is not None else "")
            return f"{level}{extra}"
        if "高密度" in text:
            return "高密度（实性/软组织样）"
        if "低密度" in text:
            return "低密度"
        return density_uniformity or "中等/实性密度"
    if modality == "mri_3d":
        if "高信号" in text:
            return "异常高信号（T2/FLAIR 相对高信号）"
        if "低信号" in text:
            return "相对低信号"
        return density_uniformity or "异常信号灶"
    if modality in ("ultrasound", "dynamic_video"):
        if "低回声" in text:
            return "低回声（局部回声减低）"
        if "高回声" in text or "增强" in text:
            return "高回声 / 强化显著区"
        return "回声不均区"
    if modality == "wsi_pathology":
        return "深染高核密度区（核浆比增高）"
    return density_uniformity or "待进一步定量评估"


def _infer_size_summary(ev: Dict[str, Any]) -> str:
    max_d = ev.get("max_diameter_mm")
    vol_mm3 = ev.get("volume_mm3")
    vol_cm3 = ev.get("volume_cm3")
    bbox = ev.get("bbox_norm")
    parts: List[str] = []
    if max_d is not None and float(max_d) > 0:
        parts.append(f"三维最大径约 {float(max_d):.1f} mm")
    if vol_cm3 is not None and float(vol_cm3) > 0:
        parts.append(f"体积约 {float(vol_cm3):.3f} cm³（{float(vol_mm3 or 0):.1f} mm³）")
    elif vol_mm3 is not None and float(vol_mm3) > 0:
        parts.append(f"体积约 {float(vol_mm3):.1f} mm³")
    if not parts and bbox and len(bbox) == 4:
        w_pct = abs(int(bbox[2]) - int(bbox[0])) / 10.0
        h_pct = abs(int(bbox[3]) - int(bbox[1])) / 10.0
        parts.append(f"图像大致范围约占视野 {w_pct:.1f}% × {h_pct:.1f}%（归一化框 {bbox}，建议结合原始物理标尺复核）")
    return "，".join(parts) if parts else "大小待结合原始物理标尺进一步测量"


def _infer_margin_smoothness(finding: str, circularity: Optional[float]) -> str:
    if any(k in finding for k in ("毛刺", "分叶", "浸润", "模糊", "边界欠清", "边界不清")):
        base = "边缘不光滑（边界欠清/伴不规则征象）"
    elif any(k in finding for k in ("边界清", "边界尚清", "光滑", "类圆形", "规整")):
        base = "边缘较光滑（边界尚清/形态较规整）"
    elif circularity is not None:
        c = float(circularity)
        if c >= 0.78:
            base = "边缘较光滑（形态规整）"
        elif c >= 0.58:
            base = "边缘欠光滑（轻度不规则）"
        else:
            base = "边缘不光滑（形态不规则/疑似分叶或毛刺）"
    else:
        base = "边缘尚可辨识，建议高倍/薄层进一步核验细节"

    if circularity is not None:
        return f"{base}（二维圆形度 {float(circularity):.2f}）"
    return base


def _infer_biological_activity(
    modality: str,
    primary_diag: str,
    finding: str,
    max_diameter_mm: Optional[float],
    lesion_nature: str,
) -> str:
    text = f"{primary_diag} {finding} {lesion_nature}"
    if modality == "dynamic_video":
        if any(k in text for k in ("峰值强化", "富血供", "搏动", "明显增强")):
            return "中高生物活动度倾向（动态序列呈显著造影强化/富血供征象，提示血运活跃）"
        return "轻-中度动态变化倾向（建议结合时间-强度曲线定量评估）"
    if modality == "wsi_pathology":
        if any(k in text for k in ("异型", "深染", "核浆比增高", "浸润", "增生")):
            return "高细胞增殖活性倾向（高倍镜见核深染与核浆比增高，建议行 Ki-67 / 免疫组化确证）"
        return "低-中度细胞增殖活性倾向（建议结合病理分级复核）"
    if modality == "mri_3d":
        if "水肿" in text or "占位" in text or "胶质瘤" in text:
            return "中-高潜在生物活动度风险（占位效应伴周围水肿带；单次平扫无法直接测代谢，建议增强 MRI / MRS / PET-CT 确认）"
        return "潜在生物活动度待增强扫描进一步评估"
    if modality == "ultrasound":
        if "纵横比" in text or "低回声" in text or "边界欠清" in text:
            return "中度可疑生物活动度倾向（实质性低回声/形态学风险征象，建议结合 CDFI 血流信号与弹性成像评估）"
        return "生物活动度待结合彩色多普勒血流进一步评估"

    # CT 3D 综合风险评估
    diam = float(max_diameter_mm) if max_diameter_mm is not None else 0.0
    if "钙化" in text:
        return "低生物活动度倾向（以钙化成分为主，多提示陈旧或良性演变；仍建议定期随访）"
    if ("实性" in text or "高度可疑" in text or "恶性" in text) and (diam >= 8.0 or diam == 0.0):
        return "中-高潜在生物活动度风险（实性/可疑结节征象；平扫 CT 无法直接测定代谢活性，建议结合增强 CT 或 PET-CT / 短期薄层复查评估倍增时间）"
    if "磨玻璃" in text or "GGO" in text:
        return "低-中度惰性生长倾向（磨玻璃样结节多呈缓慢演变，建议 3-6 个月薄层 CT 随访评估生长速率）"
    return "生物活动度待进一步评估（建议结合增强扫描或代谢影像确认）"


def build_lesion_clinical_profile(
    report_dict: Dict[str, Any],
    step_traces: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    从诊断报告与工具测量轨迹中提炼用户关注的五维病灶核心临床特征：
    1. 病灶性质  2. 密度高低  3. 大小  4. 边缘是否光滑  5. 生物活动度
    """
    modality = str(report_dict.get("modality", "ct_3d"))
    primary_diag = str(report_dict.get("primary_diagnosis", ""))
    evidences = list(report_dict.get("evidences") or [])
    ev = evidences[0] if evidences else {}

    # 从 commit_evidence_and_measure 的工具回包中提取更丰富的 3D 测量指标（circularity_2d, lesion_density_type, density_stats）
    quant_extra: Dict[str, Any] = {}
    for st in reversed(step_traces or []):
        meta = st.get("result_meta") or {}
        if isinstance(meta, dict):
            if meta.get("lesion_3d_metrics") and isinstance(meta["lesion_3d_metrics"], dict):
                quant_extra.update(meta["lesion_3d_metrics"])
                break
            if "circularity_2d" in meta or "density_stats" in meta:
                quant_extra.update(meta)
                break

    finding = str(ev.get("finding") or report_dict.get("reasoning_summary") or "")
    density_uniformity = str(ev.get("density_uniformity") or quant_extra.get("density_uniformity") or "")
    density_stats = quant_extra.get("density_stats") if isinstance(quant_extra.get("density_stats"), dict) else {}
    circularity = quant_extra.get("circularity_2d")
    quant_density_type = str(quant_extra.get("lesion_density_type") or "")

    lesion_nature = _infer_lesion_nature(modality, primary_diag, finding, quant_density_type)
    density_level = _infer_density_level(modality, finding, density_uniformity, density_stats)
    size_summary = _infer_size_summary(ev)
    margin_smoothness = _infer_margin_smoothness(finding, circularity)
    biological_activity = _infer_biological_activity(
        modality, primary_diag, finding, ev.get("max_diameter_mm"), lesion_nature
    )

    return {
        "anatomical_location": str(ev.get("anatomical_location") or "见定位框标注区"),
        "modality_anchor": str(ev.get("modality_anchor") or "-"),
        "bbox_norm": ev.get("bbox_norm"),
        "lesion_nature": lesion_nature,
        "density_level": density_level,
        "size_summary": size_summary,
        "margin_smoothness": margin_smoothness,
        "biological_activity": biological_activity,
    }


def extract_primary_lesion_image(
    sandbox: Any,
    report_dict: Dict[str, Any],
    fallback_b64: Optional[str] = None,
    out_size: int = 560,
) -> Optional[Image.Image]:
    """获取最适合进行大致位置框注的单张代表性病灶切面/帧/病理视野图。"""
    evidences = list(report_dict.get("evidences") or [])
    ev = evidences[0] if evidences else {}
    case_obj = getattr(sandbox, "_case_obj", None)
    if case_obj is None and hasattr(sandbox, "sub_sandboxes"):
        subs = getattr(sandbox, "sub_sandboxes") or {}
        if subs:
            first_sb = next(iter(subs.values()))
            case_obj = getattr(first_sb, "_case_obj", None)

    try:
        if isinstance(case_obj, VolumeCase):
            z_len = case_obj.shape[0]
            sl_idx = ev.get("slice_index")
            if sl_idx is None:
                anchor = str(ev.get("modality_anchor", ""))
                digits = [int(s) for s in anchor.replace("_", " ").split() if s.isdigit()]
                sl_idx = digits[-1] if digits else (z_len // 2)
            sl_idx = max(0, min(z_len - 1, int(sl_idx)))
            preset = "lung" if report_dict.get("modality") == "ct_3d" else "default"
            sl_2d = case_obj.get_slice_2d("axial", sl_idx, preset)
            return Image.fromarray(sl_2d).convert("RGB").resize((out_size, out_size), Image.Resampling.BILINEAR)
        if isinstance(case_obj, VideoCase):
            f_idx = ev.get("frame_index")
            if f_idx is None:
                f_idx = case_obj.num_frames // 2
            f_idx = max(0, min(case_obj.num_frames - 1, int(f_idx)))
            return Image.fromarray(case_obj.frames[f_idx]).convert("RGB").resize((out_size, out_size), Image.Resampling.BILINEAR)
        if isinstance(case_obj, WSICase):
            return case_obj.render_overview(out_size=out_size).convert("RGB")
    except Exception:
        pass

    if fallback_b64:
        try:
            raw = base64.b64decode(fallback_b64)
            return Image.open(io.BytesIO(raw)).convert("RGB").resize((out_size, out_size), Image.Resampling.BILINEAR)
        except Exception:
            pass
    return None


def _wrap_text(text: str, max_chars: int = 24) -> List[str]:
    lines: List[str] = []
    cur = ""
    for ch in text:
        cur += ch
        if len(cur) >= max_chars:
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    return lines or ["-"]


def annotate_lesion_image(
    base_image: Image.Image,
    lesion_profile: Dict[str, Any],
    evidences: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Image.Image, str]:
    """
    在病灶图上绘制【大致位置框柱】（带适度留白与高亮角标，不做过度像素勾边），
    并在右侧清晰拼贴五维核心临床标注卡（病灶性质、密度高低、大小、边缘光滑度、生物活动度）。
    """
    img = base_image.convert("RGB")
    w, h = img.size
    panel_w = 420
    canvas = Image.new("RGB", (w + panel_w, h), (15, 23, 34))
    canvas.paste(img, (0, 0))

    draw = ImageDraw.Draw(canvas)
    font_title = _load_cjk_font(size=18, bold=True)
    font_label = _load_cjk_font(size=14, bold=True)
    font_body = _load_cjk_font(size=13, bold=False)
    font_tag = _load_cjk_font(size=13, bold=True)

    # 1. 绘制大致位置框柱（向外适度扩展 2.5% 作为“大致位置区域”视觉提示）
    boxes_to_draw: List[Tuple[str, List[int]]] = []
    for idx, ev in enumerate(evidences or [], start=1):
        b = ev.get("bbox_norm")
        if b and len(b) == 4:
            boxes_to_draw.append((str(ev.get("evidence_id") or f"EV-0{idx}"), b))
    if not boxes_to_draw and lesion_profile.get("bbox_norm"):
        boxes_to_draw.append(("病灶大致区", lesion_profile["bbox_norm"]))

    box_color = (255, 196, 0)  # 醒目琥珀黄
    accent_color = (56, 189, 248)  # 医疗青蓝

    for tag, bbox in boxes_to_draw:
        pad = 6
        x1 = int(max(4, min(w - 10, (int(bbox[0]) - pad) / 1000.0 * w)))
        y1 = int(max(4, min(h - 10, (int(bbox[1]) - pad) / 1000.0 * h)))
        x2 = int(max(x1 + 16, min(w - 4, (int(bbox[2]) + pad) / 1000.0 * w)))
        y2 = int(max(y1 + 16, min(h - 4, (int(bbox[3]) + pad) / 1000.0 * h)))

        # 外框细线 + 四角粗括号（直观表达“大致位置框柱”）
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)
        c_len = max(12, min(26, (x2 - x1) // 4, (y2 - y1) // 4))
        for (cx, cy, dx, dy) in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            draw.line([(cx, cy), (cx + dx * c_len, cy)], fill=box_color, width=4)
            draw.line([(cx, cy), (cx, cy + dy * c_len)], fill=box_color, width=4)

        label_text = f"{tag} · 大致病灶区"
        tw = int(draw.textlength(label_text, font=font_tag)) + 14
        th = 24
        ly = max(4, y1 - th - 4)
        draw.rectangle([x1, ly, min(w - 4, x1 + tw), ly + th], fill=(15, 23, 34), outline=box_color, width=1)
        draw.text((x1 + 7, ly + 4), label_text, fill=box_color, font=font_tag)
        # 绘制从病灶框右侧中点指向临床特征标注面板的引导线，明确指向目标病灶
        mid_y = (y1 + y2) // 2
        draw.line([(x2, mid_y), (w, mid_y)], fill=(56, 189, 248), width=2)
        draw.ellipse([x2 - 3, mid_y - 3, x2 + 3, mid_y + 3], fill=box_color)

    # 左下角锚点水印
    anchor_str = f"锚点: {lesion_profile.get('modality_anchor', '-')} | 部位: {lesion_profile.get('anatomical_location', '-')}"
    draw.rectangle([8, h - 30, w - 8, h - 6], fill=(10, 15, 24))
    draw.text((14, h - 26), anchor_str[:46], fill=(203, 213, 225), font=font_body)

    # 2. 右侧临床五维标注面板
    px = w + 18
    py = 18
    draw.line([(w, 0), (w, h)], fill=(51, 65, 85), width=2)
    draw.text((px, py), "病灶五维临床特征标注", fill=(248, 250, 252), font=font_title)
    py += 28
    draw.line([(px, py), (w + panel_w - 18, py)], fill=accent_color, width=2)
    py += 14

    items = [
        ("1. 病灶性质", lesion_profile.get("lesion_nature", "-")),
        ("2. 密度高低", lesion_profile.get("density_level", "-")),
        ("3. 病灶大小", lesion_profile.get("size_summary", "-")),
        ("4. 边缘光滑度", lesion_profile.get("margin_smoothness", "-")),
        ("5. 生物活动度", lesion_profile.get("biological_activity", "-")),
    ]

    for title, val in items:
        if py > h - 48:
            break
        draw.text((px, py), title, fill=accent_color, font=font_label)
        py += 21
        for line in _wrap_text(str(val), max_chars=24):
            if py > h - 30:
                break
            draw.text((px + 6, py), line, fill=(226, 232, 240), font=font_body)
            py += 19
        py += 8

    return canvas, encode_pil_base64(canvas)


def generate_medical_report_markdown(
    report_dict: Dict[str, Any],
    lesion_profile: Dict[str, Any],
    *,
    report_time: Optional[str] = None,
) -> str:
    ts = report_time or time.strftime("%Y-%m-%d %H:%M:%S")
    mod_map = {
        "ct_3d": "CT 三维体数据",
        "mri_3d": "MRI 多序列三维影像",
        "ultrasound": "超声影像",
        "dynamic_video": "动态超声/造影序列 (2D+T)",
        "wsi_pathology": "全视野数字病理切片 (WSI)",
    }
    mod_label = mod_map.get(str(report_dict.get("modality", "")), str(report_dict.get("modality", "-")))
    diffs = "、".join(report_dict.get("differential_diagnoses") or []) or "暂无"
    conf_pct = round(float(report_dict.get("confidence", 0.0)) * 100.0, 1)

    ev_lines: List[str] = []
    for ev in report_dict.get("evidences") or []:
        ev_lines.append(
            f"- **{ev.get('evidence_id', 'EV')}**（锚点：`{ev.get('modality_anchor', '-')}`，部位：{ev.get('anatomical_location') or '见图示'}，"
            f"大致定位框：`{ev.get('bbox_norm')}`，核验状态：`{ev.get('verification_status', '-')}`）：{ev.get('finding', '')}"
        )
    ev_block = "\n".join(ev_lines) if ev_lines else "- 暂无结构化定位证据。"

    return f"""# 医学影像与病理精细化辅助诊断报告

- **病例编号**：`{report_dict.get("case_id", "-")}`
- **检查模态**：{mod_label}
- **解剖定位**：{lesion_profile.get("anatomical_location", "-")}
- **证据核验状态**：`{report_dict.get("verification_status", "unverified")}`
- **报告生成时间**：{ts}

## 一、病灶五维核心特征评估

| 评估维度 | 临床评估与定量结论 |
|---|---|
| **病灶性质** | {lesion_profile.get("lesion_nature", "-")} |
| **密度高低** | {lesion_profile.get("density_level", "-")} |
| **病灶大小** | {lesion_profile.get("size_summary", "-")} |
| **边缘是否光滑** | {lesion_profile.get("margin_smoothness", "-")} |
| **生物活动度** | {lesion_profile.get("biological_activity", "-")} |

## 二、影像/病理所见与定位证据链

{ev_block}

## 三、综合诊断意见

- **主要诊断意见**：{report_dict.get("primary_diagnosis", "-")}（模型置信度：{conf_pct}%）
- **鉴别诊断**：{diffs}
- **临床推理依据**：{report_dict.get("reasoning_summary", "-")}

## 四、进一步检查与临床随访建议

1. 结合患者既往病史、肿瘤标志物及既往同类影像对比病灶动态演变。
2. 如需明确生物活动度及良恶性定性，建议视临床指征完善增强 CT/MRI、PET-CT 或病理穿刺/免疫组化检查。
3. 请临床及影像/病理执业医师结合完整原始影像复核并签发最终正式报告。

> **声明**：本报告由 Med-Harness AI 辅助诊断系统自动生成，仅供临床决策参考，不可替代执业医师的独立诊断意见。
"""


def generate_medical_report_html(
    report_dict: Dict[str, Any],
    lesion_profile: Dict[str, Any],
    annotated_image_b64: Optional[str] = None,
    *,
    report_time: Optional[str] = None,
) -> str:
    """生成单文件、可打印、可离线浏览的标准医院风格 HTML 医学诊断报告（内嵌大致定位标注图）。"""
    ts = report_time or time.strftime("%Y-%m-%d %H:%M:%S")
    esc = html.escape
    mod_map = {
        "ct_3d": "CT 三维体数据扫描",
        "mri_3d": "MRI 三维多序列扫描",
        "ultrasound": "超声影像检查",
        "dynamic_video": "动态超声/造影序列 (2D+T)",
        "wsi_pathology": "全视野数字病理切片 (WSI)",
    }
    mod_label = mod_map.get(str(report_dict.get("modality", "")), str(report_dict.get("modality", "-")))
    verified = str(report_dict.get("verification_status", "unverified")) == "verified"
    badge_cls = "badge-ok" if verified else "badge-warn"
    badge_txt = "证据链已核验 (VERIFIED)" if verified else f"核验状态: {report_dict.get('verification_status', 'unverified')}"
    conf_pct = round(float(report_dict.get("confidence", 0.0)) * 100.0, 1)
    diffs = "、".join(report_dict.get("differential_diagnoses") or []) or "暂无"

    img_section = ""
    if annotated_image_b64:
        img_section = f"""
        <section class="card">
          <h2>二、病灶大致定位与五维特征标注图</h2>
          <p class="hint">图示以琥珀黄框柱标出病灶大致解剖区域（非像素级精细勾边），右侧同步列明病灶性质、密度高低、大小、边缘光滑度与生物活动度评估。</p>
          <div class="img-wrap">
            <img src="data:image/png;base64,{annotated_image_b64}" alt="病灶大致位置与五维特征标注图" />
          </div>
        </section>
        """

    ev_rows = []
    for ev in report_dict.get("evidences") or []:
        ev_rows.append(
            f"""
            <tr>
              <td><strong>{esc(str(ev.get("evidence_id", "-")))}</strong></td>
              <td>{esc(str(ev.get("anatomical_location") or lesion_profile.get("anatomical_location", "-")))}</td>
              <td><code>{esc(str(ev.get("modality_anchor", "-")))}</code></td>
              <td><code>{esc(str(ev.get("bbox_norm", "-")))}</code></td>
              <td>{esc(str(ev.get("finding", "-")))}</td>
            </tr>
            """
        )
    ev_tbody = "\n".join(ev_rows) or '<tr><td colspan="5">暂无结构化定位证据</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>医学影像辅助诊断报告 - {esc(str(report_dict.get("case_id", "")))}</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 28px 18px;
      background: #f1f5f9; color: #0f172a;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
      line-height: 1.65;
    }}
    .sheet {{
      max-width: 980px; margin: 0 auto; background: #ffffff;
      border-radius: 14px; box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
      overflow: hidden; border: 1px solid #e2e8f0;
    }}
    .header {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
      color: #f8fafc; padding: 26px 32px;
      display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap;
    }}
    .header h1 {{ margin: 0 0 6px; font-size: 22px; letter-spacing: 0.5px; }}
    .header .sub {{ margin: 0; color: #cbd5e1; font-size: 13px; }}
    .badge {{
      padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    }}
    .badge-ok {{ background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.5); }}
    .badge-warn {{ background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.5); }}
    .meta-bar {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px; padding: 16px 32px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; font-size: 13px;
    }}
    .meta-bar .k {{ color: #64748b; display: block; font-size: 12px; }}
    .meta-bar .v {{ font-weight: 600; color: #0f172a; }}
    .content {{ padding: 24px 32px 32px; }}
    .card {{ margin-bottom: 24px; }}
    h2 {{
      font-size: 16px; color: #0f172a; margin: 0 0 12px;
      padding-left: 10px; border-left: 4px solid #0284c7;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 10px 12px; border: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
    th {{ background: #f8fafc; color: #334155; font-weight: 600; }}
    .dim-col {{ width: 160px; background: #f8fafc; font-weight: 600; color: #0369a1; }}
    .img-wrap {{
      background: #0f172a; border-radius: 10px; padding: 12px; text-align: center;
      border: 1px solid #cbd5e1;
    }}
    .img-wrap img {{ max-width: 100%; height: auto; border-radius: 6px; display: block; margin: 0 auto; }}
    .hint {{ margin: 0 0 10px; font-size: 13px; color: #475569; }}
    .diag-box {{
      background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 10px; padding: 16px 18px;
    }}
    .diag-main {{ font-size: 17px; font-weight: 700; color: #0c4a6e; margin: 0 0 8px; }}
    .diag-row {{ margin: 6px 0; font-size: 14px; color: #1e293b; }}
    .advice-list {{ margin: 0; padding-left: 20px; font-size: 14px; color: #334155; }}
    .advice-list li {{ margin-bottom: 6px; }}
    .disclaimer {{
      margin-top: 24px; padding: 12px 16px; border-radius: 8px;
      background: #fffbeb; border: 1px solid #fde68a; color: #92400e; font-size: 12.5px;
    }}
    code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 12.5px; }}
    @media print {{
      body {{ background: #fff; padding: 0; }}
      .sheet {{ box-shadow: none; border: none; }}
    }}
  </style>
</head>
<body>
  <div class="sheet">
    <div class="header">
      <div>
        <h1>医学影像与病理精细化辅助诊断报告</h1>
        <p class="sub">Med-Harness Clinical Diagnostic Report · 五维病灶特征与定位证据链</p>
      </div>
      <span class="badge {badge_cls}">{esc(badge_txt)}</span>
    </div>

    <div class="meta-bar">
      <div><span class="k">病例编号</span><span class="v">{esc(str(report_dict.get("case_id", "-")))}</span></div>
      <div><span class="k">检查模态</span><span class="v">{esc(mod_label)}</span></div>
      <div><span class="k">大致解剖位置</span><span class="v">{esc(str(lesion_profile.get("anatomical_location", "-")))}</span></div>
      <div><span class="k">报告时间</span><span class="v">{esc(ts)}</span></div>
    </div>

    <div class="content">
      <section class="card">
        <h2>一、病灶五维核心特征评估</h2>
        <table>
          <tbody>
            <tr><td class="dim-col">1. 病灶性质</td><td>{esc(str(lesion_profile.get("lesion_nature", "-")))}</td></tr>
            <tr><td class="dim-col">2. 密度高低</td><td>{esc(str(lesion_profile.get("density_level", "-")))}</td></tr>
            <tr><td class="dim-col">3. 病灶大小</td><td>{esc(str(lesion_profile.get("size_summary", "-")))}</td></tr>
            <tr><td class="dim-col">4. 边缘是否光滑</td><td>{esc(str(lesion_profile.get("margin_smoothness", "-")))}</td></tr>
            <tr><td class="dim-col">5. 生物活动度</td><td>{esc(str(lesion_profile.get("biological_activity", "-")))}</td></tr>
          </tbody>
        </table>
      </section>

      {img_section}

      <section class="card">
        <h2>三、影像/病理所见与定位证据链</h2>
        <table>
          <thead>
            <tr><th>证据编号</th><th>大致解剖部位</th><th>切片/帧锚点</th><th>大致定位框 (0-1000)</th><th>影像/病理征象</th></tr>
          </thead>
          <tbody>
            {ev_tbody}
          </tbody>
        </table>
      </section>

      <section class="card">
        <h2>四、综合诊断意见与鉴别诊断</h2>
        <div class="diag-box">
          <div class="diag-main">主要诊断：{esc(str(report_dict.get("primary_diagnosis", "-")))}</div>
          <div class="diag-row"><strong>鉴别诊断：</strong>{esc(diffs)}</div>
          <div class="diag-row"><strong>综合置信度：</strong>{conf_pct}%</div>
          <div class="diag-row"><strong>临床推理依据：</strong>{esc(str(report_dict.get("reasoning_summary", "-")))}</div>
        </div>
      </section>

      <section class="card">
        <h2>五、临床进一步检查与随访建议</h2>
        <ul class="advice-list">
          <li>建议结合患者临床症状、既往病史及历史影像资料对比病灶大小与密度动态变化。</li>
          <li>针对生物活动度与良恶性定性，建议视临床指征进一步行增强 CT/MRI、PET-CT 或病理穿刺及免疫组化（如 Ki-67 等）核验。</li>
          <li>本报告定位框为病灶大致区域提示，手术或穿刺路径规划请以 PACS 原始三维影像与执业医师实测为准。</li>
        </ul>
      </section>

      <div class="disclaimer">
        <strong>医学免责声明：</strong>本报告由 Med-Harness 医疗影像 AI 辅助系统自动生成，仅用于科研演练与临床辅助参考，不构成正式医疗诊断书，最终诊断与诊疗方案须由具备执业资格的临床/影像/病理医师审阅签发。
      </div>
    </div>
  </div>
</body>
</html>
"""
