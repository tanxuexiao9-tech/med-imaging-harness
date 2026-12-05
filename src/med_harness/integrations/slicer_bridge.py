from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from med_harness.loaders.volume_loader import VolumeCase
from med_harness.spatial.coordinate_transform import CoordinateTransformer
from med_harness.spatial.geometry import VolumeGeometry

SLICER_MARKUPS_SCHEMA = (
    "https://raw.githubusercontent.com/slicer/slicer/main/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#"
)


def detect_slicer_executable() -> Optional[str]:
    """
    自动探测本机已安装的 3D Slicer 可执行路径：
    1. 优先读取环境变量 SLICER_EXE
    2. 检查 PATH 中的 Slicer / Slicer.exe
    3. 扫描 Windows / macOS / Linux 常见安装目录
    """
    env_exe = os.environ.get("SLICER_EXE", "").strip()
    if env_exe and Path(env_exe).exists():
        return env_exe

    for cmd in ("Slicer", "Slicer.exe"):
        found = shutil.which(cmd)
        if found:
            return found

    patterns: List[str] = []
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        patterns.append(str(Path(local_app) / "slicer.org" / "Slicer *" / "Slicer.exe"))
        patterns.append(str(Path(local_app) / "NA-MIC" / "Slicer *" / "Slicer.exe"))
    patterns.extend(
        [
            r"C:\Program Files\Slicer*\Slicer.exe",
            r"C:\Program Files\slicer.org\Slicer *\Slicer.exe",
            "/Applications/Slicer.app/Contents/MacOS/Slicer",
            "/opt/Slicer*/Slicer",
        ]
    )
    for pat in patterns:
        matches = sorted(glob.glob(pat), reverse=True)
        for m in matches:
            if Path(m).is_file():
                return m
    return None


def _geometry_from_volume(vc: VolumeCase) -> VolumeGeometry:
    return VolumeGeometry(
        shape=vc.shape,
        spacing=vc.spacing,
        origin=vc.origin,
        direction=vc.direction,
        coordinate_system=vc.coordinate_system,
    )


def export_volume_to_nrrd(vc: VolumeCase, out_path: Path) -> Path:
    """
    零外部依赖将 VolumeCase 导出为 3D Slicer 原生支持的 NRRD (.nrrd) 体数据文件，
    完整保留真实三维体素间距 (spacing) 与原点 (origin)，便于 .npz 样例也能直接在 3D Slicer 打开。
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vol = np.ascontiguousarray(vc.volume.astype(np.float32))
    nz, ny, nx = vol.shape
    sz, sy, sx = [float(v) for v in vc.spacing]
    ox, oy, oz = [float(v) for v in vc.origin]
    space = "left-posterior-superior" if vc.coordinate_system.upper() == "LPS" else "right-anterior-superior"

    header_lines = [
        "NRRD0004",
        "type: float",
        "dimension: 3",
        f"space: {space}",
        f"sizes: {nx} {ny} {nz}",
        f"space directions: ({sx},0,0) (0,{sy},0) (0,0,{sz})",
        "kinds: domain domain domain",
        "endian: little",
        "encoding: raw",
        f"space origin: ({ox},{oy},{oz})",
        "",
        "",
    ]
    header_bytes = "\n".join(header_lines).encode("ascii")
    with open(out_path, "wb") as f:
        f.write(header_bytes)
        f.write(vol.tobytes(order="C"))
    return out_path


def _to_lps_point(pt: Sequence[float], coord_sys: str, transformer: CoordinateTransformer) -> List[float]:
    if coord_sys.upper() == "RAS":
        return [round(v, 3) for v in transformer.ras_to_lps(pt)]
    return [round(float(v), 3) for v in pt]


def export_evidences_to_slicer_mrk_json(
    evidences: List[Dict[str, Any]],
    *,
    volume_case: Optional[VolumeCase] = None,
    lesion_profile: Optional[Dict[str, Any]] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    将 Med-Harness 诊断证据导出为标准 3D Slicer 5.x Markups ROI (.mrk.json) 文件（LPS 坐标系）：
    直接拖入 3D Slicer 即可在轴位/冠位/矢状位与 3D 视图中显示病灶大致定位框及五维临床描述。
    """
    transformer = CoordinateTransformer()
    geom = _geometry_from_volume(volume_case) if volume_case is not None else None
    markups: List[Dict[str, Any]] = []

    profile_summary = ""
    if lesion_profile:
        profile_summary = (
            f"性质:{lesion_profile.get('lesion_nature', '-')} | "
            f"密度:{lesion_profile.get('density_level', '-')} | "
            f"大小:{lesion_profile.get('size_summary', '-')} | "
            f"边缘:{lesion_profile.get('margin_smoothness', '-')} | "
            f"活动度:{lesion_profile.get('biological_activity', '-')}"
        )

    for idx, ev in enumerate(evidences, start=1):
        eid = str(ev.get("evidence_id") or f"EV-0{idx}")
        bbox = ev.get("bbox_norm")
        coord_sys = str(ev.get("coordinate_system") or (geom.coordinate_system if geom else "LPS"))

        center_lps: List[float] = [0.0, 0.0, 0.0]
        size_mm: List[float] = [20.0, 20.0, 20.0]

        if geom is not None and bbox and len(bbox) == 4:
            nz, ny, nx = geom.shape
            sz, sy, sx = [float(v) for v in geom.spacing]
            x1_px = float(bbox[0]) / 1000.0 * max(1, nx - 1)
            y1_px = float(bbox[1]) / 1000.0 * max(1, ny - 1)
            x2_px = float(bbox[2]) / 1000.0 * max(1, nx - 1)
            y2_px = float(bbox[3]) / 1000.0 * max(1, ny - 1)
            cx_px = (x1_px + x2_px) / 2.0
            cy_px = (y1_px + y2_px) / 2.0

            sl_idx = ev.get("slice_index")
            if sl_idx is None:
                anchor = str(ev.get("modality_anchor", ""))
                digits = [int(s) for s in anchor.replace("_", " ").split() if s.isdigit()]
                sl_idx = digits[-1] if digits else (nz // 2)
            cz_px = float(max(0, min(nz - 1, int(sl_idx))))

            phys_c = transformer.voxel_to_physical((cx_px, cy_px, cz_px), geom, check_bounds=False)
            center_lps = _to_lps_point(phys_c, geom.coordinate_system, transformer)

            w_mm = max(sx * 2.0, abs(x2_px - x1_px) * sx)
            h_mm = max(sy * 2.0, abs(y2_px - y1_px) * sy)
            d_mm = float(ev.get("max_diameter_mm") or max(w_mm, h_mm) * 0.8)
            d_mm = max(sz * 2.0, min(d_mm, nz * sz))
            size_mm = [round(w_mm, 2), round(h_mm, 2), round(d_mm, 2)]
        elif ev.get("physical_coordinate_mm") and len(ev["physical_coordinate_mm"]) == 3:
            center_lps = _to_lps_point(ev["physical_coordinate_mm"], coord_sys, transformer)
            d = float(ev.get("max_diameter_mm") or 20.0)
            size_mm = [round(d, 2), round(d, 2), round(d, 2)]

        desc = str(ev.get("finding", ""))
        if profile_summary:
            desc = f"{desc} || {profile_summary}" if desc else profile_summary

        markups.append(
            {
                "type": "ROI",
                "coordinateSystem": "LPS",
                "coordinateUnits": "mm",
                "locked": False,
                "fixedNumberOfControlPoints": False,
                "labelFormat": "%N",
                "roiType": "Box",
                "center": center_lps,
                "orientation": [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
                "size": size_mm,
                "insideOut": False,
                "controlPoints": [
                    {
                        "id": str(idx),
                        "label": f"{eid} ({ev.get('anatomical_location') or '病灶大致区'})",
                        "description": desc,
                        "position": center_lps,
                        "orientation": [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
                        "selected": True,
                        "locked": False,
                        "visibility": True,
                        "positionStatus": "defined",
                    }
                ],
                "display": {
                    "visibility": True,
                    "opacity": 0.9,
                    "color": [1.0, 0.77, 0.0],
                    "selectedColor": [1.0, 0.77, 0.0],
                    "activeColor": [0.22, 0.74, 0.97],
                    "fillVisibility": True,
                    "outlineVisibility": True,
                    "fillOpacity": 0.15,
                    "outlineOpacity": 1.0,
                    "textScale": 2.5,
                },
            }
        )

    doc: Dict[str, Any] = {
        "@schema": SLICER_MARKUPS_SCHEMA,
        "markups": markups,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc


def import_slicer_mrk_json(
    mrk_source: Union[Path, str, Dict[str, Any]],
    volume_case: VolumeCase,
) -> List[Dict[str, Any]]:
    """
    解析 3D Slicer 导出的 .mrk.json（支持 ROI Box 与 Fiducial，自动兼容 LPS / RAS 坐标系），
    并结合原始 VolumeCase 几何信息反算为 Med-Harness 标准 gt_bbox_norm (0-1000) 与 slice_index。
    """
    if isinstance(mrk_source, dict):
        doc = mrk_source
    else:
        p = Path(mrk_source)
        doc = json.loads(p.read_text(encoding="utf-8"))

    geom = _geometry_from_volume(volume_case)
    nz, ny, nx = geom.shape
    sz, sy, sx = [float(v) for v in geom.spacing]
    transformer = CoordinateTransformer()
    results: List[Dict[str, Any]] = []

    for idx, mk in enumerate(doc.get("markups") or [], start=1):
        mtype = str(mk.get("type", "ROI"))
        csys = str(mk.get("coordinateSystem", "LPS")).upper()
        cps = mk.get("controlPoints") or []

        def _convert_pt_to_vol_sys(pt: Sequence[float]) -> Sequence[float]:
            if csys == geom.coordinate_system.upper():
                return [float(v) for v in pt]
            if csys == "LPS" and geom.coordinate_system.upper() == "RAS":
                return list(transformer.lps_to_ras(pt))
            if csys == "RAS" and geom.coordinate_system.upper() == "LPS":
                return list(transformer.ras_to_lps(pt))
            return [float(v) for v in pt]

        if mtype == "ROI" and mk.get("center") and mk.get("size"):
            center_raw = mk["center"]
            size_raw = [abs(float(v)) for v in mk["size"]]
            center_vol = _convert_pt_to_vol_sys(center_raw)
            cx, cy, cz = transformer.physical_to_voxel(center_vol, geom, check_bounds=False)
            half_x_vx = (size_raw[0] / 2.0) / max(sx, 1e-4)
            half_y_vx = (size_raw[1] / 2.0) / max(sy, 1e-4)
            x1 = max(0, min(1000, int(round((cx - half_x_vx) / max(1, nx - 1) * 1000))))
            y1 = max(0, min(1000, int(round((cy - half_y_vx) / max(1, ny - 1) * 1000))))
            x2 = max(x1 + 1, min(1000, int(round((cx + half_x_vx) / max(1, nx - 1) * 1000))))
            y2 = max(y1 + 1, min(1000, int(round((cy + half_y_vx) / max(1, ny - 1) * 1000))))
            sl_idx = max(0, min(nz - 1, int(round(cz))))
            label = str((cps[0].get("label") if cps else None) or f"SLICER-ROI-{idx}")
            desc = str((cps[0].get("description") if cps else None) or "")
            results.append(
                {
                    "label": label,
                    "description": desc,
                    "markup_type": "ROI",
                    "coordinate_system": csys,
                    "physical_center_mm": [round(float(v), 3) for v in center_raw],
                    "size_mm": [round(float(v), 2) for v in size_raw],
                    "slice_index": sl_idx,
                    "gt_bbox_norm": [x1, y1, x2, y2],
                }
            )
        elif cps:
            for j, cp in enumerate(cps, start=1):
                pos = cp.get("position")
                if not pos or len(pos) != 3:
                    continue
                pt_vol = _convert_pt_to_vol_sys(pos)
                cx, cy, cz = transformer.physical_to_voxel(pt_vol, geom, check_bounds=False)
                r_px = max(6.0, 10.0 / max(sx, 1e-4))
                x1 = max(0, min(1000, int(round((cx - r_px) / max(1, nx - 1) * 1000))))
                y1 = max(0, min(1000, int(round((cy - r_px) / max(1, ny - 1) * 1000))))
                x2 = max(x1 + 1, min(1000, int(round((cx + r_px) / max(1, nx - 1) * 1000))))
                y2 = max(y1 + 1, min(1000, int(round((cy + r_px) / max(1, ny - 1) * 1000))))
                results.append(
                    {
                        "label": str(cp.get("label") or f"SLICER-PT-{idx}-{j}"),
                        "description": str(cp.get("description") or ""),
                        "markup_type": mtype,
                        "coordinate_system": csys,
                        "physical_center_mm": [round(float(v), 3) for v in pos],
                        "size_mm": [20.0, 20.0, 20.0],
                        "slice_index": max(0, min(nz - 1, int(round(cz)))),
                        "gt_bbox_norm": [x1, y1, x2, y2],
                    }
                )

    return results


def build_manifest_entry_from_slicer(
    *,
    case_id: str,
    modality: str,
    file_path: Union[Path, str],
    mrk_source: Union[Path, str, Dict[str, Any]],
    gt_diagnosis: str = "",
) -> Dict[str, Any]:
    """将 3D Slicer 导出的 .mrk.json 真值框一键转换为 Med-Harness manifest.json 评测条目。"""
    fpath = Path(file_path)
    vc = VolumeCase(fpath)
    rois = import_slicer_mrk_json(mrk_source, vc)
    if not rois:
        raise ValueError("3D Slicer .mrk.json 中未解析到有效的 ROI 或定位点")
    primary = rois[0]
    return {
        "case_id": case_id,
        "modality": modality,
        "file_path": str(fpath),
        "gt_diagnosis": gt_diagnosis or primary["label"],
        "gt_bbox_norm": primary["gt_bbox_norm"],
        "gt_slice_index": primary["slice_index"],
        "gt_size_mm": primary["size_mm"],
        "naive_units": int(vc.shape[0]),
        "source": "3d_slicer_mrk_json",
        "all_slicer_rois": rois,
    }


def generate_slicer_loader_script(volume_path: Path, mrk_path: Path, out_script_path: Path) -> Path:
    """生成 3D Slicer 启动加载脚本：自动载入体数据与病灶 ROI 框并将十字线跳转至病灶中心。"""
    out_script_path = Path(out_script_path)
    out_script_path.parent.mkdir(parents=True, exist_ok=True)
    vol_str = str(Path(volume_path).resolve()).replace("\\", "\\\\")
    mrk_str = str(Path(mrk_path).resolve()).replace("\\", "\\\\")
    script = f'''import slicer

vol_path = "{vol_str}"
mrk_path = "{mrk_str}"

vol_node = slicer.util.loadVolume(vol_path)
roi_node = slicer.util.loadMarkups(mrk_path)

slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
if vol_node:
    slicer.util.setSliceViewerLayers(background=vol_node)
    slicer.util.resetSliceViews()

if roi_node and roi_node.GetNumberOfControlPoints() > 0:
    center_ras = [0.0, 0.0, 0.0]
    roi_node.GetNthControlPointPositionWorld(0, center_ras)
    slicer.modules.markups.logic().JumpSlicesToLocation(center_ras[0], center_ras[1], center_ras[2], True)
'''
    out_script_path.write_text(script, encoding="utf-8")
    return out_script_path


def launch_in_slicer(
    volume_case: VolumeCase,
    evidences: List[Dict[str, Any]],
    *,
    export_dir: Path,
    case_id: str,
    lesion_profile: Optional[Dict[str, Any]] = None,
    slicer_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """
    一键在本地 3D Slicer 中联动打开病例体数据 + Agent 病灶 3D ROI 框：
    - 若源数据为 .npz，自动转存为 3D Slicer 原生 .nrrd
    - 自动生成 .mrk.json 与加载脚本
    - 若本机已安装 3D Slicer 则异步拉起；未安装则返回导出路径与安装指引，不报错崩溃
    """
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    raw_src = getattr(volume_case, "path", None) or getattr(volume_case, "file_path", None)
    src_path = Path(raw_src) if raw_src else Path(f"{case_id}.npz")
    if src_path.suffix.lower() == ".npz":
        slicer_vol_path = export_volume_to_nrrd(volume_case, export_dir / f"{case_id}.nrrd")
    else:
        slicer_vol_path = src_path

    mrk_path = export_dir / f"{case_id}_lesion.mrk.json"
    export_evidences_to_slicer_mrk_json(
        evidences,
        volume_case=volume_case,
        lesion_profile=lesion_profile,
        out_path=mrk_path,
    )
    script_path = generate_slicer_loader_script(slicer_vol_path, mrk_path, export_dir / f"{case_id}_open_in_slicer.py")

    exe = slicer_exe or detect_slicer_executable()
    if not exe:
        return {
            "launched": False,
            "slicer_installed": False,
            "volume_path": str(slicer_vol_path),
            "mrk_json_path": str(mrk_path),
            "loader_script_path": str(script_path),
            "message": "未检测到本机安装的 3D Slicer，已生成标准 .nrrd 体数据与 .mrk.json 病灶框文件，安装 3D Slicer 后直接拖入或配置 SLICER_EXE 环境变量即可一键联动打开。",
        }

    subprocess.Popen([exe, "--python-script", str(script_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {
        "launched": True,
        "slicer_installed": True,
        "slicer_exe": exe,
        "volume_path": str(slicer_vol_path),
        "mrk_json_path": str(mrk_path),
        "loader_script_path": str(script_path),
        "message": "已拉起本地 3D Slicer 并自动加载病例影像与病灶 3D ROI 定位框。",
    }
