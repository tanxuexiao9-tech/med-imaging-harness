#!/usr/bin/env python3
"""
一键扫描 data/real_benchmark/ 下的真实脱敏病例文件，自动校验几何元数据并生成标准 manifest.json 框架。
用法：python benchmarks/build_real_manifest.py --dir data/real_benchmark
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from med_harness.loaders.auto_triage import auto_triage_file
from med_harness.loaders.volume_loader import VolumeCase


def build_manifest(data_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    idx = 0
    for p in sorted(data_dir.rglob("*")):
        if p.name.startswith(".") or p.name in ("README.md", "manifest.json"):
            continue
        if p.is_file() and (p.name.lower().endswith(".nii.gz") or p.suffix.lower() in (".nii", ".npz", ".mp4", ".avi", ".tif", ".tiff", ".svs")):
            idx += 1
            mod, cat, _ = auto_triage_file(p)
            rel = p.relative_to(data_dir).as_posix()
            geom_info: Dict[str, Any] = {}
            if mod in ("ct_3d", "mri_3d"):
                try:
                    vc = VolumeCase(p)
                    geom_info = {
                        "shape_zyx": list(vc.shape),
                        "spacing_zyx_mm": [round(float(v), 3) for v in vc.spacing],
                        "origin_xyz": [round(float(v), 3) for v in vc.origin],
                        "coordinate_system": vc.coordinate_system,
                    }
                except Exception as e:
                    geom_info = {"geometry_warning": str(e)}

            records.append({
                "case_id": f"REAL_{mod.upper()}_{idx:03d}",
                "patient_uid": f"ANON_PT_{idx:03d}",
                "modality": mod,
                "file_path": rel,
                "auto_triage_category": cat,
                "geometry_check": geom_info,
                "gt_diagnosis": "请填写专家确诊结论",
                "gt_bbox_norm": None,
                "gt_slice_index": None,
                "naive_units": 48,
                "license": "de-identified-research",
            })
    out = data_dir / "manifest.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("data/real_benchmark"))
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    recs = build_manifest(args.dir)
    print(f"Generated {len(recs)} real case entries at {args.dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
