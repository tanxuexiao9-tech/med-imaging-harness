import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def generate_ct_case(out_dir: Path) -> dict:
    vol = np.full((48, 256, 256), -750.0, dtype=np.float32)
    yy, xx = np.ogrid[:256, :256]
    body_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) <= 105**2
    vol[:, ~body_mask] = -1000.0
    med_mask = ((xx - 128) ** 2) / (26**2) + ((yy - 128) ** 2) / (34**2) <= 1.0
    vol[:, med_mask] = 40.0

    zz, y3, x3 = np.ogrid[:48, :256, :256]
    nodule = ((zz - 28) ** 2) / (5.0**2) + ((x3 - 164) ** 2 + (y3 - 108) ** 2) / (18.0**2) <= 1.0
    vol[nodule] = 45.0

    path = out_dir / "case_ct_nodule.npz"
    np.savez_compressed(path, volume=vol, spacing=np.array([1.25, 0.8, 0.8], dtype=np.float32))
    return {
        "case_id": "CASE_CT_001",
        "modality": "ct_3d",
        "file_path": str(path.name),
        "gt_diagnosis": "肺结节",
        "gt_bbox_norm": [570, 350, 710, 490],
        "naive_units": 48,
    }


def generate_mri_case(out_dir: Path) -> dict:
    # 36x256x256 simulated brain MRI (uint8 T2-FLAIR contrast)
    vol = np.zeros((36, 256, 256), dtype=np.uint8)
    yy, xx = np.ogrid[:256, :256]
    brain = ((xx - 128) ** 2) / (82**2) + ((yy - 128) ** 2) / (100**2) <= 1.0
    vol[:, brain] = 95
    zz, y3, x3 = np.ogrid[:36, :256, :256]
    edema = ((zz - 18) ** 2) / (5.0**2) + ((x3 - 156) ** 2 + (y3 - 96) ** 2) / (26.0**2) <= 1.0
    core = ((zz - 18) ** 2) / (3.5**2) + ((x3 - 156) ** 2 + (y3 - 96) ** 2) / (15.0**2) <= 1.0
    vol[edema] = 175
    vol[core] = 240

    path = out_dir / "case_mri_brain.npz"
    np.savez_compressed(path, volume=vol, spacing=np.array([2.0, 1.0, 1.0], dtype=np.float32))
    return {
        "case_id": "CASE_MRI_001",
        "modality": "mri_3d",
        "file_path": str(path.name),
        "gt_diagnosis": "占位性病变",
        "gt_bbox_norm": [505, 270, 715, 480],
        "naive_units": 36,
    }


def generate_ultrasound_case(out_dir: Path) -> dict:
    path = out_dir / "case_us_static.mp4"
    w, h, n_frames = 256, 256, 12
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    rng = np.random.default_rng(19)
    for t in range(n_frames):
        frame = rng.normal(95, 16, (h, w)).clip(0, 255).astype(np.uint8)
        cv2.ellipse(frame, (118, 132), (24, 30), 0, 0, 360, 28, -1)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return {
        "case_id": "CASE_US_001",
        "modality": "ultrasound",
        "file_path": str(path.name),
        "gt_diagnosis": "低回声结节",
        "gt_bbox_norm": [365, 395, 555, 635],
        "naive_units": n_frames,
    }


def generate_dynamic_video_case(out_dir: Path) -> dict:
    path = out_dir / "case_us_dynamic.mp4"
    w, h, n_frames = 256, 256, 40
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    rng = np.random.default_rng(42)
    for t in range(n_frames):
        frame = rng.normal(45, 10, (h, w)).clip(0, 255).astype(np.uint8)
        pulse = float(np.exp(-((t - 22) ** 2) / (2 * 4.0**2)))
        radius = int(16 + 14 * pulse)
        brightness = int(110 + 130 * pulse)
        cv2.circle(frame, (128, 128), radius, brightness, -1)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return {
        "case_id": "CASE_VID_001",
        "modality": "dynamic_video",
        "file_path": str(path.name),
        "gt_diagnosis": "占位性病变",
        "gt_bbox_norm": [380, 380, 620, 620],
        "naive_units": n_frames,
    }


def generate_wsi_case(out_dir: Path) -> dict:
    w, h = 2048, 2048
    img = Image.new("RGB", (w, h), (248, 248, 250))
    draw = ImageDraw.Draw(img)
    draw.ellipse([300, 300, 1750, 1750], fill=(232, 188, 212))
    rng = np.random.default_rng(7)
    for _ in range(1800):
        cx = int(rng.integers(380, 1660))
        cy = int(rng.integers(380, 1660))
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(120, 65, 130))

    ax, ay = int(0.68 * w), int(0.35 * h)
    draw.ellipse([ax - 160, ay - 160, ax + 160, ay + 160], fill=(195, 130, 180))
    for _ in range(650):
        cx = int(rng.normal(ax, 55))
        cy = int(rng.normal(ay, 55))
        draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(65, 18, 95))

    path = out_dir / "case_wsi_pathology.tif"
    img.save(path, format="TIFF")
    return {
        "case_id": "CASE_WSI_001",
        "modality": "wsi_pathology",
        "file_path": str(path.name),
        "gt_diagnosis": "异常增生",
        "gt_bbox_norm": [590, 260, 770, 440],
        "naive_units": 32,
    }


def generate_all_cases(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = [
        generate_ct_case(out_dir),
        generate_mri_case(out_dir),
        generate_ultrasound_case(out_dir),
        generate_dynamic_video_case(out_dir),
        generate_wsi_case(out_dir),
    ]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent.parent.parent / "data" / "samples"
    manifest = generate_all_cases(out_dir)
    print(f"Generated {len(manifest)} 5-modality sample cases in {out_dir}")


if __name__ == "__main__":
    main()
