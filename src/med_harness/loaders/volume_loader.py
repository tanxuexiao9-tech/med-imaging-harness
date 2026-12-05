import base64
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

WINDOW_PRESETS: Dict[str, Tuple[float, float]] = {
    "default": (400.0, 40.0),
    "lung": (1500.0, -600.0),
    "mediastinum": (350.0, 40.0),
    "bone": (1800.0, 400.0),
    "brain": (80.0, 40.0),
}


def encode_pil_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def apply_window(
    arr: np.ndarray,
    preset: str = "default",
    ww: Optional[float] = None,
    wl: Optional[float] = None,
) -> np.ndarray:
    if arr.dtype == np.uint8 and ww is None and wl is None:
        return arr
    def_ww, def_wl = WINDOW_PRESETS.get(preset, WINDOW_PRESETS["default"])
    use_ww = float(ww) if ww is not None and float(ww) > 1.0 else def_ww
    use_wl = float(wl) if wl is not None else def_wl
    ww, wl = use_ww, use_wl
    low = wl - ww / 2.0
    high = wl + ww / 2.0
    clipped = np.clip(arr.astype(np.float32), low, high)
    norm = (clipped - low) / max(high - low, 1e-5) * 255.0
    return norm.astype(np.uint8)


def _read_dicom_slice_hu(ds) -> np.ndarray:
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return arr * slope + intercept



def _read_nifti_pure_python(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float], np.ndarray]:
    """零依赖 NIfTI-1 (.nii / .nii.gz) 解析兜底，防止缺少 nibabel 时报错。"""
    import gzip
    import struct

    raw = gzip.open(path, "rb").read() if path.name.lower().endswith(".gz") else path.read_bytes()
    if len(raw) < 348:
        raise ValueError(f"Invalid NIfTI file (too small): {path}")

    endian = "<" if struct.unpack("<i", raw[0:4])[0] == 348 else ">"
    dims = struct.unpack(f"{endian}8h", raw[40:56])
    ndim = dims[0]
    nx, ny, nz = int(dims[1]), int(dims[2]), int(dims[3]) if ndim >= 3 else 1
    datatype = struct.unpack(f"{endian}h", raw[70:72])[0]
    pixdim = struct.unpack(f"{endian}8f", raw[76:108])
    vox_offset = int(struct.unpack(f"{endian}f", raw[108:112])[0]) or 352
    scl_slope, scl_inter = struct.unpack(f"{endian}2f", raw[112:120])

    dtype_map = {
        2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4",
    }
    if datatype not in dtype_map:
        raise ValueError(f"Unsupported NIfTI datatype code: {datatype}")
    np_dtype = np.dtype(endian + dtype_map[datatype])
    count = nx * ny * nz
    arr = np.frombuffer(raw, dtype=np_dtype, count=count, offset=vox_offset).reshape((nx, ny, nz), order="F")
    arr = arr.astype(np.float32)
    if scl_slope not in (0.0, 1.0) or scl_inter != 0.0:
        arr = arr * (scl_slope if scl_slope != 0.0 else 1.0) + scl_inter
    # Convert (X, Y, Z) -> (Z, Y, X)
    vol = np.transpose(arr, (2, 1, 0))
    spacing = (float(pixdim[3] or 1.0), float(pixdim[2] or 1.0), float(pixdim[1] or 1.0))
    sform_code = struct.unpack(f"{endian}h", raw[254:256])[0]
    affine = np.eye(4, dtype=np.float64)
    if sform_code > 0:
        srow_x = struct.unpack(f"{endian}4f", raw[280:296])
        srow_y = struct.unpack(f"{endian}4f", raw[296:312])
        srow_z = struct.unpack(f"{endian}4f", raw[312:328])
        affine[0, :] = srow_x
        affine[1, :] = srow_y
        affine[2, :] = srow_z
    else:
        affine[0, 0], affine[1, 1], affine[2, 2] = spacing[2], spacing[1], spacing[0]
    return vol, spacing, affine



def sort_dicom_slices_by_normal(datasets: List[object]) -> Tuple[List[object], Tuple[float, ...], Tuple[float, float, float], List[Dict[str, object]]]:
    """
    基于 ImageOrientationPatient (IOP) 与 ImagePositionPatient (IPP) 计算真实切片法向量并排序，
    同时检测物理间距异常（缺失切片），返回：(排序后数据集, 9元素方向矩阵, origin_xyz, 缺失切片报告)。
    """
    if not datasets:
        return [], (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), []

    first = datasets[0]
    iop = getattr(first, "ImageOrientationPatient", None)
    if iop is not None and len(iop) == 6:
        row = np.array([float(iop[0]), float(iop[1]), float(iop[2])], dtype=np.float64)
        col = np.array([float(iop[3]), float(iop[4]), float(iop[5])], dtype=np.float64)
        row /= max(float(np.linalg.norm(row)), 1e-9)
        col /= max(float(np.linalg.norm(col)), 1e-9)
        normal = np.cross(row, col)
        normal /= max(float(np.linalg.norm(normal)), 1e-9)
    else:
        row = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        col = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _proj(ds: object) -> float:
        ipp = getattr(ds, "ImagePositionPatient", None)
        if ipp is not None and len(ipp) == 3:
            vec = np.array([float(ipp[0]), float(ipp[1]), float(ipp[2])], dtype=np.float64)
            return float(np.dot(vec, normal))
        return float(getattr(ds, "InstanceNumber", 0))

    paired = sorted((( _proj(d), i, d) for i, d in enumerate(datasets)), key=lambda x: (x[0], x[1]))
    sorted_ds = [x[2] for x in paired]
    positions = [x[0] for x in paired]

    gaps: List[Dict[str, object]] = []
    if len(positions) >= 3:
        diffs = [round(positions[i + 1] - positions[i], 4) for i in range(len(positions) - 1)]
        pos_diffs = [d for d in diffs if d > 1e-4]
        if pos_diffs:
            med = float(np.median(pos_diffs))
            for idx, d in enumerate(diffs):
                if d > med * 1.5:
                    est_missing = max(1, int(round(d / med)) - 1)
                    gaps.append({
                        "between_slice_indices": [idx, idx + 1],
                        "gap_mm": round(d, 3),
                        "expected_spacing_mm": round(med, 3),
                        "estimated_missing_slices": est_missing,
                    })

    first_ipp = getattr(sorted_ds[0], "ImagePositionPatient", None)
    origin = (
        (float(first_ipp[0]), float(first_ipp[1]), float(first_ipp[2]))
        if (first_ipp is not None and len(first_ipp) == 3)
        else (0.0, 0.0, 0.0)
    )
    direction = (
        float(row[0]), float(col[0]), float(normal[0]),
        float(row[1]), float(col[1]), float(normal[1]),
        float(row[2]), float(col[2]), float(normal[2]),
    )
    return sorted_ds, direction, origin, gaps


class VolumeCase:
    """支持 .npz、NIfTI (.nii/.nii.gz)、单个 .dcm 文件以及 DICOM 序列文件夹。"""

    def __init__(self, path: Path):
        self.path = path
        self.dicom_metadata: Dict[str, object] = {}
        self.origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.direction: Tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        self.coordinate_system: str = 'LPS'
        self.affine: np.ndarray = np.eye(4, dtype=np.float64)
        self.source_format: str = 'unknown'

        if path.is_dir():
            self._load_dicom_series(path)
        elif path.suffix.lower() == ".dcm":
            self._load_single_dicom(path)
        elif path.suffix == ".npz":
            data = np.load(path)
            self.volume = data["volume"]  # (Z, Y, X)
            self.spacing = tuple(data["spacing"].tolist()) if "spacing" in data else (1.0, 1.0, 1.0)
            if "origin" in data:
                self.origin = tuple(float(x) for x in data["origin"].tolist()[:3])  # type: ignore[assignment]
            if "direction" in data:
                self.direction = tuple(float(x) for x in data["direction"].tolist()[:9])
            self.coordinate_system = str(data["coordinate_system"].item()) if "coordinate_system" in data else "LPS"
            self.source_format = "npz"
        elif path.name.lower().endswith(".nii") or path.name.lower().endswith(".nii.gz"):
            try:
                import nibabel as nib  # type: ignore

                nii = nib.load(str(path))
                arr = nii.get_fdata()
                if arr.ndim == 4:
                    arr = arr[..., 0]
                self.volume = np.transpose(arr, (2, 1, 0))
                zooms = nii.header.get_zooms()[:3]
                self.spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
                aff = np.asarray(nii.affine, dtype=np.float64)
            except ModuleNotFoundError:
                self.volume, self.spacing, aff = _read_nifti_pure_python(path)
            self.affine = aff
            self.origin = (float(aff[0, 3]), float(aff[1, 3]), float(aff[2, 3]))
            rot = aff[:3, :3].copy()
            for col_i in range(3):
                nrm = float(np.linalg.norm(rot[:, col_i]))
                if nrm > 1e-8:
                    rot[:, col_i] /= nrm
            self.direction = tuple(float(v) for v in rot.reshape(-1))
            self.coordinate_system = "RAS"
            self.source_format = "nifti"
        elif path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
            gray = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
            self.volume = gray[np.newaxis, ...]  # (1, H, W)
            self.spacing = (1.0, 1.0, 1.0)
        else:
            raise ValueError(f"Unsupported 3D volume format: {path}")

    def _load_single_dicom(self, path: Path) -> None:
        import pydicom  # type: ignore

        ds = pydicom.dcmread(str(path))
        arr = _read_dicom_slice_hu(ds)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        self.volume = arr
        px_sp = getattr(ds, "PixelSpacing", [1.0, 1.0])
        thk = float(getattr(ds, "SliceThickness", 1.0))
        self.spacing = (thk, float(px_sp[0]), float(px_sp[1]))
        self.dicom_metadata = {
            "Modality": str(getattr(ds, "Modality", "CT")),
            "SeriesDescription": str(getattr(ds, "SeriesDescription", "")),
        }

    def _load_dicom_series(self, folder: Path) -> None:
        import pydicom  # type: ignore

        dcm_files = sorted(folder.glob("*.dcm"))
        if not dcm_files:
            raise ValueError(f"No .dcm files found in directory: {folder}")

        raw_datasets = [pydicom.dcmread(str(f)) for f in dcm_files]
        series_groups: Dict[str, List[object]] = {}
        for ds in raw_datasets:
            suid = str(getattr(ds, "SeriesInstanceUID", "DEFAULT_SERIES"))
            series_groups.setdefault(suid, []).append(ds)
        primary_uid = max(series_groups.keys(), key=lambda k: len(series_groups[k]))
        datasets, direction, origin, missing_gaps = sort_dicom_slices_by_normal(series_groups[primary_uid])
        self.direction = direction
        self.origin = origin

        slices = [_read_dicom_slice_hu(d) for d in datasets]
        self.volume = np.stack(slices, axis=0)

        first = datasets[0]
        px_sp = getattr(first, "PixelSpacing", [1.0, 1.0])
        thk = float(getattr(first, "SliceThickness", 1.0))
        self.spacing = (thk, float(px_sp[0]), float(px_sp[1]))
        self.dicom_metadata = {
            "Modality": str(getattr(first, "Modality", "CT")),
            "SeriesDescription": str(getattr(first, "SeriesDescription", "")),
            "SeriesInstanceUID": primary_uid,
            "AllSeriesUIDs": list(series_groups.keys()),
            "NumSlices": len(datasets),
            "MissingSliceGaps": missing_gaps,
        }

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(int(x) for x in self.volume.shape)  # type: ignore

    def get_slice_2d(self, axis: str, idx: int, window_preset: str = "default", ww: Optional[float] = None, wl: Optional[float] = None) -> np.ndarray:
        z, y, x = self.volume.shape
        if axis == "axial":
            idx = max(0, min(idx, z - 1))
            raw = self.volume[idx, :, :]
        elif axis == "coronal":
            idx = max(0, min(idx, y - 1))
            raw = self.volume[:, idx, :]
        elif axis == "sagittal":
            idx = max(0, min(idx, x - 1))
            raw = self.volume[:, :, idx]
        else:
            raise ValueError(f"Invalid axis: {axis}")
        return apply_window(raw, window_preset, ww=ww, wl=wl)

    def render_contact_sheet(
        self,
        axis: str = "axial",
        slice_start: int = 0,
        slice_end: Optional[int] = None,
        window_preset: str = "default",
        out_size: int = 896,
        grid_n: int = 4,
    ) -> Tuple[Image.Image, List[int]]:
        dim_len = {"axial": self.volume.shape[0], "coronal": self.volume.shape[1], "sagittal": self.volume.shape[2]}[axis]
        if slice_end is None or slice_end >= dim_len:
            slice_end = dim_len - 1
        slice_start = max(0, min(slice_start, slice_end))

        total_slots = grid_n * grid_n
        indices = np.linspace(slice_start, slice_end, num=min(total_slots, slice_end - slice_start + 1), dtype=int).tolist()
        cell = out_size // grid_n
        canvas = Image.new("RGB", (out_size, out_size), (12, 14, 18))
        draw = ImageDraw.Draw(canvas)

        for slot, idx in enumerate(indices):
            r, c = divmod(slot, grid_n)
            sl = self.get_slice_2d(axis, idx, window_preset)
            pil_sl = Image.fromarray(sl).convert("RGB").resize((cell, cell), Image.Resampling.BILINEAR)
            x0, y0 = c * cell, r * cell
            canvas.paste(pil_sl, (x0, y0))
            draw.rectangle([x0 + 4, y0 + 4, x0 + 68, y0 + 24], fill=(0, 0, 0))
            draw.text((x0 + 8, y0 + 7), f"#{idx}", fill=(45, 212, 191))

        return canvas, indices

    def render_roi_crop(
        self,
        axis: str,
        slice_idx: int,
        roi_box: List[int],
        window_preset: str = "default",
        out_size: int = 448,
    ) -> Tuple[Image.Image, Dict[str, object]]:
        sl = self.get_slice_2d(axis, slice_idx, window_preset)
        h, w = sl.shape
        x1 = max(0, min(w - 1, int(roi_box[0] / 1000.0 * w)))
        y1 = max(0, min(h - 1, int(roi_box[1] / 1000.0 * h)))
        x2 = max(x1 + 1, min(w, int(roi_box[2] / 1000.0 * w)))
        y2 = max(y1 + 1, min(h, int(roi_box[3] / 1000.0 * h)))

        crop = sl[y1:y2, x1:x2]
        pil_crop = Image.fromarray(crop).convert("RGB").resize((out_size, out_size), Image.Resampling.BICUBIC)
        stats: Dict[str, object] = {
            "slice_idx": int(slice_idx),
            "pixel_bbox": [x1, y1, x2, y2],
            "mean_intensity": round(float(crop.mean()), 2),
            "max_intensity": round(float(crop.max()), 2),
            "area_px": int((x2 - x1) * (y2 - y1)),
        }
        return pil_crop, stats
