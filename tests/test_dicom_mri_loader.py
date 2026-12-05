import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.loaders.mri_series_loader import MultiSequenceMRICase, infer_mri_sequence_name
from med_harness.loaders.volume_loader import sort_dicom_slices_by_normal


class TestDicomAndMultiSequenceMRI(unittest.TestCase):
    def test_dicom_normal_sorting_and_missing_slice_detection(self) -> None:
        # 构造斜切/乱序 DICOM 切片，并在第 2 与第 3 层之间制造 1 层缺失（正常 2.0mm，缺失处 4.0mm）
        iop = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        raw_slices = [
            SimpleNamespace(ImageOrientationPatient=iop, ImagePositionPatient=[0.0, 0.0, 8.0], InstanceNumber=5),
            SimpleNamespace(ImageOrientationPatient=iop, ImagePositionPatient=[0.0, 0.0, 0.0], InstanceNumber=1),
            SimpleNamespace(ImageOrientationPatient=iop, ImagePositionPatient=[0.0, 0.0, 6.0], InstanceNumber=4),
            SimpleNamespace(ImageOrientationPatient=iop, ImagePositionPatient=[0.0, 0.0, 2.0], InstanceNumber=2),
        ]
        sorted_ds, direction, origin, gaps = sort_dicom_slices_by_normal(raw_slices)
        z_order = [d.ImagePositionPatient[2] for d in sorted_ds]
        self.assertEqual(z_order, [0.0, 2.0, 6.0, 8.0])
        self.assertEqual(origin, (0.0, 0.0, 0.0))
        self.assertEqual(len(direction), 9)
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0]["between_slice_indices"], [1, 2])
        self.assertEqual(gaps[0]["estimated_missing_slices"], 1)

    def test_mri_multi_sequence_loader_and_panel_render(self) -> None:
        self.assertEqual(infer_mri_sequence_name("brain_T1CE_ax.nii.gz"), "T1CE")
        self.assertEqual(infer_mri_sequence_name("patient01_FLAIR.npz"), "FLAIR")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            np.savez_compressed(root / "brain_T1.npz", volume=np.full((16, 64, 64), 100.0, dtype=np.float32), spacing=np.array([2.0, 1.0, 1.0]))
            np.savez_compressed(root / "brain_T2.npz", volume=np.full((16, 64, 64), 220.0, dtype=np.float32), spacing=np.array([2.0, 1.0, 1.0]))
            np.savez_compressed(root / "brain_FLAIR.npz", volume=np.full((24, 64, 64), 180.0, dtype=np.float32), spacing=np.array([1.5, 1.0, 1.0]))

            mri = MultiSequenceMRICase(root)
            self.assertEqual(set(mri.sequence_names), {"T1", "T2", "FLAIR"})
            align = mri.check_spatial_alignment()
            self.assertEqual(align["sequence_count"], 3)
            self.assertFalse(align["geometry_aligned"])

            panel, slice_map = mri.render_multi_sequence_panel(slice_ratio=0.5, cell_size=128)
            self.assertEqual(panel.size, (384, 128))
            self.assertEqual(slice_map["T1"], 8)
            self.assertEqual(slice_map["FLAIR"], 12)


if __name__ == "__main__":
    unittest.main()
