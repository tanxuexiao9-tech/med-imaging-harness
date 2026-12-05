import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.spatial import CoordinateTransformer, ROITransform, VolumeGeometry


class TestSpatialTransform(unittest.TestCase):
    def setUp(self) -> None:
        self.tf = CoordinateTransformer()
        # Non-trivial oblique/rotated direction + anisotropic spacing + offset origin
        self.geom = VolumeGeometry(
            shape=(48, 256, 256),
            spacing=(1.25, 0.75, 0.75),
            origin=(-120.5, -95.25, 42.0),
            direction=(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            coordinate_system="LPS",
        )

    def test_voxel_physical_roundtrip_error_under_1e4_mm(self) -> None:
        vox_in = (123.4, 88.2, 27.6)
        phys = self.tf.voxel_to_physical(vox_in, self.geom)
        vox_out = self.tf.physical_to_voxel(phys, self.geom)
        phys_back = self.tf.voxel_to_physical(vox_out, self.geom)
        for a, b in zip(phys, phys_back):
            self.assertLess(abs(a - b), 1e-4)
        self.assertGreaterEqual(len(self.tf.history), 3)

    def test_lps_ras_roundtrip(self) -> None:
        lps = (-32.5, 48.125, 110.0)
        ras = self.tf.lps_to_ras(lps)
        self.assertEqual(ras, (32.5, -48.125, 110.0))
        self.assertEqual(self.tf.ras_to_lps(ras), lps)

    def test_roi_to_original_and_back(self) -> None:
        roi_tf = ROITransform(orig_width=512, orig_height=512, crop_x1=100, crop_y1=120, crop_x2=300, crop_y2=320, roi_width=448, roi_height=448)
        orig_pt = self.tf.roi_to_original((224.0, 224.0), roi_tf)
        self.assertAlmostEqual(orig_pt[0], 200.0, places=5)
        self.assertAlmostEqual(orig_pt[1], 220.0, places=5)
        back_pt = self.tf.original_to_roi(orig_pt, roi_tf)
        self.assertAlmostEqual(back_pt[0], 224.0, places=5)
        self.assertAlmostEqual(back_pt[1], 224.0, places=5)

    def test_out_of_bounds_raises_instead_of_clipping(self) -> None:
        with self.assertRaises(ValueError):
            self.tf.voxel_to_physical((300.0, 10.0, 10.0), self.geom)
        with self.assertRaises(ValueError):
            self.tf.slice_2d_to_voxel("axial", 60, 100.0, 100.0, self.geom)


if __name__ == "__main__":
    unittest.main()
