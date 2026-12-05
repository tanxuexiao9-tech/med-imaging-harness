import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.spatial import ROITransform, SpatialValidator, VolumeGeometry


class TestSpatialValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.val = SpatialValidator()
        self.geom = VolumeGeometry(shape=(48, 256, 256), spacing=(1.25, 0.8, 0.8), origin=(0.0, 0.0, 0.0), coordinate_system="LPS")

    def test_valid_global_bbox_maps_voxel_and_physical(self) -> None:
        res = self.val.validate_and_map(
            bbox_norm=[500, 300, 700, 500],
            orig_frame_size=(256, 256),
            geometry=self.geom,
            axis="axial",
            slice_index=24,
        )
        self.assertTrue(res.valid)
        self.assertEqual(res.status, "verified")
        self.assertIsNotNone(res.voxel_coordinate)
        self.assertIsNotNone(res.physical_coordinate_mm)
        self.assertEqual(res.coordinate_system, "LPS")

    def test_rejects_out_of_bounds_and_reversed_bbox(self) -> None:
        r1 = self.val.validate_and_map([800, 200, 400, 500], (256, 256))
        self.assertFalse(r1.valid)
        r2 = self.val.validate_and_map([-10, 200, 400, 500], (256, 256))
        self.assertFalse(r2.valid)
        r3 = self.val.validate_and_map([0, 0, 1000, 1000], (256, 256))
        self.assertFalse(r3.valid)

    def test_local_roi_maps_back_to_original(self) -> None:
        roi_tf = ROITransform(256, 256, 128, 64, 228, 164, 448, 448)
        res = self.val.validate_and_map(
            bbox_norm=[200, 200, 800, 800],
            orig_frame_size=(256, 256),
            roi_transform=roi_tf,
            coord_space="local",
        )
        self.assertTrue(res.valid)
        assert res.orig_pixel_bbox is not None
        self.assertEqual(res.orig_pixel_bbox, [148, 84, 208, 144])


if __name__ == "__main__":
    unittest.main()
