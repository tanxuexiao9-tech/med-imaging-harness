import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.evidence import EvidenceManager, ViewRegistry
from med_harness.spatial import VolumeGeometry


class TestEvidenceManager(unittest.TestCase):
    def test_commit_without_registered_view_is_source_missing(self) -> None:
        mgr = EvidenceManager()
        rec = mgr.commit(
            case_id="C1",
            modality="ct_3d",
            modality_anchor="axial_slice_20",
            bbox_norm=[400, 400, 600, 600],
            finding="可疑结节",
            source_view_id="VW-99",
        )
        self.assertFalse(rec["verified"])
        self.assertEqual(rec["verification_status"], "source_missing")

    def test_commit_with_real_view_populates_full_provenance(self) -> None:
        reg = ViewRegistry()
        geom = VolumeGeometry(shape=(48, 256, 256), spacing=(1.25, 0.8, 0.8), coordinate_system="RAS")
        v = reg.register(
            case_id="C1",
            modality="ct_3d",
            source_file="ct.nii.gz",
            source_tool="navigate_3d_volume",
            source_tool_call_id="call_1",
            anchor="axial_slice_28",
            image_size=(448, 448),
            orig_frame_size=(256, 256),
            slice_index=28,
            geometry=geom,
        )
        mgr = EvidenceManager(view_registry=reg)
        rec = mgr.commit(
            case_id="C1",
            modality="ct_3d",
            modality_anchor="axial_slice_28",
            bbox_norm=[560, 340, 720, 500],
            finding="右肺实性结节",
            source_view_id=v.view_id,
            source_tool_call_id="call_2",
        )
        self.assertTrue(rec["verified"])
        self.assertEqual(rec["verification_status"], "verified")
        self.assertEqual(rec["source_file"], "ct.nii.gz")
        self.assertEqual(rec["source_view_id"], "VW-01")
        self.assertEqual(rec["slice_index"], 28)
        self.assertIsNotNone(rec["physical_coordinate_mm"])


if __name__ == "__main__":
    unittest.main()
