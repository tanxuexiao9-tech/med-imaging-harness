import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.evidence import EvidenceGuard, EvidenceManager, ViewRegistry


class TestEvidenceGuard(unittest.TestCase):
    def test_no_committed_evidence_returns_insufficient_evidence_and_never_fabricates(self) -> None:
        mgr = EvidenceManager()
        guard = EvidenceGuard()
        parsed = {"evidences": [{"evidence_id": "EV-01", "bbox_norm": [250, 250, 750, 750], "finding": "编造"}]}
        res = guard.validate_report_evidences(parsed, mgr)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "insufficient_evidence")
        self.assertEqual(parsed["evidences"], [])
        self.assertEqual(parsed["verification_status"], "insufficient_evidence")

    def test_invalid_evidence_id_is_rejected(self) -> None:
        reg = ViewRegistry()
        v = reg.register("C1", "ct_3d", "ct.nii.gz", "navigate_3d_volume", "axial_slice_28", (448, 448), (256, 256))
        mgr = EvidenceManager(reg)
        mgr.commit("C1", "ct_3d", "axial_slice_28", [500, 300, 700, 500], "结节", source_view_id=v.view_id)

        parsed = {"evidences": [{"evidence_id": "EV-999", "bbox_norm": [500, 300, 700, 500], "finding": "假ID"}]}
        res = EvidenceGuard().validate_report_evidences(parsed, mgr)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "invalid_reference")
        self.assertIn("EV-999", res.rejected_evidence_ids)

    def test_coordinate_tampering_restores_original_and_flags_mismatch(self) -> None:
        reg = ViewRegistry()
        v = reg.register("C1", "ct_3d", "ct.nii.gz", "navigate_3d_volume", "axial_slice_28", (448, 448), (256, 256))
        mgr = EvidenceManager(reg)
        mgr.commit("C1", "ct_3d", "axial_slice_28", [560, 340, 720, 500], "实性结节", source_view_id=v.view_id)

        parsed = {"evidences": [{"evidence_id": "EV-01", "bbox_norm": [100, 100, 200, 200], "finding": "篡改坐标"}]}
        res = EvidenceGuard().validate_report_evidences(parsed, mgr)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "coordinate_mismatch")
        self.assertEqual(parsed["evidences"][0]["bbox_norm"], [560, 340, 720, 500])


if __name__ == "__main__":
    unittest.main()
