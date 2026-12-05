import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.adapters import DetectorAdapter, SegmentationAdapter, get_all_adapter_statuses
from med_harness.core.task_state import TaskStateMachine
from med_harness.evidence import EvidenceManager, ViewRegistry


class TestNextPhaseP0P1(unittest.TestCase):
    def test_p02_detector_adapter_explicit_heuristic_only_fallback(self) -> None:
        det = DetectorAdapter()
        hc = det.health_check()
        self.assertTrue(hc["ok"])
        self.assertFalse(hc["ai_model_ready"])
        self.assertEqual(hc["mode"], "heuristic_only")

        vol = np.full((16, 64, 64), -800.0, dtype=np.float32)
        vol[6:11, 24:36, 24:36] = 50.0
        out = det.predict({"case_id": "CT_DET_01", "volume": vol, "top_k": 2})
        self.assertEqual(out["mode"], "heuristic_only")
        self.assertFalse(out["is_ai_model"])
        self.assertTrue(len(out["warning"]) > 0)
        self.assertGreaterEqual(len(out["candidates"]), 1)
        # 启发式初筛绝不伪造模型概率置信度或 verified=True
        for c in out["candidates"]:
            self.assertEqual(c["source"], "heuristic_candidate")
            self.assertIsNone(c["score"])
            self.assertFalse(c["verified"])

    def test_p03_3d_volume_segmentation_mask_and_physical_volume(self) -> None:
        # 构造已知真值三维球体：半径 6px，体素 1x1x1 mm -> 理论体积约 905 mm^3
        vol = np.full((32, 64, 64), -800.0, dtype=np.float32)
        zz, yy, xx = np.ogrid[:32, :64, :64]
        sphere = (zz - 16) ** 2 + (yy - 32) ** 2 + (xx - 32) ** 2 <= 6 ** 2
        vol[sphere] = 40.0

        with tempfile.TemporaryDirectory() as td:
            mask_file = Path(td) / "lesion_mask.npz"
            seg_adapter = SegmentationAdapter()
            mask, res = seg_adapter.segment_volume_3d(
                volume_zyx=vol,
                spacing_zyx_mm=(1.0, 1.0, 1.0),
                roi_bbox_voxel_xyz=[20, 20, 6, 44, 44, 26],
                origin_xyz=(-100.0, -100.0, 20.0),
                coordinate_system="RAS",
                source_volume_id="VOL_SPHERE",
                save_mask_path=mask_file,
            )
            self.assertEqual(mask.shape, vol.shape)
            self.assertEqual(res.mask_shape_zyx, [32, 64, 64])
            self.assertFalse(res.is_ai_model)
            self.assertEqual(res.backend, "morphology_fallback")
            self.assertGreater(res.volume_mm3, 850.0)
            self.assertLess(res.volume_mm3, 1000.0)
            self.assertGreater(res.surface_area_mm2, 300.0)
            self.assertGreaterEqual(res.max_diameter_mm, 12.0)
            self.assertTrue(mask_file.exists())

    def test_p04_and_p05_task_state_stop_reason_and_evidence_source_types(self) -> None:
        sm = TaskStateMachine(case_id="CT_FLOW", modality="ct_3d")
        sm.transition("INGEST")
        sm.transition("GLOBAL_VIEW")
        sm.transition("ROI_REVIEW")
        sm.transition("EVIDENCE_COMMIT")
        sm.finalize(succeeded=True, stop_reason="evidence_sufficient")
        snap = sm.snapshot()
        self.assertEqual(snap["stop_reason"], "evidence_sufficient")
        self.assertIn("ROI_REVIEW", snap["stage_timings_ms"])

        reg = ViewRegistry()
        v = reg.register("CT_FLOW", "ct_3d", "ct.nii.gz", "navigate_3d_volume", "axial_slice_16", (448, 448), (256, 256))
        mgr = EvidenceManager(reg)
        rec = mgr.commit(
            case_id="CT_FLOW",
            modality="ct_3d",
            modality_anchor="axial_slice_16",
            bbox_norm=[300, 300, 500, 500],
            finding="实性结节",
            source_view_id=v.view_id,
            evidence_source_type="model_prediction",
            model_id="ct_nodule_v1",
            model_version="1.2.0",
        )
        self.assertTrue(rec["verified"])
        self.assertEqual(rec["evidence_source_type"], "model_prediction")
        self.assertEqual(rec["model_id"], "ct_nodule_v1")
        self.assertIsNotNone(rec["created_at"])

        names = {a["name"] for a in get_all_adapter_statuses()}
        self.assertIn("DetectorAdapter", names)


if __name__ == "__main__":
    unittest.main()
