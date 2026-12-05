import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from med_harness.adapters.medsam2_adapter import MedSAM2Adapter, render_mask_overlay_b64
from med_harness.eval.generate_synthetic import generate_all_cases
from med_harness.loaders.volume_loader import VolumeCase
from med_harness.web_server import create_studio_server


class _FakeSAM2Predictor:
    """模拟真实 MedSAM2 SAM2ImagePredictor，用于无 GPU 环境下验证 is_ai_model=True 真实推理路径。"""

    def __init__(self) -> None:
        self._shape = (64, 64)

    def set_image(self, rgb: np.ndarray) -> None:
        self._shape = rgb.shape[:2]

    def predict(self, box: np.ndarray, multimask_output: bool = False):
        h, w = self._shape
        x1, y1, x2, y2 = [int(v) for v in box]
        mask = np.zeros((h, w), dtype=bool)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rx, ry = max(2.0, (x2 - x1) * 0.4), max(2.0, (y2 - y1) * 0.4)
        yy, xx = np.ogrid[:h, :w]
        mask[((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0] = True
        return np.expand_dims(mask, axis=0), np.array([0.94], dtype=np.float32), None


class TestMedSAM2Adapter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self._tmp.name)
        self.samples_dir = self.work_dir / "samples"
        self.manifest = generate_all_cases(self.samples_dir)
        self.ct_item = next(x for x in self.manifest if x["modality"] == "ct_3d")
        self.vc = VolumeCase(self.samples_dir / self.ct_item["file_path"])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_medsam2_real_predictor_3d_propagation_path(self) -> None:
        adapter = MedSAM2Adapter(predictor_override=_FakeSAM2Predictor())
        self.assertTrue(adapter.is_available)
        nz, ny, nx = self.vc.shape
        bbox_px = [int(0.56 * nx), int(0.34 * ny), int(0.72 * nx), int(0.50 * ny)]

        mask_3d, seg_res, extra = adapter.segment_3d_volume_with_box(
            volume_zyx=self.vc.volume,
            spacing_zyx_mm=self.vc.spacing,
            bbox_px=bbox_px,
            anchor_slice_z=28,
            window_preset="lung",
            is_hu=True,
        )
        self.assertTrue(seg_res.is_ai_model)
        self.assertEqual(seg_res.model_id, "MedSAM2")
        self.assertGreater(seg_res.voxel_count, 50)
        self.assertGreater(seg_res.volume_mm3, 0.0)
        self.assertGreater(extra["max_diameter_mm"], 0.0)
        self.assertEqual(mask_3d.shape, self.vc.shape)

        sl_u8 = self.vc.get_slice_2d("axial", 28, "lung")
        b64 = render_mask_overlay_b64(sl_u8, mask_3d[28], bbox_px=bbox_px)
        self.assertTrue(len(b64) > 500)

    def test_medsam2_offline_fallback_and_web_endpoints(self) -> None:
        adapter = MedSAM2Adapter(checkpoint_path=self.work_dir / "nonexistent.pt")
        self.assertFalse(adapter.is_available)
        nz, ny, nx = self.vc.shape
        bbox_px = [int(0.56 * nx), int(0.34 * ny), int(0.72 * nx), int(0.50 * ny)]
        mask_3d, seg_res, extra = adapter.segment_3d_volume_with_box(
            volume_zyx=self.vc.volume,
            spacing_zyx_mm=self.vc.spacing,
            bbox_px=bbox_px,
            anchor_slice_z=28,
            is_hu=True,
        )
        self.assertFalse(seg_res.is_ai_model)
        self.assertGreater(seg_res.voxel_count, 0)
        self.assertIsNotNone(extra["refined_bbox_norm"])

        server = create_studio_server(host="127.0.0.1", port=0, work_dir=self.work_dir)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/medsam2/status", timeout=10) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st["status"], "ok")
                self.assertIn("install_hint", st)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/medsam2/segment",
                data=json.dumps({"sample_id": "CASE_CT_001", "bbox_norm": [560, 340, 720, 500], "slice_index": 28}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                res = json.loads(r.read().decode("utf-8"))
                self.assertEqual(res["status"], "ok")
                self.assertGreater(res["segmentation"]["voxel_count"], 0)
                self.assertTrue(len(res["mask_overlay_b64"]) > 500)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
