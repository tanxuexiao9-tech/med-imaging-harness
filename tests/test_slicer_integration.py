import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from med_harness.eval.benchmark_runner import compute_iou
from med_harness.eval.generate_synthetic import generate_all_cases
from med_harness.integrations import (
    build_manifest_entry_from_slicer,
    export_evidences_to_slicer_mrk_json,
    export_volume_to_nrrd,
    import_slicer_mrk_json,
    launch_in_slicer,
)
from med_harness.loaders.volume_loader import VolumeCase
from med_harness.web_server import create_studio_server


class TestSlicerIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self._tmp.name)
        self.samples_dir = self.work_dir / "samples"
        self.manifest = generate_all_cases(self.samples_dir)
        self.ct_item = next(x for x in self.manifest if x["modality"] == "ct_3d")
        self.ct_path = self.samples_dir / self.ct_item["file_path"]
        self.vc = VolumeCase(self.ct_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mrk_json_export_import_roundtrip_and_nrrd(self) -> None:
        ev = {
            "evidence_id": "EV-01",
            "modality_anchor": "axial_slice_28",
            "slice_index": 28,
            "bbox_norm": [560, 340, 720, 500],
            "anatomical_location": "右肺上叶",
            "max_diameter_mm": 18.0,
            "finding": "实性高密度结节，边缘尚清",
        }
        profile = {
            "lesion_nature": "实性结节",
            "density_level": "高密度",
            "size_summary": "18.0 mm",
            "margin_smoothness": "边缘较光滑",
            "biological_activity": "中-高潜在风险",
        }
        out_mrk = self.work_dir / "ct_lesion.mrk.json"
        doc = export_evidences_to_slicer_mrk_json([ev], volume_case=self.vc, lesion_profile=profile, out_path=out_mrk)
        self.assertTrue(out_mrk.exists())
        self.assertEqual(doc["markups"][0]["type"], "ROI")
        self.assertEqual(doc["markups"][0]["coordinateSystem"], "LPS")
        self.assertIn("实性结节", doc["markups"][0]["controlPoints"][0]["description"])

        imported = import_slicer_mrk_json(out_mrk, self.vc)
        self.assertEqual(len(imported), 1)
        self.assertEqual(imported[0]["slice_index"], 28)
        iou = compute_iou(imported[0]["gt_bbox_norm"], ev["bbox_norm"])
        self.assertGreaterEqual(iou, 0.95)

        entry = build_manifest_entry_from_slicer(
            case_id="REAL_CT_01",
            modality="ct_3d",
            file_path=self.ct_path,
            mrk_source=out_mrk,
            gt_diagnosis="右肺实性结节",
        )
        self.assertEqual(entry["gt_slice_index"], 28)
        self.assertEqual(entry["source"], "3d_slicer_mrk_json")

        # 验证零依赖 NRRD 导出
        nrrd_path = export_volume_to_nrrd(self.vc, self.work_dir / "ct.nrrd")
        raw = nrrd_path.read_bytes()
        self.assertTrue(raw.startswith(b"NRRD0004\n"))
        self.assertIn(b"encoding: raw", raw[:400])

        # 验证未安装 Slicer 时 launch_in_slicer 优雅返回导出路径而非报错
        launch_res = launch_in_slicer(
            self.vc,
            [ev],
            export_dir=self.work_dir / "slicer_export",
            case_id="CASE_CT_001",
            lesion_profile=profile,
            slicer_exe=None,
        )
        self.assertTrue(Path(launch_res["volume_path"]).exists())
        self.assertTrue(Path(launch_res["mrk_json_path"]).exists())
        self.assertTrue(Path(launch_res["loader_script_path"]).exists())

    def test_slicer_web_api_endpoints(self) -> None:
        server = create_studio_server(host="127.0.0.1", port=0, work_dir=self.work_dir)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/slicer/status", timeout=10) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertIn("installed", st)

            req_exp = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/slicer/export-roi",
                data=json.dumps(
                    {
                        "sample_id": "CASE_CT_001",
                        "evidences": [{"evidence_id": "EV-01", "slice_index": 28, "bbox_norm": [560, 340, 720, 500], "finding": "肺结节"}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_exp, timeout=15) as r:
                exp_data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(exp_data["status"], "ok")
                self.assertTrue(Path(exp_data["mrk_json_path"]).exists())

            req_imp = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/slicer/import-roi",
                data=json.dumps(
                    {
                        "sample_id": "CASE_CT_001",
                        "mrk_json": exp_data["mrk_json"],
                        "gt_diagnosis": "肺实性结节",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_imp, timeout=15) as r:
                imp_data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(imp_data["status"], "ok")
                self.assertEqual(imp_data["rois"][0]["slice_index"], 28)
                self.assertEqual(imp_data["manifest_entry"]["gt_diagnosis"], "肺实性结节")
        finally:
            server.shutdown()
            server.server_close()


    def test_native_mpr_triplanar_endpoint_and_hu_probe(self) -> None:
        server = create_studio_server(host="127.0.0.1", port=0, work_dir=self.work_dir)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/volume-mpr",
                data=json.dumps({"sample_id": "CASE_CT_001", "ix": 160, "iy": 100, "iz": 28, "window_preset": "lung"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.loads(r.read().decode("utf-8"))
                self.assertEqual(d["voxel_xyz"], [160, 100, 28])
                self.assertEqual(len(d["physical_mm"]), 3)
                self.assertIsInstance(d["hu_value"], float)
                self.assertTrue(len(d["axial_b64"]) > 200)
                self.assertTrue(len(d["coronal_b64"]) > 200)
                self.assertTrue(len(d["sagittal_b64"]) > 200)
        finally:
            server.shutdown()
            server.server_close()

if __name__ == "__main__":
    unittest.main()
