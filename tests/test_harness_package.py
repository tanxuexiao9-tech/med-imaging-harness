import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.adapters import CTMRIAdapter, DynamicImagingAdapter, WSIAdapter, get_all_adapter_statuses
from med_harness.agent.llm_client import MockVLMClient
from med_harness.agent.trajectory_logger import JSONLTrajectoryLogger
from med_harness.cli import cmd_bench, cmd_doctor
from med_harness.core.harness import AntiHallucinationGuardPlugin, MedHarness
from med_harness.eval.generate_synthetic import generate_all_cases, generate_ct_case
from med_harness.eval.suite import run_evaluation_suite
from med_harness.tools.sandbox import CaseSandbox


class TestMedHarnessV4(unittest.TestCase):
    def test_phase1_rejects_unverified_coords_without_real_view(self) -> None:
        """阶段一硬铁律：严禁没有真实视图来源的坐标被标记为 verified=True。"""
        tmp = Path(tempfile.mkdtemp(prefix="p1_test_"))
        ct_item = generate_ct_case(tmp)
        sb = CaseSandbox("CASE_CT_001", "ct_3d", tmp / ct_item["file_path"])
        # 尚未调用任何浏览工具（ViewRegistry 为空）就提交坐标 -> 必须 verified=False
        res = sb.execute(
            "commit_evidence_and_measure",
            {"case_id": "CASE_CT_001", "modality_anchor": "axial_slice_28", "bbox_norm": [560, 340, 720, 500], "finding": "结节"},
        )
        self.assertFalse(res.text_payload["verified"])
        self.assertEqual(res.text_payload["status"], "unverified_rejected")

        # 伪造不存在的 source_view_id="VW-99" -> 也必须 verified=False
        sb.build_initial_overview()
        res_fake = sb.execute(
            "commit_evidence_and_measure",
            {"case_id": "CASE_CT_001", "source_view_id": "VW-99", "modality_anchor": "fake", "bbox_norm": [560, 340, 720, 500], "finding": "伪造"},
        )
        self.assertFalse(res_fake.text_payload["verified"])

        # 真实浏览后使用合法 view_id -> verified=True 且带原图像素与物理 mm
        roi_res = sb.execute(
            "navigate_3d_volume",
            {"case_id": "CASE_CT_001", "axis": "axial", "slice_start": 24, "slice_end": 32, "window_preset": "lung", "roi_box": [540, 320, 740, 520]},
        )
        res_ok = sb.execute(
            "commit_evidence_and_measure",
            {"case_id": "CASE_CT_001", "source_view_id": roi_res.view_id, "modality_anchor": "axial_slice_28", "bbox_norm": [560, 340, 720, 500], "finding": "实性结节"},
        )
        self.assertTrue(res_ok.text_payload["verified"])
        self.assertEqual(res_ok.text_payload["source_view_id"], roi_res.view_id)
        self.assertEqual(len(res_ok.text_payload["orig_pixel_bbox"]), 4)
        self.assertIsNotNone(res_ok.text_payload["physical_coordinate_mm"])

    def test_phase2_independent_modality_adapters(self) -> None:
        """阶段二：验证 CT/MRI、WSI 与动态影像独立 Adapter（含分段读取与运动校正）。"""
        tmp = Path(tempfile.mkdtemp(prefix="p2_test_"))
        manifest = generate_all_cases(tmp)
        statuses = get_all_adapter_statuses()
        self.assertGreaterEqual(len(statuses), 5)

        ct_a = CTMRIAdapter()
        seg = ct_a.segment_anatomy(tmp / manifest[0]["file_path"])
        self.assertIn("engine", seg)

        wsi_a = WSIAdapter()
        w_info = wsi_a.load(tmp / manifest[4]["file_path"])
        self.assertIn("wsi_case", w_info)

        dyn_a = DynamicImagingAdapter()
        frames, phases = dyn_a.read_segment(tmp / manifest[3]["file_path"], frame_start=10, frame_end=28, motion_correct=True)
        self.assertGreater(len(frames), 10)
        self.assertTrue(phases["motion_corrected"])
        self.assertIn("wash_in_delta", phases)

    def test_phase3_separated_eval_suite_and_review_queue(self) -> None:
        """阶段三：Mock Demo 与真实模型评测分离、四维独立指标与专家复核队列。"""
        tmp = Path(tempfile.mkdtemp(prefix="p3_test_"))
        generate_all_cases(tmp / "data")
        # real_eval 不传真实 api_config 必须报错拒绝混用 Mock
        with self.assertRaises(ValueError):
            run_evaluation_suite(tmp / "data" / "manifest.json", eval_mode="real_eval", out_dir=tmp / "reports")

        report = run_evaluation_suite(tmp / "data" / "manifest.json", eval_mode="mock_demo", out_dir=tmp / "reports")
        self.assertTrue(report["is_mock_demo"])
        self.assertEqual(report["diagnostic_metrics"]["accuracy"], 1.0)
        self.assertGreater(report["localization_metrics"]["mean_iou"], 0.75)
        self.assertEqual(report["evidence_grounding_metrics"]["verified_evidence_rate"], 1.0)
        self.assertTrue((tmp / "reports" / "mock_demo" / "eval_report.json").exists())
        self.assertTrue((tmp / "reports" / "mock_demo" / "error_review_queue.json").exists())

    def test_guard_plugin_downgrades_uncommitted_evidences(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="p1_guard_"))
        ct_item = generate_ct_case(tmp)
        sb = CaseSandbox("CASE_CT_001", "ct_3d", tmp / ct_item["file_path"])
        fake = {"evidences": [{"evidence_id": "EV-99", "verified": True, "modality_anchor": "fake", "bbox_norm": [10, 10, 50, 50], "finding": "幻觉"}]}
        self.assertTrue(AntiHallucinationGuardPlugin().verify_and_fix(fake, sb))
        self.assertEqual(fake["evidences"], [])
        self.assertEqual(fake["verification_status"], "insufficient_evidence")

    def test_doctor_and_cli_bench(self) -> None:
        self.assertEqual(cmd_doctor(), 0)
        tmp = Path(tempfile.mkdtemp(prefix="cli_test_"))
        self.assertEqual(cmd_bench(tmp, mock=True), 0)


if __name__ == "__main__":
    unittest.main()
