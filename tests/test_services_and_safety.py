import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.adapters import CTMRIAdapter, VLMAdapter
from med_harness.agent.llm_client import LLMResponse
from med_harness.core.harness import MedHarness
from med_harness.eval.generate_synthetic import generate_all_cases
from med_harness.eval.suite import run_evaluation_suite
from med_harness.services import (
    AsyncTaskQueue,
    LocalResultCache,
    cleanup_temp_uploads,
    mask_sensitive_text,
    validate_upload_file,
)
from med_harness.tools.sandbox import CaseSandbox


class _RepeatingToolModel:
    """模拟连续重复调用同一参数工具，验证重复调用缓存与连续无效调用安全停止机制。"""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, tools=None, on_reasoning=None):
        self.calls += 1
        if self.calls <= 4:
            return LLMResponse(
                content="",
                tool_calls=[{
                    "id": f"call_dup_{self.calls}",
                    "type": "function",
                    "function": {
                        "name": "navigate_3d_volume",
                        "arguments": json.dumps({"axis": "axial", "slice_index": 20, "window_preset": "lung"}),
                    },
                }],
            )
        return LLMResponse(
            content=json.dumps({
                "case_id": "CT_DUP",
                "modality": "ct_3d",
                "primary_diagnosis": "需要人工复核",
                "differential_diagnoses": [],
                "confidence": 0.3,
                "reasoning_summary": "重复调用触发停止。",
                "evidences": [],
            }, ensure_ascii=False),
            tool_calls=[],
        )


class TestServicesSafetyAndTaskSpec(unittest.TestCase):
    def test_async_task_queue_lifecycle_cancel_and_timeout(self) -> None:
        q = AsyncTaskQueue(max_workers=2)
        try:
            # 1. 正常完成
            r_ok = q.submit("unit_ok", lambda x: {"ans": x * 2}, 21, timeout_seconds=5.0, max_retries=0)
            for _ in range(40):
                st = q.get_status(r_ok.task_id)
                if st and st["status"] == "completed":
                    break
                time.sleep(0.02)
            st_ok = q.get_status(r_ok.task_id)
            assert st_ok is not None
            self.assertEqual(st_ok["status"], "completed")
            self.assertEqual(st_ok["result"], {"ans": 42})

            # 2. 超时触发 timeout 状态
            r_to = q.submit("unit_timeout", lambda: time.sleep(0.4), timeout_seconds=0.05, max_retries=0)
            for _ in range(40):
                st = q.get_status(r_to.task_id)
                if st and st["status"] == "timeout":
                    break
                time.sleep(0.02)
            st_to = q.get_status(r_to.task_id)
            assert st_to is not None
            self.assertEqual(st_to["status"], "timeout")

            # 3. 取消任务
            r_can = q.submit("unit_cancel", lambda: time.sleep(0.5), timeout_seconds=5.0, max_retries=0)
            cres = q.cancel(r_can.task_id)
            self.assertTrue(cres["cancelled"])
            self.assertEqual(cres["status"], "cancelled")
        finally:
            q.shutdown()

    def test_local_lru_cache(self) -> None:
        c = LocalResultCache(max_items=2, ttl_seconds=60.0)
        c.set("k1", 100)
        c.set("k2", 200)
        self.assertEqual(c.get("k1"), 100)
        c.set("k3", 300)  # 应淘汰最久未用的 k2
        self.assertIsNone(c.get("k2"))
        self.assertEqual(c.get("k3"), 300)

    def test_data_security_masking_upload_validation_and_cleanup(self) -> None:
        raw = "Authorization: Bearer abcdef123456 key=sk-secret999999"
        masked = mask_sensitive_text(raw)
        self.assertNotIn("abcdef123456", masked)
        self.assertNotIn("sk-secret999999", masked)

        validate_upload_file("ct_scan.nii.gz", 1024)
        with self.assertRaises(ValueError):
            validate_upload_file("malware.exe", 1024)
        with self.assertRaises(ValueError):
            validate_upload_file("huge.nii.gz", 1024, max_bytes=512)

        with tempfile.TemporaryDirectory() as td:
            up = Path(td)
            for i in range(4):
                d = up / f"case_{i}"
                d.mkdir()
                (d / "f.bin").write_bytes(b"12345")
            res = cleanup_temp_uploads(up, keep_recent=2)
            self.assertEqual(res["removed_dirs"], 2)
            self.assertEqual(res["freed_bytes"], 10)

    def test_exploration_duplicate_cache_and_stop_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "samples"
            generate_all_cases(d)
            manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            ct_item = next(s for s in manifest if s["modality"] == "ct_3d")
            sb = CaseSandbox(ct_item["case_id"], "ct_3d", d / ct_item["file_path"])

            model = _RepeatingToolModel()
            res = MedHarness(model_plugin=model, max_steps=8).run(sb)
            # 第 1 次真实调用 + 3 次连续重复命中缓存后应立即安全停止，不会跑满 8 步
            self.assertLessEqual(res.tool_calls_count, 4)

    def test_ground_truth_eval_mode_and_adapter_health(self) -> None:
        hc = VLMAdapter().health_check()
        self.assertTrue(hc["ok"])
        self.assertIn("name", CTMRIAdapter().get_metrics())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            generate_all_cases(root / "samples")
            rep = run_evaluation_suite(root / "samples" / "manifest.json", eval_mode="ground_truth", out_dir=root / "reports")
            self.assertEqual(rep["evaluation_mode"], "ground_truth")
            self.assertIn("mean_dice", rep["localization_metrics"])
            self.assertIn("mean_center_distance_norm", rep["localization_metrics"])


if __name__ == "__main__":
    unittest.main()
