import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.agent.llm_client import LLMResponse
from med_harness.core.harness import MedHarness
from med_harness.core.task_state import TaskStateMachine, TokenAccounting
from med_harness.eval.generate_synthetic import generate_all_cases
from med_harness.tools.sandbox import CaseSandbox


class _FaultyThenRecoverModel:
    """模拟第 1 步传入非法工具参数触发异常，第 2 步正常输出最终报告，验证错误恢复机制。"""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, tools=None, on_reasoning=None):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content="",
                tool_calls=[{
                    "id": "call_bad_1",
                    "type": "function",
                    "function": {"name": "navigate_3d_volume", "arguments": json.dumps({"axis": "invalid_axis_xyz", "slice_index": 10})},
                }],
                prompt_tokens=120,
                completion_tokens=30,
            )
        return LLMResponse(
            content=json.dumps({
                "case_id": "CT_REC",
                "modality": "ct_3d",
                "primary_diagnosis": "需要进一步人工核验",
                "differential_diagnoses": ["良性结节"],
                "confidence": 0.4,
                "reasoning_summary": "首步参数异常后已恢复完成流程。",
                "evidences": [],
            }, ensure_ascii=False),
            tool_calls=[],
            prompt_tokens=150,
            completion_tokens=45,
        )


class TestTaskStateAndRecovery(unittest.TestCase):
    def test_token_accounting_separates_real_and_estimated(self) -> None:
        ta = TokenAccounting()
        ta.record_usage(100, 40, from_api_usage=True, is_mock=False)
        ta.record_usage(80, 20, from_api_usage=False, is_mock=False)
        d = ta.to_dict()
        self.assertEqual(d["token_source"], "api_usage")
        self.assertEqual(d["api_total_tokens"], 140)
        self.assertEqual(d["estimated_prompt_tokens"], 80)
        self.assertEqual(d["api_calls"], 2)

    def test_task_state_machine_and_tool_error_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "samples"
            generate_all_cases(d)
            manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            ct_item = next(s for s in manifest if s["modality"] == "ct_3d")
            sb = CaseSandbox(ct_item["case_id"], "ct_3d", d / ct_item["file_path"])

            harness = MedHarness(model_plugin=_FaultyThenRecoverModel(), max_steps=4)
            res = harness.run(sb)

            self.assertIsNotNone(res.task_state)
            assert res.task_state is not None
            self.assertEqual(res.task_state["phase"], "RECOVERED")
            self.assertGreaterEqual(res.task_state["recovery_count"], 1)
            self.assertIn("TRIAGE", res.task_state["stage_timings_ms"])
            self.assertIn("EXPLORING", res.task_state["stage_timings_ms"])
            self.assertEqual(res.task_state["token_accounting"]["token_source"], "api_usage")
            self.assertEqual(res.task_state["token_accounting"]["api_total_tokens"], 345)


if __name__ == "__main__":
    unittest.main()
