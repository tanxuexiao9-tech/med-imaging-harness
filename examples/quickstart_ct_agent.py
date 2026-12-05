"""示例 1：3 行代码通过 Python API 调用 MedHarness 完成 CT 三维肺结节诊断。"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.agent.llm_client import MockVLMClient
from med_harness.core.harness import MedHarness
from med_harness.schemas.diagnosis_output import dump_report
from med_harness.tools.sandbox import CaseSandbox

if __name__ == "__main__":
    case_path = ROOT / "data" / "samples" / "case_ct_nodule.npz"
    sandbox = CaseSandbox(case_id="CASE_CT_001", modality="ct_3d", file_path=case_path)
    harness = MedHarness(
        model_plugin=MockVLMClient("CASE_CT_001", "ct_3d"),
        minimal_tools=["navigate_3d_volume", "commit_evidence_and_measure"],
    )
    result = harness.run(sandbox)
    print(json.dumps(dump_report(result.report), ensure_ascii=False, indent=2))
    print(f"\n[Metrics] IoU-ready evidence={len(result.report.evidences)}, tokens={result.visual_tokens_used}, latency={result.latency_ms}ms")
