"""示例 2：自定义工具前置审计钩子（Pre-Tool Hook）与反幻觉拦截演示。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.agent.llm_client import MockVLMClient
from med_harness.core.harness import MedHarness
from med_harness.tools.sandbox import CaseSandbox


def audit_hook(tool_name: str, tool_args: dict) -> None:
    print(f"[AuditHook] 即将执行工具 -> {tool_name} | 参数={tool_args}")


if __name__ == "__main__":
    case_path = ROOT / "data" / "samples" / "case_wsi_pathology.tif"
    sandbox = CaseSandbox(case_id="CASE_WSI_001", modality="wsi_pathology", file_path=case_path)
    harness = MedHarness(
        model_plugin=MockVLMClient("CASE_WSI_001", "wsi_pathology"),
        minimal_tools=["browse_wsi_pyramid", "commit_evidence_and_measure"],
        pre_tool_hooks=[audit_hook],
    )
    res = harness.run(sandbox)
    print(f"[Done] 诊断={res.report.primary_diagnosis} | 反幻觉修正={res.hallucination_guarded}")
