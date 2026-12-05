"""独立性能与视觉 Token 压缩基准测试（覆盖全部 5 大赛题模态）。"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import yaml
from med_harness.agent.llm_client import MockVLMClient
from med_harness.agent.memory_budget import VisualMemoryBudget
from med_harness.core.harness import MedHarness
from med_harness.eval.benchmark_runner import compute_iou
from med_harness.tools.sandbox import CaseSandbox


def main() -> None:
    samples_dir = ROOT / "data" / "samples"
    manifest = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "src/med_harness/configs/model_config.yaml").read_text(encoding="utf-8"))
    profiles = yaml.safe_load((ROOT / "src/med_harness/configs/specialty_profiles.yaml").read_text(encoding="utf-8"))["profiles"]

    print(f"{'Case ID':<14} {'Modality':<15} {'Hit':<6} {'IoU':<7} {'Tools':<6} {'Latency(ms)':<12} {'Tokens':<8} {'Saved(%)'}")
    print("-" * 82)
    for item in manifest:
        prof = next((p for p in profiles.values() if p["modality"] == item["modality"]), None)
        sb = CaseSandbox(item["case_id"], item["modality"], samples_dir / item["file_path"])
        harness = MedHarness(
            model_plugin=MockVLMClient(item["case_id"], item["modality"]),
            budget_plugin=VisualMemoryBudget(cfg["agent"]["max_images_in_context"]),
            minimal_tools=prof["allowed_tools"] if prof else None,
        )
        m = harness.run(sb)
        iou = max(compute_iou(ev.bbox_norm, item["gt_bbox_norm"]) for ev in m.report.evidences)
        hit = item["gt_diagnosis"] in m.report.primary_diagnosis
        saved = round((1.0 - m.visual_tokens_used / (item["naive_units"] * 256)) * 100.0, 1)
        print(f"{item['case_id']:<14} {item['modality']:<15} {str(hit):<6} {iou:<7.3f} {m.tool_calls_count:<6} {m.latency_ms:<12.2f} {m.visual_tokens_used:<8} {saved:.1f}%")


if __name__ == "__main__":
    main()
