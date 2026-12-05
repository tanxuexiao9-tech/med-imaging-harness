from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from med_harness.agent.llm_client import MockVLMClient, OpenAICompatibleVLMClient
from med_harness.agent.orchestrator import run_diagnostic_agent
from med_harness.tools.sandbox import CaseSandbox


def compute_iou(box_a: List[int], box_b: List[int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return round(inter / float(area_a + area_b - inter), 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="使用离线 Mock 大脑跑通全流程（无需 API Key）")
    args = parser.parse_args()

    with open(ROOT / "configs" / "model_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = ROOT / "data" / "synthetic"
    with open(data_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    results = []
    for item in manifest:
        sandbox = CaseSandbox(
            case_id=item["case_id"],
            modality=item["modality"],
            file_path=data_dir / item["file_path"],
            overview_size=cfg["agent"]["overview_size"],
            roi_size=cfg["agent"]["roi_size"],
        )
        if args.mock:
            client = MockVLMClient(case_id=item["case_id"], modality=item["modality"])
        else:
            m_cfg = cfg["model"]
            client = OpenAICompatibleVLMClient(
                base_url=m_cfg["base_url"],
                model_name=m_cfg["model_name"],
                api_key_env=m_cfg["api_key_env"],
                temperature=m_cfg["temperature"],
                timeout=m_cfg["timeout_seconds"],
            )

        metrics = run_diagnostic_agent(
            sandbox=sandbox,
            llm_client=client,
            max_steps=cfg["agent"]["max_steps"],
            max_images_in_context=cfg["agent"]["max_images_in_context"],
            prune_after_commit=cfg["agent"]["prune_old_images_after_commit"],
        )
        best_iou = max(compute_iou(ev.bbox_norm, item["gt_bbox_norm"]) for ev in metrics.report.evidences)
        diag_hit = item["gt_diagnosis"] in metrics.report.primary_diagnosis
        naive_tokens = item["naive_units"] * 256
        token_saved_pct = round((1.0 - metrics.visual_tokens_used / naive_tokens) * 100.0, 1)

        results.append(
            {
                "case_id": item["case_id"],
                "modality": item["modality"],
                "diag_hit": diag_hit,
                "best_iou": best_iou,
                "tool_calls": metrics.tool_calls_count,
                "latency_ms": metrics.latency_ms,
                "visual_tokens": metrics.visual_tokens_used,
                "naive_tokens": naive_tokens,
                "token_saved_pct": token_saved_pct,
                "primary_diagnosis": metrics.report.primary_diagnosis,
            }
        )

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
