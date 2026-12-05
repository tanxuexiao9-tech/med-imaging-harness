from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from med_harness.agent.llm_client import MockVLMClient, OpenAICompatibleVLMClient
from med_harness.agent.memory_budget import VisualMemoryBudget
from med_harness.agent.trajectory_logger import JSONLTrajectoryLogger
from med_harness.core.harness import AntiHallucinationGuardPlugin, MedHarness
from med_harness.eval.benchmark_runner import compute_iou
from med_harness.schemas.diagnosis_output import dump_report
from med_harness.tools.sandbox import CaseSandbox


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def run_evaluation_suite(
    manifest_path: Path,
    eval_mode: Literal["mock_demo", "real_eval", "mock", "real_model", "ground_truth"],
    out_dir: Path,
    api_config: Optional[Dict[str, Any]] = None,
    max_steps: int = 6,
) -> Dict[str, Any]:
    """
    严格分离 Mock Demo 与真实模型评测（阶段三）：
    - mock_demo: 仅用于离线演示与功能冒烟，报告显式标注 is_mock_demo=True，输出至 reports/mock_demo/
    - real_eval: 面向真实标注病例集与真实大模型 API，输出至 reports/real_eval/
    四维独立打分：
    1. diagnostic_metrics（诊断准确率）
    2. localization_metrics（定位 Mean IoU & IoU@0.5）
    3. evidence_grounding_metrics（已验证证据比例 & 真实视图溯源率）
    4. efficiency_metrics（工具调用次数、API 实际 prompt/completion/total Tokens、P50/P95 耗时、失败率）
    同时自动生成错误病例回放与专家复核队列 error_review_queue.json。
    """
    norm_mode = {"mock": "mock_demo", "real_model": "real_eval"}.get(eval_mode, eval_mode)
    if norm_mode in ("real_eval", "ground_truth") and not api_config and eval_mode == "real_eval":
        raise ValueError("real_eval 模式必须提供真实模型 api_config（base_url, model_name, api_key_env），禁止混用 Mock！")

    mode_dir = out_dir / eval_mode
    traj_dir = mode_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    data_dir = manifest_path.parent
    manifest: List[Dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))

    case_records: List[Dict[str, Any]] = []
    error_review_queue: List[Dict[str, Any]] = []

    diag_hits = 0
    ious: List[float] = []
    verified_ev_total = 0
    ev_total = 0
    tool_counts: List[int] = []
    latencies: List[float] = []
    api_prompt_tokens: List[int] = []
    api_completion_tokens: List[int] = []
    visual_tokens_list: List[int] = []
    failures = 0

    for item in manifest:
        cid = item["case_id"]
        mod = item["modality"]
        t0 = time.perf_counter()
        try:
            sb = CaseSandbox(cid, mod, data_dir / item["file_path"])
            if norm_mode == "mock_demo" or (norm_mode == "ground_truth" and not api_config):
                client = MockVLMClient(cid, mod)
            else:
                assert api_config is not None
                client = OpenAICompatibleVLMClient(
                    base_url=api_config["base_url"],
                    model_name=api_config["model_name"],
                    api_key_env=api_config["api_key_env"],
                    temperature=float(api_config.get("temperature", 0.1)),
                    timeout=int(api_config.get("timeout", 180)),
                )

            harness = MedHarness(
                model_plugin=client,
                guard_plugin=AntiHallucinationGuardPlugin(),
                budget_plugin=VisualMemoryBudget(max_images_in_context=3),
                trajectory_plugin=JSONLTrajectoryLogger(traj_dir, cid),
                max_steps=max_steps,
                text_only_mode=bool(api_config and "deepseek" in str(api_config.get("base_url", "")).lower()),
            )
            m = harness.run(sb)

            gt_diag = str(item.get("gt_diagnosis", ""))
            diag_hit = bool(gt_diag and (gt_diag in m.report.primary_diagnosis))
            if diag_hit:
                diag_hits += 1

            gt_box = item.get("gt_bbox_norm")
            best_iou = 0.0
            best_dice = 0.0
            center_dist = 0.0
            if gt_box and m.report.evidences:
                best_iou = max(compute_iou(ev.bbox_norm, gt_box) for ev in m.report.evidences)
                best_dice = round((2.0 * best_iou) / (1.0 + best_iou), 4) if best_iou > 0 else 0.0
                gx, gy = (gt_box[0] + gt_box[2]) / 2.0, (gt_box[1] + gt_box[3]) / 2.0
                center_dist = round(min((((ev.bbox_norm[0] + ev.bbox_norm[2]) / 2.0 - gx) ** 2 + ((ev.bbox_norm[1] + ev.bbox_norm[3]) / 2.0 - gy) ** 2) ** 0.5 for ev in m.report.evidences), 2)
            ious.append(best_iou)

            c_ev_total = len(m.report.evidences)
            c_ev_verified = sum(1 for ev in m.report.evidences if ev.verified and ev.source_view_id)
            ev_total += c_ev_total
            verified_ev_total += c_ev_verified

            tool_counts.append(m.tool_calls_count)
            latencies.append(m.latency_ms)
            api_prompt_tokens.append(getattr(m, "api_prompt_tokens", 0))
            api_completion_tokens.append(getattr(m, "api_completion_tokens", 0))
            visual_tokens_list.append(m.visual_tokens_used)

            rec = {
                "case_id": cid,
                "modality": mod,
                "status": "success",
                "diag_hit": diag_hit,
                "best_iou": best_iou,
                "dice_score": best_dice,
                "center_distance_norm": center_dist,
                "verified_evidences": f"{c_ev_verified}/{c_ev_total}",
                "tool_calls": m.tool_calls_count,
                "latency_ms": m.latency_ms,
                "api_prompt_tokens": getattr(m, "api_prompt_tokens", 0),
                "api_completion_tokens": getattr(m, "api_completion_tokens", 0),
                "visual_tokens": m.visual_tokens_used,
                "trajectory_path": m.trajectory_path,
                "primary_diagnosis": m.report.primary_diagnosis,
                "report": dump_report(m.report),
            }
            case_records.append(rec)

            # 诊断错、定位 IoU < 0.5 或存在未验证证据 -> 自动进入专家复核队列
            reasons = []
            if not diag_hit:
                reasons.append(f"诊断未命中(GT={gt_diag}, Pred={m.report.primary_diagnosis})")
            if best_iou < 0.5:
                reasons.append(f"病灶定位 IoU 偏低({best_iou:.3f})")
            if c_ev_verified < c_ev_total:
                reasons.append(f"存在未通过真实视图核验的证据({c_ev_verified}/{c_ev_total})")
            if reasons:
                error_review_queue.append(
                    {
                        "case_id": cid,
                        "modality": mod,
                        "review_status": "pending_expert_review",
                        "flag_reasons": reasons,
                        "trajectory_path": m.trajectory_path,
                        "gt_diagnosis": gt_diag,
                        "gt_bbox_norm": gt_box,
                        "pred_diagnosis": m.report.primary_diagnosis,
                    }
                )
        except Exception as e:
            failures += 1
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies.append(elapsed)
            case_records.append({"case_id": cid, "modality": mod, "status": "failed", "error": str(e), "latency_ms": elapsed})
            error_review_queue.append(
                {
                    "case_id": cid,
                    "modality": mod,
                    "review_status": "pending_expert_review",
                    "flag_reasons": [f"执行异常: {e}"],
                    "trajectory_path": None,
                }
            )

    total_n = max(1, len(manifest))
    succeeded_n = max(1, len(manifest) - failures)
    report = {
        "eval_mode": eval_mode,
        "evaluation_mode": ("mock" if norm_mode == "mock_demo" else ("ground_truth" if norm_mode == "ground_truth" else "real_model")),
        "is_mock_demo": norm_mode == "mock_demo",
        "manifest": str(manifest_path),
        "total_cases": len(manifest),
        "diagnostic_metrics": {
            "accuracy": round(diag_hits / total_n, 4),
            "hits": diag_hits,
            "total": len(manifest),
        },
        "localization_metrics": {
            "mean_iou": round(statistics.mean(ious), 4) if ious else 0.0,
            "iou_at_50_rate": round(sum(1 for v in ious if v >= 0.5) / max(1, len(ious)), 4),
            "mean_dice": round(statistics.mean([c.get("dice_score", 0.0) for c in case_records if c.get("status") == "success"] or [0.0]), 4),
            "mean_center_distance_norm": round(statistics.mean([c.get("center_distance_norm", 0.0) for c in case_records if c.get("status") == "success"] or [0.0]), 2),
        },
        "evidence_grounding_metrics": {
            "verified_evidence_rate": round(verified_ev_total / max(1, ev_total), 4),
            "verified_count": verified_ev_total,
            "total_evidences": ev_total,
        },
        "efficiency_metrics": {
            "avg_tool_calls": round(statistics.mean(tool_counts), 2) if tool_counts else 0.0,
            "latency_p50_ms": _percentile(latencies, 50),
            "latency_p95_ms": _percentile(latencies, 95),
            "total_api_prompt_tokens": sum(api_prompt_tokens),
            "total_api_completion_tokens": sum(api_completion_tokens),
            "avg_visual_tokens": round(statistics.mean(visual_tokens_list), 1) if visual_tokens_list else 0.0,
            "failure_rate": round(failures / total_n, 4),
            "failed_cases": failures,
        },
        "expert_review_queue_count": len(error_review_queue),
        "error_review_queue": error_review_queue,
        "cases": case_records,
    }

    (mode_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (mode_dir / "error_review_queue.json").write_text(json.dumps(error_review_queue, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
