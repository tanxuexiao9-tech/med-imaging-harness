---
name: anti-hallucination-auditor
description: 医疗诊断反幻觉坐标核验与证据链审计技能，强制核对最终输出坐标与沙盒真实提交记录并落盘不可变 JSONL 轨迹。
---
# anti-hallucination-auditor

确保每条诊断结论均绑定真实 `evidence_id` 与归一化 `[0, 1000]` 坐标；若模型漏填或篡改坐标，自动纠正为沙盒真实记录并写入 `logs/trajectories/*.jsonl`。
