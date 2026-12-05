---
name: med-benchmark-optimizer
description: 五维赛题指标自动化评测与性能调优技能，围绕诊断准确率、病灶定位 IoU、工具调用效率、推理耗时与 Token 消耗执行数据驱动优化。
---
# med-benchmark-optimizer

基于 `benchmarks/bench_token_efficiency.py` 与历史 `.jsonl` 轨迹统计五维指标；所有 Prompt、窗位或预算改动必须以评测对比数据为准，出现退化立即回退。
