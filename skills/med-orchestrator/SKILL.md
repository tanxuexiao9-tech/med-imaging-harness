---
name: med-orchestrator
description: 医疗影像与病理精细化诊断总控技能，负责自动分诊（CT/MRI/超声/动态影像/WSI）、调度专项探索技能、管控视觉 Token 预算并输出最终结构化诊断报告。
---
# med-orchestrator

负责统一入口调度：收到病例后先调用 `auto_triage_file` 基于像素/体素内容判定模态，再将任务路由至对应专项技能，最后汇总所有证据经反幻觉核验输出 JSON 报告。
