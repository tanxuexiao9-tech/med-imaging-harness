---
name: med-imaging-harness-skill
description: 面向医疗影像与病理精细化诊断（CT、MRI、超声、动态影像、WSI）的插件化 Agent 工程开发与运行时规范，覆盖专病契约锁定、粗到细视觉预算控制、反幻觉坐标核验与 JSONL 轨迹审计。
---

# Med-Imaging-Harness 开发与运行时规范

## 一、核心工程原则：契约门禁 × 插件化底座

1. **阶段契约与数据驱动**：
   - 任何新病种或新模态接入，先在 `configs/specialty_profiles.yaml` 与 `tools/tool_schemas.json` 中锁定工具子集与坐标系契约，再进入编码。
   - 所有 Prompt、切片步长或并发改动必须以 `med-harness bench` 的 5 项验收指标（诊断准确率、定位 IoU、工具调用次数、推理耗时、视觉 Token 消耗）为依据，出现退化立即回退。
2. **模块化插件底座（`MedHarness`）**：
   - `src/med_harness/core/harness.py` 将模型路由（`ModelPlugin`）、视觉 Token 滑动裁剪（`VisualMemoryBudget`）、反幻觉坐标核验（`AntiHallucinationGuardPlugin`）与轨迹审计（`JSONLTrajectoryLogger`）完全解耦为可替换组件。
   - **专病双工具模式**：每次推理仅向模型暴露当前模态必需的 1 个浏览工具 + `commit_evidence_and_measure`，消除无关工具干扰。
   - **原始数据只读沙盒**：原始 DICOM / NIfTI / WSI 文件严格只读，推理过程仅向 `logs/trajectories/` 追加写入不可变 `.jsonl` 轨迹。

## 二、标准开发流程

1. 在 `configs/specialty_profiles.yaml` 中锁定目标专病与候选诊断；
2. 运行单元测试 `python -m unittest discover -s tests -v` 验证核心解析与反幻觉逻辑；
3. 接入真实多模态 API 或本地模型跑通 `med-harness bench` 并结合 `.jsonl` 轨迹调优；
4. 通过 `med-harness web` 启动本地工作台演示，或执行 `med-harness build` 打包独立可执行程序。
