# 医疗影像与病理精细化诊断 Agent — 自主工程开发流（Med-Harness SOP）

本规范为面向「场景 8：医疗影像与病理数据精细化诊断」的独立自主开发与运行时标准，覆盖专病契约锁定、只读临床数据沙盒、插件化调度底座、反幻觉坐标核验与双轨自动化评测。

## 阶段一：专病契约与插件槽位定义

1. **专病双工具锁定**：在 `configs/specialty_profiles.yaml` 中为每个目标病种锁定唯一模态、2 个最小必需工具（1 个模态浏览工具 + `commit_evidence_and_measure`）以及候选诊断范围，从源头压缩幻觉空间。

2. **插件化底座装配（`MedHarness`）**：在 `src/med_harness/core/harness.py` 中统一装配四大解耦插件——`model_plugin`（模型路由）、`budget_plugin`（视觉 Token 滑动裁剪）、`guard_plugin`（反幻觉坐标核验）与 `trajectory_plugin`（不可变 JSONL 轨迹审计）。

## 阶段二：临床数据只读沙盒

* **只读边界**：原始 `.dcm` / DICOM 序列文件夹 / `.nii.gz` / `.mp4` / `.svs` 文件严格只读，仅在内存完成 HU 窗宽窗位换算、帧差峰值检测（`motion_peak`）或 WSI 空白背景过滤（>85% 直接拦截）。

* **统一视图契约**：固定输出 `896×896` 全局概览拼图与 `448×448` 局部精查图，所有坐标一律归一化为 `[0, 1000]`。

## 阶段三：反幻觉闭环与视觉 Token 预算控制

1. **步数硬上限**：`max_steps = 6`，触顶自动移除工具列表强制收敛。

2. **证据先落盘**：未调用 `commit_evidence_and_measure` 提交真实定位前禁止下结论。

3. **代码级坐标纠偏**：`AntiHallucinationGuardPlugin` 交叉核对最终 JSON 中的 `bbox_norm` 与沙盒提交记录，自动拦截或纠正任何编造坐标。

4. **滑动视觉记忆**：证据落盘后自动折叠早期低倍概览图，单病例视觉 Token 消耗压缩 **84%–90%**。

## 阶段四：JSONL 轨迹审计与双轨回归

* **轨道 A（离线零成本回归）**：执行 `python -m unittest discover -s tests -v` 与 `med-harness bench --mock`，验证解析器、缓存去重、反幻觉纠偏与三模态端到端闭环。

* **轨道 B（真实模型量化调优）**：接入云端或本地 VLM 后，基于 `logs/trajectories/*.jsonl` 逐例审计工具入参、耗时、视觉 Token 与定位 IoU，仅针对失分环节做精准回溯调优。

## 阶段五：标准包安装与单文件交付

* 通过标准 `pyproject.toml` 提供 `med-harness` 全局命令与内置 `med-harness web` 本地工作台；需要脱离 Python 环境分发时，通过 `med-harness build` 或仓库 CI 产出独立 `med-harness.exe`。