# Changelog

## v3.1.0 (2026-12-01)
- 新增 `auto_triage.py`：基于体素 HU 分布、视频亮度动态跨度与 H&E 染色通道实现五类病种盲测自动分诊。
- 新增 `skills/` 六大模块化技能体系与 `push_to_github.bat` 一键推送脚本。

## v3.0.0 (2026-12-01)
- 新增 `UnifiedMultiModalSandbox`：将 CT、MRI、超声、动态影像与 WSI 合并为统一多模态诊断闭环。
- 升级 `OpenAICompatibleVLMClient` 为 SSE 流式请求，支持实时思考链可视化并修复多轮 `reasoning_content` 兼容问题。

## v2.5.0 (2026-12-01)
- 支持对话框直接 `Ctrl+V` 粘贴 CT 截图、拖拽导入 `.dcm` / `.nii.gz` / `.mp4` / `.tif`，内置零依赖 NIfTI-1 解析兜底。
- 新增纯本地五模态定量特征提取器 `quant_extractor.py`，支持纯文本推理模型零视觉 Token 诊断。
