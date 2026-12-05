# 贡献与协作开发指南

## 开发环境准备

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 新增专病或插件的 4 步规范

1. **锁定专病配置**：在 `src/med_harness/configs/specialty_profiles.yaml` 新增病种条目，限定唯一模态与 2 个最小工具。
2. **保持只读沙盒**：所有新增影像格式解析器放入 `src/med_harness/loaders/`，禁止修改原始临床文件。
3. **补充单元测试**：在 `tests/` 下为新解析器或插件补充 `unittest` 用例，确保 `python -m unittest discover -s tests -v` 全绿。
4. **提交基准对比**：运行 `python benchmarks/bench_token_efficiency.py` 确认未引入耗时或视觉 Token 退化。
