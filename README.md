# Med-Imaging-Harness

面向**医疗影像与病理数据精细化诊断**（CT、MRI、超声、动态影像、全视野病理切片 WSI）的独立插件化多模态 Agent 框架，提供标准化 Python SDK、CLI 命令行、内置 Web 工作台、反幻觉坐标核验与五模态自动化基准测试。

## 仓库目录结构

```text
med-imaging-harness/
├── .github/workflows/       # Windows 单文件 EXE 自动构建与单测 CI
├── benchmarks/              # 五模态性能、耗时与视觉 Token 压缩基准套件
├── data/samples/            # 预生成 5 大模态带真值样例集（CT/MRI/超声/动态影像/WSI）
├── docs/                    # 工程开发规范与交互式成品演示工作台
├── examples/                # 开箱即用的 Python API 与插件钩子示例代码
├── reports/                 # 实测 5 模态基准报告与 JSONL 会话轨迹样本
├── src/med_harness/         # 标准 src-layout 核心源码包
│   ├── agent/               # VLM 封装、视觉 Token 预算裁剪、JSONL 轨迹记录器
│   ├── configs/             # 模型端点与 5 大专病锁定配置
│   ├── core/                # MedHarness 插件化调度核心与反幻觉校验插件
│   ├── loaders/             # 只读临床数据抽象层（DICOM/NIfTI/MP4/WSI）
│   ├── schemas/             # Pydantic 结构化诊断报告校验模型
│   └── tools/               # 四组原子工具沙盒与 JSON Schema 契约
├── tests/                   # 自动化单元测试套件
├── CONTRIBUTING.md          # 协作开发与扩展规范
├── LICENSE                  # MIT 开源协议
├── Makefile                 # 一键 test / bench / web / build 快捷入口
├── med-harness.spec         # 声明式单文件可执行程序构建规格
└── pyproject.toml           # PEP 621 标准包定义与 CLI 入口
```

## 快速安装

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 快速上手

### 1. 命令行与本地 Web 工作台

```bash
med-harness doctor        # 依赖自检
med-harness web           # 启动本地 Web 工作台 (http://127.0.0.1:8088)
med-harness bench --mock  # 运行基准测试
```

### 2. Python API 调用示例

```python
from pathlib import Path
from med_harness.agent.llm_client import MockVLMClient
from med_harness.core.harness import MedHarness
from med_harness.tools.sandbox import CaseSandbox

sandbox = CaseSandbox("CASE_CT_001", "ct_3d", Path("data/samples/case_ct_nodule.npz"))
harness = MedHarness(
    model_plugin=MockVLMClient("CASE_CT_001", "ct_3d"),
    minimal_tools=["navigate_3d_volume", "commit_evidence_and_measure"],
)
result = harness.run(sandbox)
print(result.report.primary_diagnosis, result.visual_tokens_used)
```

## 五模态实测基准（离线闭环）

| 病例 ID | 模态 | 诊断命中 | 定位 IoU | 工具调用 | 视觉 Token | Token 节省率 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `CASE_CT_001` | CT 三维影像 | True | 0.766 | 2 | 1,280 | 89.6% |
| `CASE_MRI_001` | MRI 三维影像 | True | 0.907 | 2 | 1,280 | 86.1% |
| `CASE_US_001` | 超声影像 | True | 0.908 | 2 | 1,280 | 58.3% |
| `CASE_VID_001` | 动态影像 | True | 0.840 | 2 | 1,280 | 87.5% |
| `CASE_WSI_001` | 全视野病理切片 | True | 0.810 | 2 | 1,280 | 84.4% |

## 打包独立可执行程序

```bash
pip install pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple
med-harness build
```

或将仓库推送至 GitHub，由 `.github/workflows/build-windows-exe.yml` 在云端自动编译并输出 `med-harness.exe`。
