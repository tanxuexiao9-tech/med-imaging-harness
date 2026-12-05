"""
标准命令行评测入口（严格分离 Mock Demo 与真实标注集评测）：
  - 离线演示模式：python benchmarks/run_eval_suite.py --mode mock_demo
  - 真实模型评测：python benchmarks/run_eval_suite.py --mode real_eval --manifest data/real_benchmark/manifest.json --base-url https://api.deepseek.com/v1 --model deepseek-v4-pro --api-key-env DEEPSEEK_API_KEY
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.eval.suite import run_evaluation_suite


def main() -> None:
    p = argparse.ArgumentParser(description="Med-Harness 四维分离式评测套件")
    p.add_argument("--mode", required=True, choices=["mock_demo", "real_eval"])
    p.add_argument("--manifest", default="data/samples/manifest.json")
    p.add_argument("--base-url", default="https://api.deepseek.com/v1")
    p.add_argument("--model", default="deepseek-v4-pro")
    p.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    args = p.parse_args()

    api_cfg = None
    if args.mode == "real_eval":
        api_cfg = {"base_url": args.base_url, "model_name": args.model, "api_key_env": args.api_key_env}

    report = run_evaluation_suite(
        manifest_path=ROOT / args.manifest,
        eval_mode=args.mode,
        out_dir=ROOT / "reports",
        api_config=api_cfg,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
