#!/usr/bin/env python3
"""
Qwen3.5-4B-4bit LoRA 微调脚本
基于 MLX-LM 在 Apple Silicon 上对诗词数据进行高效微调。

用法:
    python qwen_lora_train.py
    python qwen_lora_train.py --iters 3000 --batch-size 4
    python qwen_lora_train.py --resume qwen-lora
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR / "data" / "qwen"
ADAPTER_DIR = MODEL_DIR / "checkpoints" / "qwen_lora"

DEFAULT_CONFIG = {
    "model": "mlx-community/Qwen3.5-4B-4bit",
    "data": str(DATA_DIR),
    "adapter-path": str(ADAPTER_DIR),
    "train": True,
    "iters": 2000,
    "batch-size": 2,
    "lora-layers": 16,
    "learning-rate": 1e-5,
    "val-batches": 20,
    "save-every": 200,
    "steps-per-report": 10,
    "steps-per-eval": 100,
    "max-seq-length": 1024,
    "grad-checkpoint": True,
}


def build_cmd(args):
    cmd = [sys.executable, "-m", "mlx_lm.lora"]
    config = DEFAULT_CONFIG.copy()
    if args.model:
        config["model"] = args.model
    if args.data:
        config["data"] = args.data
    if args.adapter_path:
        config["adapter-path"] = args.adapter_path
    if args.iters:
        config["iters"] = args.iters
    if args.batch_size:
        config["batch-size"] = args.batch_size
    if args.lora_layers:
        config["lora-layers"] = args.lora_layers
    if args.learning_rate:
        config["learning-rate"] = args.learning_rate
    if args.max_seq_length:
        config["max-seq-length"] = args.max_seq_length
    if args.resume:
        config["resume-adapter"] = args.resume
        config.pop("train", None)
    if args.test:
        config["train"] = False
        config["test"] = True
    for key, value in config.items():
        if isinstance(value, bool) and value:
            cmd.append(f"--{key}")
        elif isinstance(value, bool) and not value:
            continue
        else:
            cmd.extend([f"--{key}", str(value)])
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-4B LoRA 诗词微调")
    parser.add_argument("--model", type=str, default=None,
                        help="模型路径")
    parser.add_argument("--data", type=str, default=None,
                        help="训练数据路径")
    parser.add_argument("--adapter-path", type=str, default=None,
                        help="适配器保存路径")
    parser.add_argument("--iters", type=int, default=None,
                        help="迭代次数")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="批大小")
    parser.add_argument("--lora-layers", type=int, default=None,
                        help="LoRA 层数")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="学习率")
    parser.add_argument("--max-seq-length", type=int, default=None,
                        help="最大序列长度")
    parser.add_argument("--resume", type=str, default=None,
                        help="从已有适配器继续")
    parser.add_argument("--test", action="store_true",
                        help="仅测试模式")
    args = parser.parse_args()
    data_path = Path(args.data) if args.data else DATA_DIR
    train_file = data_path / "train.jsonl"
    if not train_file.exists():
        print(f"错误: 训练数据不存在: {train_file}")
        print("请先运行: python qwen_data_prep.py")
        sys.exit(1)
    print("=" * 60)
    print("Qwen3.5-4B LoRA 诗词微调")
    print("=" * 60)
    print(f"训练数据: {train_file}")
    print(f"训练样本: {sum(1 for _ in open(train_file))} 条")
    cmd = build_cmd(args)
    print("执行命令:")
    print("  " + " \\\n   ".join(cmd))
    os.makedirs(ADAPTER_DIR, exist_ok=True)
    result = subprocess.run(cmd, cwd=str(MODEL_DIR))
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
