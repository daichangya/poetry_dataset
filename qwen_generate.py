#!/usr/bin/env python3
"""
Qwen3.5-4B 诗词生成 & 交互式对话
加载 LoRA 适配器，进行诗词创作、续写和赏析。

用法:
    python qwen_generate.py                  # 交互模式
    python qwen_generate.py --prompt "..."
    python qwen_generate.py --no-lora        # 仅用基座模型
"""

import argparse
import readline
import sys
from pathlib import Path

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL_NAME = "mlx-community/Qwen3.5-4B-4bit"
ADAPTER_DIR = Path(__file__).resolve().parent / "checkpoints" / "qwen_lora"

SYSTEM_PROMPT = "你是一位精通中国古典诗词的诗人助手，擅长创作、续写和赏析古诗词。你创作的诗词格律工整、意境深远，风格贴近唐宋名家。"


def load_model_and_tokenizer(use_lora=True):
    model_path = MODEL_NAME
    adapter_path = str(ADAPTER_DIR) if use_lora and ADAPTER_DIR.exists() else None
    if adapter_path:
        print(f"加载模型: {model_path} + LoRA: {adapter_path}")
    else:
        print(f"加载模型: {model_path} (基座模型)")
    model, tokenizer = load(model_path, adapter_path=adapter_path)
    return model, tokenizer


def format_chat_prompt(user_message: str) -> str:
    parts = [
        "<|im_start|>system",
        SYSTEM_PROMPT,
        "<|im_end|>",
        "<|im_start|>user",
        user_message,
        "<|im_end|>",
        "<|im_start|>assistant",
    ]
    return "\n".join(parts)


def generate_response(model, tokenizer, prompt: str, max_tokens: int = 512,
                      temperature: float = 0.7, top_p: float = 0.9) -> str:
    full_prompt = format_chat_prompt(prompt)
    sampler = make_sampler(temp=temperature, top_p=top_p)
    raw = generate(model, tokenizer, prompt=full_prompt,
                   max_tokens=max_tokens, sampler=sampler)

    # Strip trailing chat markers
    for stop_marker in ["<|im_start|>", "<|im_end|>"]:
        idx = raw.find(stop_marker)
        if idx >= 0:
            raw = raw[:idx]

    # Extract content after "" (Qwen thinking model)
    think_end = raw.find("/think>")
    if think_end >= 0:
        raw = raw[think_end + len("/think>"):]

    return raw.strip()

def interactive(model, tokenizer):
    print("\n" + "=" * 60)
    print("  诗词创作助手 (Qwen3.5-4B + LoRA 1000轮)")
    print("  输入 'quit' 退出, 'clear' 清屏")
    print("=" * 60)
    print("\n试试这些:")
    print("  - 写一首关于秋天的七言绝句")
    print("  - 请以「春风又绿江南岸」为首句，续写一首诗")
    print("  - 请模仿李白的风格，创作一首诗")
    print("  - 对下句：落霞与孤鹜齐飞")
    print()

    while True:
        try:
            user_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "clear":
            print("\033[2J\033[H")
            continue

        print("\n生成中...\n")
        try:
            response = generate_response(model, tokenizer, user_input)
            print(response)
            print()
        except Exception as e:
            print(f"生成出错: {e}")
            print()


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-4B 诗词生成")
    parser.add_argument("--prompt", type=str, default=None,
                        help="单次生成提示词")
    parser.add_argument("--no-lora", action="store_true",
                        help="不使用 LoRA 适配器")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="生成温度")
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="最大生成 token 数")
    args = parser.parse_args()

    use_lora = not args.no_lora
    if use_lora and not ADAPTER_DIR.exists():
        print("提示: 未找到 LoRA 适配器，使用基座模型")
        use_lora = False

    model, tokenizer = load_model_and_tokenizer(use_lora=use_lora)

    if args.prompt:
        response = generate_response(model, tokenizer, args.prompt,
                                     max_tokens=args.max_tokens,
                                     temperature=args.temperature)
        print(response)
    else:
        interactive(model, tokenizer)


if __name__ == "__main__":
    main()
