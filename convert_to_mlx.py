# -*- coding: utf-8 -*-
"""
把 poetry_train.json / poetry_val.json (Alpaca 格式) 转换成 MLX-LM 微调需要的
JSONL 聊天格式: {"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}

针对 Qwen3 系列模型: Qwen3 支持"思考模式"/"非思考模式"切换。诗词生成不需要思考过程,
所以在每条指令末尾加上 "/no_think" 标记,让模型学会直接输出结果、不做链式推理,
避免生成时输出无关的思考过程、浪费 token。如果你用的底座不是 Qwen3 (比如 Qwen2.5),
把下面 ADD_NO_THINK_SUFFIX 改成 False 即可,不影响其他逻辑。

用法:
    python convert_to_mlx.py
输出:
    mlx_data/train.jsonl
    mlx_data/valid.jsonl
"""

import json
from pathlib import Path

SRC_DIR = Path(__file__).parent
OUT_DIR = SRC_DIR / "mlx_data"
OUT_DIR.mkdir(exist_ok=True)

ADD_NO_THINK_SUFFIX = True  # Qwen3 底座建议开启; 换回 Qwen2.5 等无思考模式的模型时改成 False


def convert(src_file, dst_file):
    data = json.load(open(SRC_DIR / src_file, encoding="utf-8"))
    with open(OUT_DIR / dst_file, "w", encoding="utf-8") as f:
        for item in data:
            instruction = item["instruction"]
            extra_input = item.get("input", "")
            user_content = instruction if not extra_input else f"{instruction}\n{extra_input}"
            if ADD_NO_THINK_SUFFIX:
                user_content = f"{user_content} /no_think"
            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": item["output"]},
            ]
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    print(f"{src_file} -> {dst_file}: {len(data)} 条")


convert("poetry_train.json", "train.jsonl")
convert("poetry_val.json", "valid.jsonl")

# MLX-LM 要求同时有一个 test.jsonl (可以用验证集的一小部分代替,或者直接复用 valid)
import shutil
shutil.copy(OUT_DIR / "valid.jsonl", OUT_DIR / "test.jsonl")
print("已复制 valid.jsonl -> test.jsonl (MLX-LM 需要这个文件存在)")
