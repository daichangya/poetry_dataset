#!/usr/bin/env python3
"""
Qwen3.5 诗词微调数据准备
将 Poetry_CN 目录下的 4 个 JSONL 文件转换为 ChatML 格式的微调数据。
"""

import json
import os
import random
import re
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Poetry_CN"
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "qwen"

# ============================================================
# 配置
# ============================================================
MAX_SAMPLES = 100_000
TRAIN_RATIO = 0.90
VALID_RATIO = 0.05
RANDOM_SEED = 42

TASK_WEIGHTS = {
    "poem_continue": 0.40,
    "title_to_poem": 0.15,
    "next_line": 0.20,
    "author_style": 0.05,
    "poem_analysis": 0.05,
    "first_line_continue": 0.15,
}

SYSTEM_PROMPT = "你是一位精通中国古典诗词的诗人助手，擅长创作、续写和赏析古诗词。你创作的诗词格律工整、意境深远，风格贴近唐宋名家。"

SOURCE_FIELDS = {
    "dugushici-com-70k.jsonl": {
        "text_field": "content",
        "title_field": "title",
        "author_field": None,
        "dynasty_field": "chao_dai",
        "analysis_field": "content_json",
    },
    "gushiju-net-266k.jsonl": {
        "text_field": "shici_text",
        "title_field": "title",
        "author_field": "zuozhe",
        "dynasty_field": "chaodai",
        "analysis_field": "content_json",
    },
    "gushiwen-cn-200k.jsonl": {
        "text_field": "shici_text",
        "title_field": "title",
        "author_field": "zuozhe",
        "dynasty_field": "chaodai",
        "analysis_field": "content_json",
    },
    "guoxuemi-cn-14k.jsonl": {
        "text_field": "content",
        "title_field": "title",
        "author_field": None,
        "dynasty_field": None,
        "analysis_field": None,
    },
}


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]*>", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_poem_lines(text: str) -> str:
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.match(r'^[\d\s\.,;:!?。，、；：！？…—\-"\'""''（）()\[\]【】《》〈〉]+$', line):
            continue
        if len(line) < 2:
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def split_poem_lines(text: str) -> list[str]:
    lines = normalize_poem_lines(text).split("\n")
    poem_lines = []
    skip_kw = ["译文", "注释", "赏析", "创作背景", "参考", "转载请注明",
               "展开阅读", "完善", "收藏", "下载", "详情", "背诵",
               "版权", "作者", "原文", "猜您喜欢", "更多诗词"]
    for line in lines:
        lower = line.lower()
        if any(kw in lower for kw in skip_kw):
            continue
        poem_lines.append(line)
    return poem_lines


def extract_analysis(content_json: dict | None) -> str | None:
    if not content_json or not isinstance(content_json, dict):
        return None
    for key in ["赏析", "鉴赏", "鉴赏二", "简析", "解析", "写作手法"]:
        if key in content_json and content_json[key]:
            text = clean_text(content_json[key])
            if len(text) > 20:
                return text[:500]
    return None


def extract_poems() -> list[dict]:
    poems = []
    for filename, fields in SOURCE_FIELDS.items():
        filepath = DATA_DIR / filename
        if not filepath.exists():
            print(f"警告: {filename} 不存在，跳过")
            continue
        text_field = fields["text_field"]
        title_field = fields["title_field"]
        author_field = fields["author_field"]
        dynasty_field = fields["dynasty_field"]
        analysis_field = fields["analysis_field"]
        print(f"处理 {filename}...")
        with open(filepath, encoding="utf-8") as f:
            for line in tqdm(f, desc=filename, unit="行"):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw_text = obj.get(text_field, "")
                if not raw_text:
                    continue
                clean = clean_text(raw_text)
                if not clean or len(clean) < 8:
                    continue
                title = clean_text(obj.get(title_field, "")) if title_field else ""
                author = clean_text(obj.get(author_field, "")) if author_field else ""
                dynasty = clean_text(obj.get(dynasty_field, "")) if dynasty_field else ""
                author = re.sub(r"\(.*?\)", "", author).strip()
                analysis = None
                if analysis_field:
                    content_json = obj.get(analysis_field, None)
                    analysis = extract_analysis(content_json)
                poems.append({
                    "text": clean,
                    "title": title,
                    "author": author,
                    "dynasty": dynasty,
                    "source": filename,
                    "analysis": analysis,
                })
    print(f"共提取 {len(poems)} 首诗词")
    return poems


def create_poem_continue(poem: dict) -> dict | None:
    lines = split_poem_lines(poem["text"])
    if len(lines) < 4:
        return None
    prompt_len = random.randint(2, min(4, len(lines) - 2))
    prompt_lines = lines[:prompt_len]
    remaining = lines[prompt_len:]
    if len(remaining) < 2:
        return None
    prompt = "\n".join(prompt_lines)
    completion = "\n".join(remaining)
    meta_parts = []
    if poem["dynasty"]:
        meta_parts.append(poem["dynasty"])
    if poem["author"]:
        meta_parts.append(poem["author"])
    if poem["title"]:
        meta_parts.append(f"《{poem['title']}》")
    meta = " · ".join(meta_parts) if meta_parts else ""
    user_msg = f"请续写以下{meta}诗词的后半部分：\n\n{prompt}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": completion},
        ]
    }


def create_title_to_poem(poem: dict) -> dict | None:
    if not poem["title"]:
        return None
    text = normalize_poem_lines(poem["text"])
    if len(text) < 10:
        return None
    meta_parts = []
    if poem["dynasty"]:
        meta_parts.append(poem["dynasty"])
    if poem["author"]:
        meta_parts.append(f"{poem['author']}风格")
    meta = " · ".join(meta_parts)
    style_hint = f"请以{meta}的风格" if meta else "请"
    user_msg = f"{style_hint}创作一首题为《{poem['title']}》的诗词。"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": text},
        ]
    }


def create_next_line(poem: dict) -> dict | None:
    lines = split_poem_lines(poem["text"])
    if len(lines) < 2:
        return None
    idx = random.randint(0, len(lines) - 2)
    prev_line = lines[idx]
    next_line = lines[idx + 1]
    if len(prev_line) < 3 or len(next_line) < 3:
        return None
    user_msg = f"请根据上句对出下句：\n\n{prev_line}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": next_line},
        ]
    }


def create_author_style(poem: dict) -> dict | None:
    if not poem["author"]:
        return None
    text = normalize_poem_lines(poem["text"])
    if len(text) < 15:
        return None
    dynasty = poem["dynasty"] or ""
    title = f"《{poem['title']}》" if poem["title"] else ""
    user_msg = f"请模仿{dynasty}诗人{poem['author']}的风格，创作一首诗词{title}。"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": text},
        ]
    }


def create_poem_analysis(poem: dict) -> dict | None:
    if not poem["analysis"]:
        return None
    text = normalize_poem_lines(poem["text"])
    if len(text) < 10:
        return None
    meta_parts = []
    if poem["title"]:
        meta_parts.append(f"《{poem['title']}》")
    if poem["author"]:
        meta_parts.append(poem["author"])
    meta = "".join(meta_parts) if meta_parts else "这首诗词"
    user_msg = f"请赏析以下{meta}：\n\n{text}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": poem["analysis"]},
        ]
    }


def create_first_line_continue(poem: dict) -> dict | None:
    lines = split_poem_lines(poem["text"])
    if len(lines) < 4:
        return None
    first_line = lines[0]
    remaining = lines[1:]
    if len(first_line) < 4 or len(remaining) < 2:
        return None
    meta_parts = []
    if poem["dynasty"]:
        meta_parts.append(poem["dynasty"])
    if poem["author"]:
        meta_parts.append(poem["author"])
    if poem["title"]:
        meta_parts.append(f"《{poem['title']}》")
    meta = " · ".join(meta_parts) if meta_parts else ""
    user_msg = f"请以「{first_line}」为首句，续写一首{meta}的诗词。"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": "\n".join(remaining)},
        ]
    }


TASK_CREATORS = {
    "poem_continue": create_poem_continue,
    "title_to_poem": create_title_to_poem,
    "next_line": create_next_line,
    "author_style": create_author_style,
    "poem_analysis": create_poem_analysis,
    "first_line_continue": create_first_line_continue,
}


def generate_training_data(poems: list[dict]) -> list[dict]:
    random.seed(RANDOM_SEED)
    samples = []
    task_names = list(TASK_WEIGHTS.keys())
    task_weights = [TASK_WEIGHTS[t] for t in task_names]
    shuffled = poems.copy()
    random.shuffle(shuffled)
    for poem in tqdm(shuffled, desc="生成训练样本"):
        if len(samples) >= MAX_SAMPLES * 2:
            break
        task = random.choices(task_names, weights=task_weights, k=1)[0]
        creator = TASK_CREATORS[task]
        sample = creator(poem)
        if sample:
            sample["_task"] = task
            samples.append(sample)
    if len(samples) > MAX_SAMPLES:
        samples = random.sample(samples, MAX_SAMPLES)
    task_counts = {}
    for s in samples:
        t = s.get("_task", "unknown")
        task_counts[t] = task_counts.get(t, 0) + 1
    print("\n任务分布:")
    for task, count in sorted(task_counts.items(), key=lambda x: -x[1]):
        print(f"  {task}: {count} ({count/len(samples)*100:.1f}%)")
    return samples


def save_data(samples: list[dict]):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    random.shuffle(samples)
    for s in samples:
        s.pop("_task", None)
    n = len(samples)
    train_end = int(n * TRAIN_RATIO)
    valid_end = int(n * (TRAIN_RATIO + VALID_RATIO))
    train = samples[:train_end]
    valid = samples[train_end:valid_end]
    test = samples[valid_end:]

    def write_jsonl(data: list[dict], path: Path):
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    train_path = OUTPUT_DIR / "train.jsonl"
    valid_path = OUTPUT_DIR / "valid.jsonl"
    test_path = OUTPUT_DIR / "test.jsonl"
    write_jsonl(train, train_path)
    write_jsonl(valid, valid_path)
    write_jsonl(test, test_path)
    print(f"\n 数据已保存:")
    print(f"  训练集: {train_path} ({len(train)} 条)")
    print(f"  验证集: {valid_path} ({len(valid)} 条)")
    print(f"  测试集: {test_path} ({len(test)} 条)")


def main():
    print("=" * 60)
    print("Qwen3.5 诗词微调数据准备")
    print("=" * 60)
    poems = extract_poems()
    poems = [p for p in poems if len(p["text"]) >= 15]
    print(f"过滤后剩余 {len(poems)} 首诗词 (文本>=15字符)")
    with_analysis = sum(1 for p in poems if p["analysis"])
    print(f"其中 {with_analysis} 首包含赏析")
    print(f"\n目标样本数: {MAX_SAMPLES}")
    samples = generate_training_data(poems)
    save_data(samples)
    print("\n样例数据 (前 2 条):")
    for i, sample in enumerate(samples[:2]):
        print(f"\n--- 样例 {i+1} ---")
        for msg in sample["messages"]:
            print(f"[{msg['role']}]: {msg['content'][:120]}...")
        print()


if __name__ == "__main__":
    main()
