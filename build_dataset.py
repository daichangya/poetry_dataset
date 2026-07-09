# -*- coding: utf-8 -*-
"""
诗词指令微调数据集构造脚本
数据来源: chinese-poetry 开源项目
输出格式: Alpaca 格式 (instruction / input / output), 供 LLaMA-Factory 使用
"""

import json
import re
import random
from pathlib import Path
from opencc import OpenCC

random.seed(42)
cc = OpenCC('t2s')  # 繁体转简体

ROOT = Path("/home/claude/chinese-poetry")
OUT_DIR = Path("/home/claude/poetry_dataset")
OUT_DIR.mkdir(exist_ok=True)

PUNCS = "，。！？、；：""''（）《》〈〉,.!?;:()<>"


def clean(text: str) -> str:
    text = cc.convert(text)
    return text.strip()


def strip_punc(line: str) -> str:
    return re.sub(f"[{re.escape(PUNCS)}]", "", line)


def split_into_lines(paragraphs):
    """唐诗每个 paragraph 常常是一个'联'(包含2个分句,用逗号句号隔开),
    这里把所有 paragraph 拆成单句列表,用于判断体裁"""
    lines = []
    for p in paragraphs:
        parts = re.split(f"[{re.escape(PUNCS)}]", p)
        parts = [x for x in parts if x.strip()]
        lines.extend(parts)
    return lines


def classify_shi(paragraphs):
    """根据句数和字数判断体裁: 五绝/七绝/五律/七律, 不符合返回 None"""
    if not paragraphs:
        return None
    lines = split_into_lines(paragraphs)
    if not lines:
        return None
    lens = set(len(l) for l in lines)
    if len(lens) != 1:
        return None
    char_len = lens.pop()
    n_lines = len(lines)
    if char_len == 5 and n_lines == 4:
        return "五言绝句"
    if char_len == 7 and n_lines == 4:
        return "七言绝句"
    if char_len == 5 and n_lines == 8:
        return "五言律诗"
    if char_len == 7 and n_lines == 8:
        return "七言律诗"
    return None


# ------------------------------------------------------------------
# 1. 读取唐诗三百首 + 宋词三百首 (高质量核心集)
# ------------------------------------------------------------------
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


tang300 = load_json(ROOT / "全唐诗" / "唐诗三百首.json")
song300 = load_json(ROOT / "宋词" / "宋词三百首.json")

print(f"唐诗三百首: {len(tang300)} 首")
print(f"宋词三百首: {len(song300)} 首")

# ------------------------------------------------------------------
# 2. 读取全唐诗中的部分分片作为扩展数据 (只取前几个分片, 避免数据量过大/过慢)
# ------------------------------------------------------------------
tang_dir = ROOT / "全唐诗"
tang_files = sorted(tang_dir.glob("poet.tang.*.json"))[:15]  # 取前15个分片,每片约1000首
extra_tang = []
for f in tang_files:
    try:
        extra_tang.extend(load_json(f))
    except Exception:
        continue
print(f"扩展唐诗分片: {len(extra_tang)} 首 (来自 {len(tang_files)} 个文件)")

ci_dir = ROOT / "宋词"
ci_files = sorted(ci_dir.glob("ci.song.*.json"))[:10]
extra_ci = []
for f in ci_files:
    try:
        extra_ci.extend(load_json(f))
    except Exception:
        continue
print(f"扩展宋词分片: {len(extra_ci)} 首 (来自 {len(ci_files)} 个文件)")

# ------------------------------------------------------------------
# 3. 指令模板
# ------------------------------------------------------------------
SHI_TEMPLATES = [
    "请写一首{genre},主题是'{topic}'",
    "请以'{topic}'为主题,创作一首{genre}",
    "帮我写一首关于{topic}的{genre}",
    "请模仿{author}的风格,写一首关于{topic}的{genre}",
    "请以'{first_line}'为首句,续写一首{genre}",
]

CI_TEMPLATES = [
    "请写一首词牌为'{cipai}'的词,主题是'{topic}'",
    "请以'{cipai}'为词牌,创作一首关于'{topic}'的词",
    "帮我填一首'{cipai}',主题是'{topic}'",
]


def guess_topic(title: str) -> str:
    """从标题中粗略提取主题词, 去掉常见的序号/杂项后缀"""
    t = re.sub(r"[（(].*?[)）]", "", title)
    t = re.sub(r"[一二三四五六七八九十0-9]+$", "", t)
    t = t.strip()
    return t if t else "咏怀"


# ------------------------------------------------------------------
# 4. 构造 Alpaca 格式样本
# ------------------------------------------------------------------
samples = []

def add_shi_samples(poem, weight=1):
    paragraphs = poem.get("paragraphs", [])
    if not paragraphs:
        return
    paragraphs = [clean(p) for p in paragraphs]
    genre = classify_shi(paragraphs)
    if genre is None:
        return
    author = clean(poem.get("author", "佚名"))
    title = clean(poem.get("title", ""))
    topic = guess_topic(title)
    output = "\n".join(paragraphs)
    first_line = paragraphs[0]

    n = weight if weight else 1
    templates = random.sample(SHI_TEMPLATES, k=min(n, len(SHI_TEMPLATES)))
    for tpl in templates:
        instruction = tpl.format(genre=genre, topic=topic, author=author, first_line=first_line)
        samples.append({
            "instruction": instruction,
            "input": "",
            "output": output,
        })


def add_ci_samples(poem, weight=1):
    paragraphs = poem.get("paragraphs", [])
    cipai = poem.get("rhythmic", "")
    if not paragraphs or not cipai:
        return
    paragraphs = [clean(p) for p in paragraphs]
    cipai = clean(cipai)
    # 词长度过滤: 太短或太长的跳过, 保证质量
    total_len = sum(len(strip_punc(p)) for p in paragraphs)
    if total_len < 10 or total_len > 120:
        return
    output = "\n".join(paragraphs)
    topic = "咏怀"  # 宋词数据中标题信息较少, 统一用泛主题, 也可按需精细化

    n = weight if weight else 1
    templates = random.sample(CI_TEMPLATES, k=min(n, len(CI_TEMPLATES)))
    for tpl in templates:
        instruction = tpl.format(cipai=cipai, topic=topic)
        samples.append({
            "instruction": instruction,
            "input": "",
            "output": output,
        })


# 高质量核心集: 多套模板 (权重更高, 反复学习)
for poem in tang300:
    add_shi_samples(poem, weight=3)
for poem in song300:
    add_ci_samples(poem, weight=2)

# 扩展集: 单套模板即可 (量大管饱, 避免样本过度膨胀)
for poem in extra_tang:
    add_shi_samples(poem, weight=1)
for poem in extra_ci:
    add_ci_samples(poem, weight=1)

print(f"\n总样本数(去重前): {len(samples)}")

# 去重 (同样的 instruction+output 只保留一条)
seen = set()
uniq_samples = []
for s in samples:
    key = (s["instruction"], s["output"])
    if key in seen:
        continue
    seen.add(key)
    uniq_samples.append(s)

print(f"总样本数(去重后): {len(uniq_samples)}")

random.shuffle(uniq_samples)
split = int(len(uniq_samples) * 0.95)
train_data = uniq_samples[:split]
val_data = uniq_samples[split:]

with open(OUT_DIR / "poetry_train.json", "w", encoding="utf-8") as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with open(OUT_DIR / "poetry_val.json", "w", encoding="utf-8") as f:
    json.dump(val_data, f, ensure_ascii=False, indent=2)

print(f"\n训练集: {len(train_data)} 条 -> {OUT_DIR / 'poetry_train.json'}")
print(f"验证集: {len(val_data)} 条 -> {OUT_DIR / 'poetry_val.json'}")

# 打印几条样例看看
print("\n===== 样例预览 =====")
for s in train_data[:3]:
    print(json.dumps(s, ensure_ascii=False, indent=2))
    print("---")
