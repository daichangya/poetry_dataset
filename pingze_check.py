# -*- coding: utf-8 -*-
"""
简易格律校验脚本
功能: 检查一首诗的字数/句数是否符合五绝/七绝/五律/七律的基本格式,并给出押韵提示。
说明: 这是一个基础版本(不含完整平水韵平仄表,声调判断用 pypinyin 粗略估算),
      用于给模型生成结果做初步把关。要做到严格合规,建议后续接入完整平水韵字表。
用法: python pingze_check.py "床前明月光，疑是地上霜。举头望明月，低头思故乡。"
"""

import re
import sys

try:
    from pypinyin import pinyin, Style
except ImportError:
    print("请先安装 pypinyin: pip install pypinyin --break-system-packages")
    sys.exit(1)

PUNCS = "，。！？、；：""''（）《》〈〉,.!?;:()<>"


def split_lines(text: str):
    parts = re.split(f"[{re.escape(PUNCS)}]", text)
    return [p for p in parts if p.strip()]


def get_tone(char: str) -> str:
    """粗略判断一个字的平仄: 阴平/阳平(1,2声)算平, 上声/去声(3,4声)算仄
    注意: 这是按现代普通话声调简化判断的, 和古代平水韵有出入(比如很多古入声字
    在普通话里变成了平声), 只能作为粗略参考, 不能替代专业平水韵校验。"""
    result = pinyin(char, style=Style.TONE3)
    if not result or not result[0]:
        return "?"
    tone_str = result[0][0]
    tone_num = tone_str[-1] if tone_str[-1].isdigit() else "5"
    if tone_num in ("1", "2"):
        return "平"
    if tone_num in ("3", "4"):
        return "仄"
    return "轻声"


def check_poem(text: str):
    lines = split_lines(text)
    n = len(lines)
    lens = set(len(l) for l in lines)

    print(f"共 {n} 句")
    if len(lens) != 1:
        print(f"⚠️ 各句字数不统一: {[len(l) for l in lines]}")
        return
    char_len = lens.pop()

    genre_map = {
        (5, 4): "五言绝句", (7, 4): "七言绝句",
        (5, 8): "五言律诗", (7, 8): "七言律诗",
    }
    genre = genre_map.get((char_len, n))
    if genre:
        print(f"✅ 字数句数符合: {genre}")
    else:
        print(f"⚠️ 字数句数为 {char_len}言{n}句, 不符合常见绝句/律诗格式")

    # 押韵检查: 偶数句尾字韵母是否一致 (粗略, 用拼音韵母比较)
    even_lines = [lines[i] for i in range(1, n, 2)]
    finals = []
    for l in even_lines:
        last_char = l[-1]
        py = pinyin(last_char, style=Style.FINALS)
        finals.append(py[0][0] if py and py[0] else "?")
    print(f"偶数句尾字: {[l[-1] for l in even_lines]}  韵母: {finals}")
    if len(set(finals)) == 1:
        print("✅ 偶数句押韵一致(按现代拼音粗略判断)")
    else:
        print("⚠️ 偶数句韵母不完全一致,可能出韵(注意: 古音/平水韵与现代拼音有差异,仅供参考)")

    # 逐句平仄展示
    print("\n逐句平仄(现代读音粗略估算,仅供参考):")
    for l in lines:
        tones = [get_tone(c) for c in l]
        print(f"  {l}  ->  {' '.join(tones)}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = sys.argv[1]
    else:
        text = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"
    check_poem(text)
