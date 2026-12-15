"""纯文本工具：token 估算、句子切分、片段裁剪、稳定 ID。

这里的函数全部是**纯函数**（输入决定输出、无副作用），因此可以被切分器、
评估模块和测试直接复用。切分逻辑的任何 bug 都能在这一层用单测钉死。
"""

from __future__ import annotations

import hashlib
import math
import re

# 句末终止符。中文句号、问号、叹号、分号，加上英文标点和换行。
SENTENCE_TERMINATORS: frozenset[str] = frozenset("。！？!?；;…\n")

# 句内软边界：句子超长时优先在这些位置断开，避免一个 2000 字的段落被硬切
SOFT_TERMINATORS: frozenset[str] = frozenset("，,、：:")

# CJK 统一表意文字 + 扩展 A + 兼容表意 + 假名 + 谚文
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")


def is_cjk_char(ch: str) -> bool:
    return bool(_CJK_CHAR_RE.match(ch))


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数。

    为什么不用 tiktoken：token 数取决于具体模型的分词表，而本项目里
    BGE（embedding）和 LLM（生成）的分词器并不相同，装两个 tokenizer 得不偿失。
    这里只需要一个**稳定的预算口径**，用于 context 裁剪和实验的"等 token 预算"对比。
    真实成本以 LLM 返回的 ``usage`` 为准，不靠估算。

    规则：CJK 字符 1 token/字，其余字符 4 字符/token（英文单词、标点、数字的平均值）。
    """
    if not text:
        return 0
    cjk = len(_CJK_CHAR_RE.findall(text))
    return cjk + math.ceil((len(text) - cjk) / 4)


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """把片段两端空白裁掉，同时**保持偏移精确**（不改变中间内容）。

    切分器必须遵守的不变量：``chunk.text == doc.text[chunk.char_start:chunk.char_end]``。
    所以这里不返回 strip 后的字符串，而是返回收缩后的区间。
    """
    n = len(text)
    start = max(0, min(start, n))
    end = max(start, min(end, n))
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def sentence_spans(text: str, max_len: int | None = None) -> list[tuple[int, int]]:
    """按句末标点切句，返回 ``[(start, end), ...]``，区间首尾相接且覆盖全文。

    :param max_len: 单句长度上限；超长句会被进一步按软边界或硬切拆分。
                    这保证"切分单元不会超过窗口大小"，是 Sliding Window 的前置条件。

    注意：连续终止符（``"？！"``、``"……"``）会被合并成一个句子边界，
    否则会产生大量只有一个标点的碎片块。
    """
    if not text:
        return []

    spans: list[tuple[int, int]] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] in SENTENCE_TERMINATORS:
            end = i + 1
            while end < n and text[end] in SENTENCE_TERMINATORS:
                end += 1
            spans.append((start, end))
            start = end
            i = end
        else:
            i += 1
    if start < n:
        spans.append((start, n))

    if max_len is None:
        return spans

    result: list[tuple[int, int]] = []
    for s, e in spans:
        result.extend(split_oversized(text, s, e, max_len))
    return result


def split_oversized(text: str, start: int, end: int, max_len: int) -> list[tuple[int, int]]:
    """把一个超长区间切成若干段，每段 ≤ ``max_len``。

    优先在软边界（逗号、顿号、冒号）断开；退而求其次才硬切。
    搜索窗口是 ``[pos + max_len/3, pos + max_len]``，保证一定前进、不会死循环。
    """
    if end - start <= max_len:
        return [(start, end)]

    pieces: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        limit = pos + max_len
        if limit >= end:
            pieces.append((pos, end))
            break
        cut = -1
        for k in range(limit - 1, pos + max_len // 3, -1):
            if text[k] in SOFT_TERMINATORS:
                cut = k + 1
                break
        if cut <= pos:
            cut = limit
        pieces.append((pos, cut))
        pos = cut
    return pieces


def stable_id(*parts: object) -> str:
    """由若干字段生成稳定短 ID（16 位 hex）。

    用途：chunk_id 由 (doc_id, 策略, 参数, 序号, 文本) 共同决定，
    内容或位置一变 ID 就变——这使索引重建天然幂等，不会出现"新旧 chunk 混淆"。
    """
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
