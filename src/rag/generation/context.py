"""上下文组装：把检索结果变成"带编号、受预算约束"的参考资料。

两个边界必须显式处理：

1. **预算**：LLM 的上下文窗口是有限的，超了要么报错要么被截断。
   这里按 token 估算逐块装入，装不下就丢弃并在 ``dropped`` 里记账。
2. **至少一条**：如果连第一条都超预算，就截断它而不是返回空上下文——
   否则模型会在"没有资料"的情况下自由发挥，这是幻觉的最大来源。

编号 ``[1][2]`` 在这里生成，答案里的引用就按这个编号解析。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from rag.schemas import Hit
from rag.text_utils import estimate_tokens

#: 单块被截断时追加的提示，避免模型把半句话当完整依据
TRUNCATION_SUFFIX = "…（本段后文被截断）"


@dataclass(frozen=True)
class ContextBlock:
    marker: int
    hit: Hit
    text: str
    tokens: int


@dataclass
class BuiltContext:
    blocks: list[ContextBlock] = field(default_factory=list)
    dropped: int = 0
    total_tokens: int = 0
    build_ms: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.blocks

    def markers(self) -> list[int]:
        return [block.marker for block in self.blocks]


def _truncate_to_tokens(
    text: str, max_tokens: int, counter: Callable[[str], int]
) -> str:
    """按 token 预算截断文本（近似：按字符比例收缩，再二分校正）。"""
    if counter(text) <= max_tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if counter(text[:middle]) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + TRUNCATION_SUFFIX


def build_context(
    hits: Sequence[Hit],
    *,
    max_tokens: int = 3000,
    counter: Callable[[str], int] = estimate_tokens,
) -> BuiltContext:
    """按预算组装参考资料。

    :param max_tokens: 参考资料部分的总预算（不含 prompt 其它部分）
    """
    started = time.perf_counter()
    blocks: list[ContextBlock] = []
    used = 0
    dropped = 0
    seen: set[str] = set()

    for hit in hits:
        if not hit.text.strip():
            dropped += 1
            continue
        if hit.chunk_id in seen:  # 不同检索器可能重复给出同一块
            continue
        seen.add(hit.chunk_id)

        marker = len(blocks) + 1
        cost = counter(hit.text)

        if used + cost <= max_tokens:
            blocks.append(
                ContextBlock(marker=marker, hit=hit, text=hit.text, tokens=cost)
            )
            used += cost
            continue

        if not blocks:
            # 第一条都装不下：截断它，保证模型至少有一条依据。
            # 后缀也算 token，所以先把它从预算里扣掉，否则会超预算。
            suffix_tokens = counter(TRUNCATION_SUFFIX)
            budget = max(1, max_tokens - suffix_tokens)
            trimmed = _truncate_to_tokens(hit.text, budget, counter)
            blocks.append(
                ContextBlock(
                    marker=marker, hit=hit, text=trimmed, tokens=counter(trimmed)
                )
            )
            used += blocks[-1].tokens
            continue

        dropped += 1

    return BuiltContext(
        blocks=blocks,
        dropped=dropped,
        total_tokens=used,
        build_ms=int((time.perf_counter() - started) * 1000),
    )
