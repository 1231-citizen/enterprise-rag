"""Fixed-size Chunking：按固定字符数硬切。

特点：块长最均匀、实现最便宜、索引体积可精确预估；
代价是**完全不看语义边界**，可能把一个句子、甚至一个数字和它的单位劈开。

它是所有实验的"下限基线"：如果某个更聪明的策略不能在指标上超过它，
那这个策略带来的复杂度就是不必要的——这正是面试里"为什么用递归切分"的正确答法。
"""

from __future__ import annotations

from rag.ingestion.splitter.base import BaseSplitter
from rag.schemas import LoadedDocument


class FixedSizeSplitter(BaseSplitter):
    name = "fixed"

    def _spans(self, document: LoadedDocument) -> list[tuple[int, int]]:
        text = document.text
        n = len(text)
        if n == 0:
            return []
        if n <= self.size:
            return [(0, n)]

        step = self.size - self.overlap
        spans: list[tuple[int, int]] = []
        position = 0
        while True:
            end = min(position + self.size, n)
            spans.append((position, end))
            if end >= n:
                break
            position += step
        return spans
