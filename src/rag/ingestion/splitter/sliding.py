"""Sliding Window Chunking：按句子装箱 + 固定步长滑动。

与 Recursive 的区别（这是面试里最容易讲不清的一点）：

- **Recursive 是自顶向下分治**：先按段落切，超长才降级到句子、逗号、硬切。
  块长不固定（只要 ≤ size），句子的"完整性"是尽力而为。
- **Sliding 是自底向上装箱**：先把全文切成句子，再按顺序把句子装进窗口，
  窗口满了就输出，然后**回退 overlap 个字符**继续装。
  每个块都由完整句子组成，代价是块长波动更大（最后一句装不下就留到下一块）。

先切句再装箱还有一个副产品：块与块之间的重叠**总是从一个句子开头开始**，
不会出现"上一块结尾半句话、下一块开头接着半句话"的割裂感。
"""

from __future__ import annotations

from rag.ingestion.splitter.base import BaseSplitter
from rag.schemas import LoadedDocument
from rag.text_utils import sentence_spans


class SlidingWindowSplitter(BaseSplitter):
    name = "sliding"

    def _spans(self, document: LoadedDocument) -> list[tuple[int, int]]:
        text = document.text
        if not text:
            return []

        # max_len=size 保证"单个句子不会超过窗口"，否则装箱会永远装不进
        units = sentence_spans(text, max_len=self.size)
        if not units:
            return []

        spans: list[tuple[int, int]] = []
        n = len(units)
        i = 0
        while i < n:
            window_start = units[i][0]
            j = i
            while j < n and units[j][1] - window_start <= self.size:
                j += 1
            if j == i:  # 理论上不可达（sentence_spans 已保证单句 ≤ size），留作防御
                j = i + 1

            window_end = units[j - 1][1]
            spans.append((window_start, window_end))

            if j >= n:
                break

            # 回退 overlap：找到第一个"结尾仍在 overlap 区域之外"的句子
            target = window_end - self.overlap
            k = i
            while k < j and units[k][1] <= target:
                k += 1
            i = max(k, i + 1)  # 保证前进，杜绝死循环

        return spans
