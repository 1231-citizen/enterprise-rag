"""Recursive Character Text Splitting：按分隔符优先级自顶向下递归。

思路是"分治"：
1. 先用最粗的分隔符（空行 = 段落）切；
2. 某一段仍然超长，就用下一级分隔符（换行 = 行）继续切；
3. 再超长就用句号 / 问号 / 分号 / 逗号 / 空格；
4. 全都不行才硬切。

然后把相邻的小片段**贪心合并**到接近 ``size``，再按 ``overlap`` 回退窗口起点。

与 LangChain 的 ``RecursiveCharacterTextSplitter`` 的差异（面试可讲）：
- 合并阶段判断的是 ``end - 当前块起点 <= size``，因为起点已被 overlap 回退过，
  所以**最终块长仍然 ≤ size**，LangChain 的 overlap 会让实际块长超过 size；
- overlap 的起点会向**前**吸附到最近的句末标点（最多 40 字符），
  避免新块从半个句子中间开始。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from rag.ingestion.splitter.base import BaseSplitter
from rag.schemas import LoadedDocument
from rag.text_utils import SENTENCE_TERMINATORS

#: overlap 起点向后吸附句末标点时的最大搜索距离
_BOUNDARY_LOOKAHEAD = 40


class RecursiveSplitter(BaseSplitter):
    name = "recursive"

    # ------------------------------------------------------------------ #
    # 第一步：自顶向下切出"不超过 size 的原子片段"
    # ------------------------------------------------------------------ #
    def _cut(
        self,
        text: str,
        start: int,
        end: int,
        separators: Sequence[str],
    ) -> list[tuple[int, int]]:
        if end - start <= self.size:
            return [(start, end)]

        for index, separator in enumerate(separators):
            if separator == "":
                break  # "" 是哨兵，表示"不再找分隔符，直接硬切"
            if text.find(separator, start, end) == -1:
                continue
            pieces = self._split_on(text, start, end, separator)
            remaining = separators[index + 1 :]
            result: list[tuple[int, int]] = []
            for piece_start, piece_end in pieces:
                if piece_end - piece_start <= self.size:
                    result.append((piece_start, piece_end))
                else:
                    result.extend(self._cut(text, piece_start, piece_end, remaining))
            return result

        return self._hard_cut(start, end)

    @staticmethod
    def _split_on(text: str, start: int, end: int, separator: str) -> list[tuple[int, int]]:
        """按分隔符切分，**分隔符留在前一片的末尾**（保留句号，语义更完整）。"""
        pieces: list[tuple[int, int]] = []
        cursor = start
        while cursor < end:
            hit = text.find(separator, cursor, end)
            if hit == -1:
                pieces.append((cursor, end))
                break
            cut = hit + len(separator)
            pieces.append((cursor, cut))
            cursor = cut
        return pieces

    def _hard_cut(self, start: int, end: int) -> list[tuple[int, int]]:
        return [(i, min(i + self.size, end)) for i in range(start, end, self.size)]

    # ------------------------------------------------------------------ #
    # 第二步：贪心合并 + overlap 回退
    # ------------------------------------------------------------------ #
    def _merge(self, text: str, pieces: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        """把原子片段合并成不超过 ``size`` 的块。

        难点在于 overlap：回退窗口起点后，剩余容量会变小，下一个片段如果放不进去，
        **必须把它从中间切开**，否则块长会超过 ``size``。
        这里用一个待处理队列实现，避免递归或反复回溯。
        """
        if not pieces:
            return []

        queue = deque(pieces)
        spans: list[tuple[int, int]] = []
        chunk_start = chunk_end = -1
        has_current = False

        while queue:
            piece_start, piece_end = queue.popleft()

            if not has_current:
                chunk_start, chunk_end = piece_start, piece_end
                has_current = True
                continue

            if piece_end - chunk_start <= self.size:
                chunk_end = piece_end
                continue

            spans.append((chunk_start, chunk_end))

            next_start = self._overlap_start(text, chunk_start, chunk_end)
            next_start = min(next_start, piece_start)  # 不越过下一片起点
            if next_start <= chunk_start:  # 保证严格前进
                next_start = piece_start

            capacity = self.size - (chunk_end - next_start)
            if capacity <= 0:
                # 防御：overlap 吃满整个窗口时放弃重叠，优先保证能前进
                next_start = piece_start
                capacity = self.size

            cut = min(piece_start + capacity, piece_end)
            chunk_start, chunk_end = next_start, cut
            if cut < piece_end:
                # 片段被切开，剩余部分回队列继续处理
                queue.appendleft((cut, piece_end))

        if has_current:
            spans.append((chunk_start, chunk_end))
        return spans

    def _overlap_start(self, text: str, start: int, end: int) -> int:
        """回退 ``overlap`` 个字符，并尽量吸附到句末标点之后。"""
        if self.overlap <= 0:
            return end

        target = max(start + 1, end - self.overlap)
        limit = min(end, target + _BOUNDARY_LOOKAHEAD)
        for position in range(target, limit):
            if text[position] in SENTENCE_TERMINATORS:
                return position + 1
        return target

    def _spans(self, document: LoadedDocument) -> list[tuple[int, int]]:
        text = document.text
        if not text:
            return []
        pieces = self._cut(text, 0, len(text), self.separators)
        return self._merge(text, pieces)
