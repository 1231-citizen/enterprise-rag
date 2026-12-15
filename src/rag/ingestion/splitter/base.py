"""切分器基类。

设计要点：子类**只负责产生区间** ``[(start, end), ...]``，
把区间变成 ``Chunk``（页码、token 数、章节、ID）由基类统一完成。
这样三种策略的差异被压缩成一个纯函数，既好学也好测。

必须始终成立的不变量（由测试钉死）::

    chunk.text == document.text[chunk.char_start:chunk.char_end]
    chunk.page_no == document.page_at(chunk.char_start).page_no

只要这条成立，后面的引用页码、金标准字符区间、badcase 定位都不会错。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import ClassVar

from rag.exceptions import SplitterError
from rag.schemas import Chunk, LoadedDocument
from rag.text_utils import estimate_tokens, stable_id, trim_span

#: 与 config/settings.yaml 的默认值保持一致
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", "。", "！", "？", "；", "，", " ", "")


class BaseSplitter(ABC):
    """所有切分策略的父类。"""

    name: ClassVar[str] = "base"

    def __init__(
        self,
        size: int,
        overlap: int,
        *,
        min_chunk_chars: int = 20,
        separators: Sequence[str] | None = None,
    ) -> None:
        if size <= 0:
            raise SplitterError(f"size 必须为正数，收到 {size}")
        if overlap < 0:
            raise SplitterError(f"overlap 不能为负，收到 {overlap}")
        if overlap >= size:
            raise SplitterError(f"overlap({overlap}) 必须小于 size({size})")

        self.size = int(size)
        self.overlap = int(overlap)
        self.min_chunk_chars = int(min_chunk_chars)
        self.separators: tuple[str, ...] = tuple(separators) if separators else DEFAULT_SEPARATORS

        #: 最近一次 split 中被丢弃的过短片段数。切分器应"一次文档一个实例"，
        #: 不要跨文档复用，否则这个统计会被覆盖。
        self.last_dropped: int = 0

    # ------------------------------------------------------------------ #
    # 子类实现
    # ------------------------------------------------------------------ #
    @abstractmethod
    def _spans(self, document: LoadedDocument) -> list[tuple[int, int]]:
        """返回切分区间列表（字符偏移，闭开区间）。"""

    # ------------------------------------------------------------------ #
    # 公共流程
    # ------------------------------------------------------------------ #
    def split(self, document: LoadedDocument) -> list[Chunk]:
        """把文档切成 chunk 列表。"""
        text = document.text
        if not text:
            self.last_dropped = 0
            return []

        spans = self._normalize_spans(text, self._spans(document))
        total = len(spans)
        chunks: list[Chunk] = []
        dropped = 0

        for start, end in spans:
            length = end - start
            # 只有"唯一一块"时才保留过短内容，避免整篇文档被丢空
            if length < self.min_chunk_chars and total > 1:
                dropped += 1
                continue
            chunks.append(self._make_chunk(document, start, end, len(chunks)))

        if dropped:
            from rag.logging import get_logger

            get_logger(__name__).debug(
                "丢弃 %s 个过短片段（<%s 字符）", dropped, self.min_chunk_chars
            )
        self.last_dropped = dropped
        return chunks

    def _normalize_spans(
        self, text: str, spans: Iterable[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """裁剪空白、去重、校验单调性。

        单调性检查不是洁癖：一旦区间乱序，``chunk_index`` 就和文档顺序脱节，
        RRF 融合与"相邻块扩展"都会跟着错，而这类 bug 极难从结果反推。
        """
        normalized: list[tuple[int, int]] = []
        for raw_start, raw_end in spans:
            start, end = trim_span(text, raw_start, raw_end)
            if end <= start:
                continue
            if normalized:
                prev_start, prev_end = normalized[-1]
                if (start, end) == (prev_start, prev_end):
                    continue
                if start < prev_start:
                    raise SplitterError(
                        f"{self.name} 产出的区间非单调：{start} < {prev_start}，切分逻辑有 bug"
                    )
            normalized.append((start, end))
        return normalized

    def _make_chunk(
        self, document: LoadedDocument, start: int, end: int, index: int
    ) -> Chunk:
        text = document.text[start:end]
        page_start = document.page_at(start)
        page_end = document.page_at(max(start, end - 1))
        chunk_id = "c_" + stable_id(
            document.doc_id, self.name, self.size, self.overlap, index, text
        )
        return Chunk(
            chunk_id=chunk_id,
            doc_id=document.doc_id,
            filename=document.filename,
            doc_type=document.doc_type,
            chunk_index=index,
            text=text,
            char_start=start,
            char_end=end,
            page_no=page_start.page_no,
            page_end=page_end.page_no,
            token_count=estimate_tokens(text),
            strategy=self.name,
            size=self.size,
            overlap=self.overlap,
            section=document.section_at(start),
        )

    def describe(self) -> dict[str, int | str]:
        """写进日志与实验记录的参数摘要。"""
        return {
            "strategy": self.name,
            "size": self.size,
            "overlap": self.overlap,
            "min_chunk_chars": self.min_chunk_chars,
        }
