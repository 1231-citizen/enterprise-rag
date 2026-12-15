"""跨模块共享的数据结构。

为什么全部用 pydantic 而不是 dataclass：
1. 管道每一层的产物都要落库 / 进 JSON / 进日志，pydantic 直接给序列化；
2. 类型和取值在**构造时**就校验，坏的 chunk 不会流到检索层；
3. FastAPI 的请求/响应模型可以直接复用。

这些模型是"契约"：检索层只认 ``Chunk``，不关心它来自 PDF 还是 Markdown。
"""

from __future__ import annotations

import bisect
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocType(str, Enum):
    PDF = "pdf"
    TXT = "txt"
    MARKDOWN = "markdown"

    @classmethod
    def from_suffix(cls, suffix: str) -> DocType:
        key = suffix.lower().lstrip(".")
        mapping = {
            "pdf": cls.PDF,
            "txt": cls.TXT,
            "text": cls.TXT,
            "md": cls.MARKDOWN,
            "markdown": cls.MARKDOWN,
        }
        if key not in mapping:
            from rag.exceptions import UnsupportedFileTypeError

            raise UnsupportedFileTypeError(f"不支持的文件类型：.{key}（支持 pdf / txt / md）")
        return mapping[key]


class Page(BaseModel):
    """一页文本在**规范化全文**中的位置。

    刻意不保存页文本本身：全文只存一份（``LoadedDocument.text``），
    页只记偏移。这样内存占用与"页数 × 平均页长"无关，且永远不会出现
    "页文本与全文不一致"这种数据错位。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_no: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_range(self) -> Page:
        if self.char_end < self.char_start:
            raise ValueError(f"page {self.page_no}: char_end < char_start")
        return self


class SectionRef(BaseModel):
    """Markdown 标题位置，用于给 chunk 打章节标签（引用时可以显示"第 3 章"）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    char_start: int = Field(ge=0)
    level: int = Field(ge=1, le=6)
    title: str


class LoadedDocument(BaseModel):
    """解析 + 清洗后的规范化文档。后续一切偏移都相对 ``text``。"""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    doc_type: DocType
    sha256: str
    text: str
    pages: list[Page]
    sections: list[SectionRef] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        return len(self.text)

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    @model_validator(mode="after")
    def _check_invariants(self) -> LoadedDocument:
        """加载器的 bug 要在这里立刻暴露，而不是等到检索结果莫名其妙。"""
        last_end = -1
        for page in self.pages:
            if page.char_start < last_end:
                raise ValueError(f"page {page.page_no} 与前页重叠或乱序")
            if page.char_end > len(self.text):
                raise ValueError(f"page {page.page_no} 越界：{page.char_end} > {len(self.text)}")
            last_end = page.char_end
        for section in self.sections:
            if section.char_start > len(self.text):
                raise ValueError(f"section 越界：{section.title!r}")
        return self

    def page_at(self, offset: int) -> Page:
        """返回包含该字符偏移的页（偏移落在页间分隔符上时归前一页）。"""
        if not self.pages:
            raise ValueError("文档没有任何页")
        offset = max(0, min(offset, len(self.text) - 1))
        starts = [p.char_start for p in self.pages]
        idx = bisect.bisect_right(starts, offset) - 1
        return self.pages[max(idx, 0)]

    def slice(self, start: int, end: int) -> str:
        return self.text[start:end]

    def section_at(self, offset: int) -> str | None:
        """返回该偏移之前最近的标题（Markdown 专用，其余类型返回 None）。"""
        if not self.sections:
            return None
        starts = [s.char_start for s in self.sections]
        idx = bisect.bisect_right(starts, offset) - 1
        return self.sections[max(idx, 0)].title if idx >= 0 else None


class Chunk(BaseModel):
    """检索与引用的最小单位。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    doc_id: str
    filename: str
    doc_type: DocType
    chunk_index: int = Field(ge=0)
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    page_no: int = Field(ge=1)
    page_end: int = Field(ge=1)
    token_count: int = Field(ge=0)
    strategy: str
    size: int
    overlap: int
    section: str | None = None

    @property
    def n_chars(self) -> int:
        return len(self.text)

    def citation(self) -> str:
        """人读的引用标签，例如 ``员工手册.pdf 第 3 页``。"""
        if self.page_end != self.page_no:
            return f"{self.filename} 第 {self.page_no}-{self.page_end} 页"
        return f"{self.filename} 第 {self.page_no} 页"


class IngestResult(BaseModel):
    """一次文档处理的统计结果，给 CLI / API / 评估报告共用。"""

    model_config = ConfigDict(extra="forbid")

    filename: str
    doc_id: str
    doc_type: DocType
    n_chars: int
    n_pages: int
    n_chunks: int
    n_dropped: int
    avg_chunk_chars: float
    min_chunk_chars: int
    max_chunk_chars: int
    strategy: str
    elapsed_ms: int
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class Hit(BaseModel):
    """一次检索的结果视图（带分数、名次、来源）。

    字段与 ``Chunk`` 有重叠是故意的：``Chunk`` 是存储层的事实，
    ``Hit`` 是“某次查询在某个时刻看到的它”。硬合并会让 ``Chunk``
    长出与存储无关的字段（分数、名次、来源），以后再换存储就缠不清了。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    doc_id: str
    filename: str
    doc_type: DocType
    page_no: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section: str | None = None
    text: str
    score: float
    rank: int = Field(ge=1, description="过滤后的名次，从 1 开始；MRR 直接用 1/rank")
    source: str = Field(description="dense / sparse / fused / rerank")

    @classmethod
    def from_chunk(
        cls, chunk: Chunk, *, score: float, rank: int, source: str
    ) -> "Hit":
        return cls(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            filename=chunk.filename,
            doc_type=chunk.doc_type,
            page_no=chunk.page_no,
            page_end=chunk.page_end,
            section=chunk.section,
            text=chunk.text,
            score=float(score),
            rank=rank,
            source=source,
        )

    def citation(self) -> str:
        """与 ``Chunk.citation()`` 保持一致的展示格式。"""
        if self.page_end != self.page_no:
            return f"{self.filename} 第 {self.page_no}-{self.page_end} 页"
        return f"{self.filename} 第 {self.page_no} 页"


class RetrievalTimings(BaseModel):
    """各阶段耗时（毫秒），直接进性能报告。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_embed_ms: int = 0
    search_ms: int = 0
    fetch_ms: int = 0
    total_ms: int = 0


class RetrievalResult(BaseModel):
    """一次检索的完整结果。"""

    model_config = ConfigDict(extra="forbid")

    hits: list[Hit] = Field(default_factory=list)
    timings: RetrievalTimings = Field(default_factory=RetrievalTimings)
    #: 索引实际返回的候选数（过滤前），用于诊断“召回不够”还是“阈值太严”
    total_scanned: int = 0


class Citation(BaseModel):
    """答案里一个 ``[n]`` 标记对应的来源。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    marker: int = Field(ge=1)
    chunk_id: str
    filename: str
    page_no: int
    page_end: int
    snippet: str = ""

    def label(self) -> str:
        if self.page_end != self.page_no:
            return f"{self.filename} 第 {self.page_no}-{self.page_end} 页"
        return f"{self.filename} 第 {self.page_no} 页"


class Usage(BaseModel):
    """Token 用量（成本核算与限流依据）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Answer(BaseModel):
    """一次 RAG 问答的完整结果。"""

    model_config = ConfigDict(extra="forbid")

    question: str
    text: str
    citations: list[Citation] = Field(default_factory=list)
    used_chunk_ids: list[str] = Field(default_factory=list)
    refused: bool = False
    #: 模型给出了引用了不存在编号的情况；非空意味着生成违规
    invalid_markers: list[int] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model: str = ""
    context_tokens: int = 0
    timings: dict[str, int] = Field(default_factory=dict)
