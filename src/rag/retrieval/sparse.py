"""Sparse 检索：BM25 关键词检索。

与 Dense 的结构对齐（同样返回 ``Hit``、同样记录 ``timings``），
但**分数含义完全不同**：BM25 分数无上界，与余弦不可比。
这不是缺陷，而是后面必须用 RRF（只用名次、不用分数）融合的根本原因。

索引来源是 SQLite 里的 chunk（按版本过滤），而不是另存一份倒排文件：
倒排索引可以从 chunk 文本**确定性重建**，另存一份只会多一个需要校验一致性的产物。
代价是启动时要做一次全量分词（本语料 6 条，毫秒级；十万级约几秒，可接受）。
"""

from __future__ import annotations

import time

from rag.exceptions import RetrievalError
from rag.logging import get_logger
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.tokenizer import Tokenizer
from rag.schemas import Hit, RetrievalResult, RetrievalTimings
from rag.storage.chunk_store import ChunkStore

logger = get_logger(__name__)


def _ms(started: float, finished: float) -> int:
    return int((finished - started) * 1000)


class SparseRetriever:
    """基于 BM25 的关键词检索。"""

    source = "sparse"

    def __init__(
        self,
        chunk_store: ChunkStore,
        *,
        version: str,
        tokenizer: Tokenizer,
        top_k: int = 20,
        min_score: float = 0.0,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if top_k <= 0:
            raise RetrievalError(f"top_k 必须为正数，收到 {top_k}")
        if not version:
            raise RetrievalError("version 不能为空")

        self._chunks = chunk_store
        self._version = version
        self._tokenizer = tokenizer
        self.top_k = int(top_k)
        self.min_score = float(min_score)
        self._k1 = float(k1)
        self._b = float(b)

        self._index: BM25Index | None = None
        self.build_ms: int = 0

    # ------------------------------------------------------------------ #
    # 构建
    # ------------------------------------------------------------------ #
    def build(self) -> int:
        """从 SQLite 读出该版本的 chunk 并建倒排索引，返回文档数。"""
        started = time.perf_counter()
        chunks = self._chunks.get_version_chunks(self._version)
        index = BM25Index(tokenizer=self._tokenizer, k1=self._k1, b=self._b)
        count = index.build(
            [chunk.chunk_id for chunk in chunks], [chunk.text for chunk in chunks]
        )
        self._index = index
        self.build_ms = _ms(started, time.perf_counter())
        logger.info(
            "BM25 索引就绪 | %s 条 | 词表 %s | avgdl=%.1f | %s ms",
            count,
            index.vocabulary_size,
            index.avgdl,
            self.build_ms,
        )
        return count

    def _ensure_built(self) -> BM25Index:
        if self._index is None:
            self.build()
        assert self._index is not None
        return self._index

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> RetrievalResult:
        cleaned = (query or "").strip()
        if not cleaned:
            raise RetrievalError("查询不能为空")

        k = self.top_k if top_k is None else int(top_k)
        if k <= 0:
            raise RetrievalError(f"top_k 必须为正数，收到 {k}")
        limit = self.min_score if threshold is None else float(threshold)

        index = self._ensure_built()
        started = time.perf_counter()
        # 分词也算在检索耗时里：它确实是每次查询都要付的成本
        scored = index.search(cleaned, k)
        searched_at = time.perf_counter()

        ids = [chunk_id for chunk_id, _ in scored]
        chunks = self._chunks.get_chunks(self._version, ids) if ids else {}
        fetched_at = time.perf_counter()

        hits: list[Hit] = []
        missing = 0
        for chunk_id, score in scored:
            if score < limit:
                continue
            chunk = chunks.get(chunk_id)
            if chunk is None:
                missing += 1
                continue
            hits.append(
                Hit.from_chunk(
                    chunk, score=score, rank=len(hits) + 1, source=self.source
                )
            )

        if missing:
            logger.warning("有 %s 个 BM25 结果的 chunk 元数据缺失，已跳过", missing)

        return RetrievalResult(
            hits=hits,
            timings=RetrievalTimings(
                # 稀疏检索不需要 embedding，这项恒为 0
                query_embed_ms=0,
                search_ms=_ms(started, searched_at),
                fetch_ms=_ms(searched_at, fetched_at),
                total_ms=_ms(started, fetched_at),
            ),
            total_scanned=len(scored),
        )

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    def describe(self) -> dict[str, object]:
        stats = self._index.stats() if self._index is not None else {}
        return {
            "type": "sparse",
            "version": self._version,
            "top_k": self.top_k,
            "min_score": self.min_score,
            "build_ms": self.build_ms,
            **stats,
        }
