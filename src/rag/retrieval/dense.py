"""Dense 检索：query → 向量 → FAISS → 元数据 → Hit。

这一层只做**编排**，不做算法：不负责编码（Embedder）、不负责相似度计算（VectorStore）、
不负责元数据存储（ChunkStore）。它的价值是把三者串起来，并把"分数、名次、来源"
这些检索语义固定下来——后面的 Hybrid 与 Reranker 都返回同一种 ``Hit``，
上层（生成、评估、API）才不需要为每种检索器写一套分支。
"""

from __future__ import annotations

import time

from rag.embeddings.base import Embedder
from rag.exceptions import RetrievalError
from rag.logging import get_logger
from rag.schemas import Hit, RetrievalResult, RetrievalTimings
from rag.storage.chunk_store import ChunkStore
from rag.storage.vector_store.base import VectorStore

logger = get_logger(__name__)


def _ms(started: float, finished: float) -> int:
    return int((finished - started) * 1000)


class DenseRetriever:
    """基于向量相似度的检索器。"""

    source = "dense"

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        chunk_store: ChunkStore,
        *,
        version: str,
        top_k: int = 20,
        threshold: float = 0.0,
    ) -> None:
        if top_k <= 0:
            raise RetrievalError(f"top_k 必须为正数，收到 {top_k}")
        if not version:
            raise RetrievalError("version 不能为空：检索需要知道读哪个版本的 chunk 元数据")

        self._embedder = embedder
        self._store = store
        self._chunks = chunk_store
        self._version = version
        self.top_k = int(top_k)
        self.threshold = float(threshold)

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
        """执行一次 Dense 检索。

        :param top_k: 覆盖默认召回数
        :param threshold: 覆盖默认相似度下限；**分数低于阈值的候选被丢弃**
        :raises RetrievalError: 查询为空
        """
        cleaned = (query or "").strip()
        if not cleaned:
            raise RetrievalError("查询不能为空")

        k = self.top_k if top_k is None else int(top_k)
        if k <= 0:
            raise RetrievalError(f"top_k 必须为正数，收到 {k}")
        limit = self.threshold if threshold is None else float(threshold)

        started = time.perf_counter()
        vector = self._embedder.encode_query(cleaned)
        embedded_at = time.perf_counter()

        groups = self._store.search(vector, k)
        searched_at = time.perf_counter()

        candidates = groups[0] if groups else []
        ids = [item.id for item in candidates]
        # 一次批量主键查询，而不是按 id 循环查库
        chunks = self._chunks.get_chunks(self._version, ids) if ids else {}
        fetched_at = time.perf_counter()

        hits: list[Hit] = []
        missing = 0
        for candidate in candidates:
            if candidate.score < limit:
                continue
            chunk = chunks.get(candidate.id)
            if chunk is None:
                # 索引里有、库里没有 = 数据不一致。跳过并告警，不让整次检索失败。
                missing += 1
                continue
            hits.append(
                Hit.from_chunk(
                    chunk,
                    score=candidate.score,
                    rank=len(hits) + 1,
                    source=self.source,
                )
            )

        if missing:
            logger.warning(
                "有 %s 个检索结果的 chunk 元数据缺失（索引与 SQLite 不一致），已跳过", missing
            )

        return RetrievalResult(
            hits=hits,
            timings=RetrievalTimings(
                query_embed_ms=_ms(started, embedded_at),
                search_ms=_ms(embedded_at, searched_at),
                fetch_ms=_ms(searched_at, fetched_at),
                total_ms=_ms(started, fetched_at),
            ),
            total_scanned=len(candidates),
        )

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    def describe(self) -> dict[str, object]:
        return {
            "type": "dense",
            "version": self._version,
            "top_k": self.top_k,
            "threshold": self.threshold,
            "index_vectors": self._store.n_vectors,
            "embedding_model": self._embedder.model_id,
            "dim": self._embedder.dim,
        }
