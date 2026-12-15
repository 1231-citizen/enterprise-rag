"""带重排的检索：先召回 N 条，再用 cross-encoder 重新排序取 K 条。

这一层是"两阶段检索"的胶水，重点在**参数语义**：

- ``top_n``：交给重排器的候选数。它直接决定延迟（N 次前向），
  也决定上限（重排只能改善已有候选的排序，**召回没进来的永远进不来**）。
- ``top_k``：最终返回数。
- ``threshold``：作用在**重排分数**上（sigmoid 后是 0–1），与余弦阈值不是一回事。

所以"上 rerank"这个动作的收益，必须和"召回池 N"一起看：
N 太小，重排没有素材；N 太大，延迟线性上涨而收益递减。
"""

from __future__ import annotations

import time

from rag.exceptions import RetrievalError
from rag.logging import get_logger
from rag.rerank.base import Reranker
from rag.schemas import RetrievalResult, RetrievalTimings

logger = get_logger(__name__)


class RerankedRetriever:
    """召回 + 重排的两阶段检索。"""

    source = "rerank"

    def __init__(
        self,
        base,
        reranker: Reranker,
        *,
        top_n: int = 20,
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> None:
        if top_n <= 0:
            raise RetrievalError(f"top_n 必须为正数，收到 {top_n}")
        if top_k <= 0:
            raise RetrievalError(f"top_k 必须为正数，收到 {top_k}")

        self._base = base
        self._reranker = reranker
        self.top_n = int(top_n)
        self.top_k = int(top_k)
        self.threshold = float(threshold)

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

        limit = self.top_k if top_k is None else int(top_k)
        if limit <= 0:
            raise RetrievalError(f"top_k 必须为正数，收到 {limit}")
        floor = self.threshold if threshold is None else float(threshold)

        started = time.perf_counter()
        candidates = self._base.retrieve(cleaned, top_k=self.top_n)
        recalled_at = time.perf_counter()

        if not candidates.hits:
            return RetrievalResult(
                hits=[],
                timings=RetrievalTimings(
                    query_embed_ms=candidates.timings.query_embed_ms,
                    search_ms=candidates.timings.search_ms,
                    fetch_ms=candidates.timings.fetch_ms,
                    total_ms=_ms(started, recalled_at),
                ),
                total_scanned=0,
            )

        reranked = self._reranker.rerank(cleaned, candidates.hits)
        reranked_at = time.perf_counter()

        kept = [hit for hit in reranked if hit.score >= floor][:limit]
        hits = [
            hit.model_copy(update={"rank": rank, "source": self.source})
            for rank, hit in enumerate(kept, start=1)
        ]

        return RetrievalResult(
            hits=hits,
            timings=RetrievalTimings(
                query_embed_ms=candidates.timings.query_embed_ms,
                search_ms=candidates.timings.search_ms + _ms(recalled_at, reranked_at),
                fetch_ms=candidates.timings.fetch_ms,
                total_ms=_ms(started, reranked_at),
            ),
            total_scanned=len(candidates.hits),
        )

    def describe(self) -> dict[str, object]:
        base_info = getattr(self._base, "describe", lambda: {})()
        return {
            "type": "rerank",
            "top_n": self.top_n,
            "top_k": self.top_k,
            "threshold": self.threshold,
            "reranker": getattr(self._reranker, "model_id", "unknown"),
            "base": base_info,
        }


def _ms(started: float, finished: float) -> int:
    return int((finished - started) * 1000)
