"""Hybrid 检索：两路召回 + 融合。

结构上它不重新编码、不重新查库——两路检索各自返回带元数据的 ``Hit``，
融合只操作 ``chunk_id`` 与分数。这样"融合"是一个纯函数，
可以单独测试、也可以在不改检索器的情况下换算法。

**分数的语义在这里变了**：融合结果的 ``score`` 是 RRF 分数（量级约 0.01–0.03）
或归一化后的加权分（0–1），**与余弦不可比**。
所以这个类不做余弦阈值过滤——阈值应该在单路检索里生效（Dense 有 threshold，
Sparse 有 min_score），融合层只负责排序与截断。
"""

from __future__ import annotations

import time

from rag.exceptions import RetrievalError
from rag.logging import get_logger
from rag.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion, weighted_fusion
from rag.schemas import Hit, RetrievalResult, RetrievalTimings

logger = get_logger(__name__)


class HybridRetriever:
    """Dense + Sparse 融合检索。"""

    source = "fused"

    def __init__(
        self,
        dense,
        sparse,
        *,
        fusion: str = "rrf",
        rrf_k: int = DEFAULT_RRF_K,
        alpha: float = 0.5,
        top_k: int = 10,
    ) -> None:
        if fusion not in {"rrf", "weighted"}:
            raise RetrievalError(f"未知的融合方式：{fusion!r}（可选：rrf / weighted）")
        if top_k <= 0:
            raise RetrievalError(f"top_k 必须为正数，收到 {top_k}")
        if not 0.0 <= alpha <= 1.0:
            raise RetrievalError(f"alpha 必须在 [0,1]，收到 {alpha}")

        self._dense = dense
        self._sparse = sparse
        self.fusion = fusion
        self.rrf_k = int(rrf_k)
        self.alpha = float(alpha)
        self.top_k = int(top_k)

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
        """两路各召回 N 条，融合后返回前 ``top_k``。

        ``threshold`` 在这里**不生效**（融合分数与单路分数不可比），
        需要过滤请配置单路检索器自己的阈值。
        """
        cleaned = (query or "").strip()
        if not cleaned:
            raise RetrievalError("查询不能为空")

        limit = self.top_k if top_k is None else int(top_k)
        if limit <= 0:
            raise RetrievalError(f"top_k 必须为正数，收到 {limit}")

        # 两路都取足够大的候选池，否则融合没有意义
        pool = max(self._dense.top_k, self._sparse.top_k)
        started = time.perf_counter()
        dense_result = self._dense.retrieve(cleaned, top_k=pool)
        sparse_result = self._sparse.retrieve(cleaned, top_k=pool)
        candidates_at = time.perf_counter()

        pooled: dict[str, Hit] = {}
        rankings: list[list[str]] = []
        score_maps: list[dict[str, float]] = []
        for result in (dense_result, sparse_result):
            ranking: list[str] = []
            score_map: dict[str, float] = {}
            for hit in result.hits:
                ranking.append(hit.chunk_id)
                score_map[hit.chunk_id] = hit.score
                pooled.setdefault(hit.chunk_id, hit)
            rankings.append(ranking)
            score_maps.append(score_map)

        if self.fusion == "rrf":
            fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        else:
            fused = weighted_fusion(score_maps, [self.alpha, 1.0 - self.alpha])

        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:limit]
        fused_at = time.perf_counter()

        hits: list[Hit] = []
        for rank, (chunk_id, score) in enumerate(ordered, start=1):
            base = pooled.get(chunk_id)
            if base is None:  # 理论上不可能，留作防御
                continue
            hits.append(
                base.model_copy(
                    update={"score": float(score), "rank": rank, "source": self.source}
                )
            )

        return RetrievalResult(
            hits=hits,
            timings=RetrievalTimings(
                query_embed_ms=dense_result.timings.query_embed_ms,
                search_ms=(
                    dense_result.timings.search_ms
                    + sparse_result.timings.search_ms
                    + int((fused_at - candidates_at) * 1000)
                ),
                fetch_ms=dense_result.timings.fetch_ms + sparse_result.timings.fetch_ms,
                total_ms=int((fused_at - started) * 1000),
            ),
            total_scanned=len(pooled),
        )

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    def describe(self) -> dict[str, object]:
        return {
            "type": "hybrid",
            "fusion": self.fusion,
            "rrf_k": self.rrf_k,
            "alpha": self.alpha,
            "top_k": self.top_k,
            "dense": getattr(self._dense, "describe", lambda: {})(),
            "sparse": getattr(self._sparse, "describe", lambda: {})(),
        }
