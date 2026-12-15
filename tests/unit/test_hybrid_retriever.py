"""RRF / 加权融合 / Hybrid 检索测试。

Hybrid 用两个 ``StaticRetriever`` 喂固定结果，把"检索"这个变量彻底隔离，
只验证融合与结果组装的语义。
"""

from __future__ import annotations

import pytest

from rag.exceptions import RetrievalError
from rag.retrieval.fusion import (
    min_max_normalize,
    reciprocal_rank_fusion,
    weighted_fusion,
)
from rag.retrieval.hybrid import HybridRetriever
from rag.schemas import Chunk, DocType, Hit, RetrievalResult, RetrievalTimings


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="d1",
        filename="手册.md",
        doc_type=DocType.MARKDOWN,
        chunk_index=0,
        text=text,
        char_start=0,
        char_end=len(text),
        page_no=1,
        page_end=1,
        token_count=5,
        strategy="recursive",
        size=512,
        overlap=64,
    )


def make_hit(chunk_id: str, text: str, score: float, rank: int) -> Hit:
    return Hit.from_chunk(
        make_chunk(chunk_id, text), score=score, rank=rank, source="stub"
    )


class StaticRetriever:
    """返回固定结果的检索器替身。"""

    top_k = 10

    def __init__(self, hits: list[Hit], *, top_k: int = 10) -> None:
        self._hits = list(hits)
        self.top_k = top_k
        self.calls: list[dict[str, object]] = []

    def retrieve(self, query, *, top_k=None, threshold=None) -> RetrievalResult:
        self.calls.append({"query": query, "top_k": top_k, "threshold": threshold})
        limit = top_k or self.top_k
        return RetrievalResult(
            hits=self._hits[:limit],
            timings=RetrievalTimings(
                query_embed_ms=1, search_ms=2, fetch_ms=3, total_ms=6
            ),
            total_scanned=len(self._hits),
        )

    def describe(self) -> dict[str, object]:
        return {"type": "static"}


DENSE_HITS = [
    make_hit("a", "试用期最长六个月", 0.80, 1),
    make_hit("b", "年假五天", 0.55, 2),
]
SPARSE_HITS = [
    make_hit("c", "报销十个工作日", 4.2, 1),
    make_hit("a", "试用期最长六个月", 2.1, 2),
]


# --------------------------------------------------------------------------- #
# RRF
# --------------------------------------------------------------------------- #
def test_rrf_uses_rank_not_score():
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60)

    expected = 1 / 61 + 1 / 62
    assert scores["a"] == pytest.approx(expected)
    assert scores["b"] == pytest.approx(expected), "名次对称时分数必须相等"


def test_rrf_rewards_consensus():
    scores = reciprocal_rank_fusion([["a", "b"], ["a", "c"]], k=60)

    assert scores["a"] > scores["b"]
    assert scores["a"] > scores["c"]


def test_rrf_k_smooths_head_gap():
    sharp = reciprocal_rank_fusion([["a", "b"]], k=1)
    smooth = reciprocal_rank_fusion([["a", "b"]], k=1000)

    assert sharp["a"] / sharp["b"] > smooth["a"] / smooth["b"]


def test_rrf_rejects_non_positive_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


# --------------------------------------------------------------------------- #
# 归一化与加权
# --------------------------------------------------------------------------- #
def test_min_max_normalize():
    normalized = min_max_normalize({"a": 2.0, "b": 4.0, "c": 6.0})

    assert normalized == {"a": 0.0, "b": 0.5, "c": 1.0}


def test_min_max_normalize_flat_scores_become_midpoint():
    assert min_max_normalize({"a": 3.0, "b": 3.0}) == {"a": 0.5, "b": 0.5}


def test_min_max_normalize_empty():
    assert min_max_normalize({}) == {}


def test_weighted_fusion_respects_alpha():
    dense = {"a": 0.9, "b": 0.1}
    sparse = {"b": 10.0, "c": 1.0}

    dense_only = weighted_fusion([dense, sparse], [1.0, 0.0])
    sparse_only = weighted_fusion([dense, sparse], [0.0, 1.0])

    assert dense_only["a"] == pytest.approx(1.0)
    assert "c" not in dense_only
    assert sparse_only["b"] == pytest.approx(1.0)


def test_weighted_fusion_missing_document_gets_no_credit():
    """只在单路出现的文档，另一路不给分（而不是给一个模糊的中分）。"""
    dense = {"a": 1.0, "b": 0.5}
    sparse = {"c": 1.0, "d": 0.5}

    fused = weighted_fusion([dense, sparse], [0.5, 0.5])

    assert fused["a"] == pytest.approx(0.5)
    assert fused["c"] == pytest.approx(0.5)


def test_weighted_fusion_length_mismatch():
    with pytest.raises(ValueError):
        weighted_fusion([{"a": 1.0}], [0.5, 0.5])


# --------------------------------------------------------------------------- #
# Hybrid
# --------------------------------------------------------------------------- #
def make_hybrid(**kwargs) -> tuple[HybridRetriever, StaticRetriever, StaticRetriever]:
    dense = StaticRetriever(DENSE_HITS, top_k=5)
    sparse = StaticRetriever(SPARSE_HITS, top_k=7)
    hybrid = HybridRetriever(dense, sparse, top_k=5, **kwargs)
    return hybrid, dense, sparse


def test_hybrid_merges_and_deduplicates():
    hybrid, _, _ = make_hybrid()

    result = hybrid.retrieve("试用期")

    ids = [hit.chunk_id for hit in result.hits]
    assert sorted(ids) == ["a", "b", "c"]
    assert len(ids) == len(set(ids)), "同一个 chunk 在两路都召回时只能出现一次"
    assert all(hit.source == "fused" for hit in result.hits)
    assert [hit.rank for hit in result.hits] == [1, 2, 3]


def test_hybrid_consensus_chunk_ranks_first():
    hybrid, _, _ = make_hybrid()

    assert hybrid.retrieve("试用期").hits[0].chunk_id == "a"


def test_hybrid_respects_top_k():
    hybrid, _, _ = make_hybrid()

    assert len(hybrid.retrieve("试用期", top_k=2).hits) == 2


def test_hybrid_passes_largest_pool_to_both_routes():
    hybrid, dense, sparse = make_hybrid()

    hybrid.retrieve("试用期")

    assert dense.calls[0]["top_k"] == 7, "候选池取两路 top_k 的较大值"
    assert sparse.calls[0]["top_k"] == 7


def test_hybrid_score_is_rrf_scale_not_cosine():
    hybrid, _, _ = make_hybrid()

    scores = [hit.score for hit in hybrid.retrieve("试用期").hits]

    assert all(score < 0.1 for score in scores), "RRF 分数与余弦不可比，量级应在 0.01 附近"


def test_hybrid_weighted_mode():
    hybrid, _, _ = make_hybrid(fusion="weighted", alpha=0.0)

    result = hybrid.retrieve("试用期")

    # alpha=0 表示完全信任稀疏路，稀疏第一名 c 应排在首位
    assert result.hits[0].chunk_id == "c"


def test_hybrid_handles_empty_route():
    dense = StaticRetriever(DENSE_HITS, top_k=5)
    empty = StaticRetriever([], top_k=5)
    hybrid = HybridRetriever(dense, empty, top_k=5)

    result = hybrid.retrieve("试用期")

    assert [hit.chunk_id for hit in result.hits] == ["a", "b"]


def test_hybrid_empty_query_raises():
    hybrid, _, _ = make_hybrid()

    with pytest.raises(RetrievalError):
        hybrid.retrieve("   ")


def test_hybrid_rejects_unknown_fusion():
    with pytest.raises(RetrievalError):
        make_hybrid(fusion="ranknet")


def test_hybrid_rejects_invalid_alpha():
    with pytest.raises(RetrievalError):
        make_hybrid(alpha=1.5)


def test_hybrid_timings_accumulate():
    hybrid, _, _ = make_hybrid()

    timings = hybrid.retrieve("试用期").timings

    assert timings.query_embed_ms == 1
    assert timings.search_ms >= 4
    assert timings.fetch_ms == 6
    assert timings.total_ms >= 0


def test_hybrid_describe():
    hybrid, _, _ = make_hybrid()

    info = hybrid.describe()

    assert info["type"] == "hybrid"
    assert info["fusion"] == "rrf"
    assert info["dense"]["type"] == "static"
