"""重排测试：假重排器 + RerankedRetriever 编排 + BGE 分数映射。

跨模块边界：``RerankedRetriever`` 用 ``StaticRetriever`` 喂固定候选，
把"召回"隔离掉，只验证"重排后的名次/分数/来源/截断"。
"""

from __future__ import annotations

import numpy as np
import pytest

from rag.exceptions import RetrievalError
from rag.rerank.bge import BgeReranker
from rag.rerank.fake import FakeReranker
from rag.retrieval.reranked import RerankedRetriever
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
    top_k = 10

    def __init__(self, hits: list[Hit], *, top_k: int = 10) -> None:
        self._hits = list(hits)
        self.top_k = top_k
        self.calls: list[dict[str, object]] = []

    def retrieve(self, query, *, top_k=None, threshold=None) -> RetrievalResult:
        self.calls.append({"query": query, "top_k": top_k})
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


CANDIDATES = [
    make_hit("a", "出差住宿标准为每晚六百元", 0.90, 1),
    make_hit("b", "年假天数按累计工作年限计算", 0.80, 2),
    make_hit("c", "试用期最长不得超过六个月", 0.70, 3),
]


# --------------------------------------------------------------------------- #
# FakeReranker
# --------------------------------------------------------------------------- #
def test_fake_reranker_prefers_lexical_overlap():
    reranker = FakeReranker()

    reranked = reranker.rerank("年假天数", CANDIDATES)

    assert reranked[0].chunk_id == "b"
    assert all(hit.source == "rerank" for hit in reranked)
    assert [hit.rank for hit in reranked] == [1, 2, 3]


def test_fake_reranker_top_k():
    assert len(FakeReranker().rerank("年假", CANDIDATES, top_k=2)) == 2


def test_fake_reranker_empty():
    assert FakeReranker().rerank("年假", []) == []


def test_fake_reranker_scores_are_normalized():
    scores = [hit.score for hit in FakeReranker().rerank("年假天数", CANDIDATES)]

    assert all(0.0 <= score <= 1.0 for score in scores)
    assert scores == sorted(scores, reverse=True)


# --------------------------------------------------------------------------- #
# RerankedRetriever
# --------------------------------------------------------------------------- #
def make_retriever(**kwargs) -> tuple[RerankedRetriever, StaticRetriever]:
    base = StaticRetriever(CANDIDATES, top_k=10)
    return RerankedRetriever(base, FakeReranker(), top_n=5, top_k=2, **kwargs), base


def test_recall_pool_is_top_n():
    retriever, base = make_retriever()

    retriever.retrieve("年假天数")

    assert base.calls[0]["top_k"] == 5, "交给重排器的是 top_n，不是最终 top_k"


def test_final_result_is_top_k():
    retriever, _ = make_retriever()

    assert len(retriever.retrieve("年假天数").hits) == 2


def test_result_marks_source_and_rank():
    retriever, _ = make_retriever()

    hits = retriever.retrieve("年假天数").hits

    assert all(hit.source == "rerank" for hit in hits)
    assert [hit.rank for hit in hits] == [1, 2]
    assert hits[0].chunk_id == "b"


def test_threshold_applies_to_rerank_score():
    retriever, _ = make_retriever()

    result = retriever.retrieve("年假天数", threshold=0.5)

    assert [hit.chunk_id for hit in result.hits] == ["b"], "只有真正相关的候选过了阈值"


def test_empty_candidates_short_circuit():
    base = StaticRetriever([], top_k=10)
    retriever = RerankedRetriever(base, FakeReranker(), top_n=5, top_k=2)

    result = retriever.retrieve("年假")

    assert result.hits == []
    assert result.timings.query_embed_ms == 1, "空候选时应保留基础检索的耗时信息"
    assert result.total_scanned == 0


def test_empty_query_raises():
    retriever, _ = make_retriever()

    with pytest.raises(RetrievalError):
        retriever.retrieve("   ")


def test_invalid_construction():
    with pytest.raises(RetrievalError):
        RerankedRetriever(StaticRetriever([]), FakeReranker(), top_n=0)


def test_timings_include_rerank_time():
    retriever, _ = make_retriever()

    timings = retriever.retrieve("年假天数").timings

    assert timings.search_ms >= 2
    assert timings.query_embed_ms == 1
    assert timings.fetch_ms == 3


def test_describe():
    retriever, _ = make_retriever()

    info = retriever.describe()

    assert info["type"] == "rerank"
    assert info["top_n"] == 5
    assert info["reranker"] == "fake/lexical-reranker"
    assert info["base"]["type"] == "static"


# --------------------------------------------------------------------------- #
# BGE 分数映射（不加载模型）
# --------------------------------------------------------------------------- #
def test_sigmoid_maps_logits_to_probability():
    reranker = BgeReranker(score_type="sigmoid")

    scores = reranker._to_scores(np.array([0.0, 10.0, -10.0], dtype=np.float32))

    assert scores[0] == pytest.approx(0.5)
    assert scores[1] > 0.99
    assert scores[2] < 0.01


def test_logit_mode_keeps_raw_scores():
    reranker = BgeReranker(score_type="logit")

    scores = reranker._to_scores(np.array([0.0, 10.0], dtype=np.float32))

    assert list(scores) == [0.0, 10.0]


def test_two_dimensional_output_uses_softmax():
    reranker = BgeReranker()
    raw = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)

    scores = reranker._to_scores(raw)

    high = 1 / (1 + np.exp(-2))
    assert scores.shape == (2,)
    # 取"正类"（最后一列）的 softmax 概率
    assert scores[0] == pytest.approx(1 - high)
    assert scores[1] == pytest.approx(high)


def test_unknown_score_type_rejected():
    with pytest.raises(ValueError):
        BgeReranker(score_type="tanh")
