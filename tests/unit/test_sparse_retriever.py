"""BM25 与 SparseRetriever 测试。

数学部分用``按空格切词``的测试用 tokenizer，把"分词"这个变量隔离掉，
直接对公式本身做断言；真实语料部分再验证中文分词 + 元数据映射。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from rag.config import load_config
from rag.exceptions import RetrievalError
from rag.ingestion import prepare_document
from rag.retrieval import BM25Index, SparseRetriever, create_tokenizer
from rag.retrieval.bm25 import BM25Params
from rag.storage import DocumentRecord, SqliteChunkStore

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus"


class SpaceTokenizer:
    """测试专用：空白切词，让 BM25 的输入完全可控。"""

    name = "space"

    def tokenize(self, text: str) -> list[str]:
        return text.lower().split()


DOCS = {
    "d1": "a a b",
    "d2": "b c",
    "d3": "c c d",
}

#: 测试内部自己算 avgdl，不能用 index.avgdl（它为了展示做了四舍五入）
AVGDL = sum(len(text.split()) for text in DOCS.values()) / len(DOCS)


# --------------------------------------------------------------------------- #
# BM25 数学
# --------------------------------------------------------------------------- #
def build_index(**params) -> BM25Index:
    index = BM25Index(tokenizer=SpaceTokenizer(), **params)
    index.build(list(DOCS), list(DOCS.values()))
    return index


def expected_score(index: BM25Index, term: str, doc_text: str) -> float:
    """按公式独立实现一遍，避免"用被测代码验证被测代码"。"""
    tokens = doc_text.split()
    tf = tokens.count(term)
    if tf == 0:
        return 0.0
    total = index.size
    df = sum(1 for text in DOCS.values() if term in text.split())
    idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
    norm = 1 - index.b + index.b * len(tokens) / AVGDL
    return idf * (tf * (index.k1 + 1) / (tf + index.k1 * norm))


def test_idf_is_always_positive():
    index = build_index()

    assert index.idf("b") > 0
    assert index.idf("a") > 0
    assert index.idf("missing") == 0.0


def test_scores_match_formula():
    index = build_index()

    hits = dict(index.search("b", top_k=10))

    assert hits["d1"] == pytest.approx(expected_score(index, "b", DOCS["d1"]), rel=1e-9)
    assert hits["d2"] == pytest.approx(expected_score(index, "b", DOCS["d2"]), rel=1e-9)
    assert "d3" not in hits


def test_shorter_document_scores_higher_for_same_term():
    """同样 tf=1，文档越短分数越高（b 参数做的长度归一）。"""
    index = build_index()

    hits = dict(index.search("b", top_k=10))

    assert hits["d2"] > hits["d1"]


def test_term_frequency_saturates():
    """同样长度下，tf=2 的分数必须小于 tf=1 的两倍（k1 的饱和作用）。"""
    index = BM25Index(tokenizer=SpaceTokenizer())
    index.build(["tf1", "tf2"], ["x y", "x x"])

    scores = dict(index.search("x", top_k=2))

    assert scores["tf2"] < 2 * scores["tf1"]


def test_parameters_change_scores():
    loose = build_index(k1=0.1)
    tight = build_index(k1=5.0)

    assert loose.search("b", top_k=1) != tight.search("b", top_k=1)


def test_b_zero_disables_length_normalization():
    index = build_index(b=0.0)

    hits = dict(index.search("b", top_k=10))

    # b=0 时长度归一因子恒为 1，d1(tf=1,dl=3) 与 d2(tf=1,dl=2) 分数应相等
    assert hits["d1"] == pytest.approx(hits["d2"], rel=1e-9)


def test_unknown_terms_return_nothing():
    index = build_index()

    assert index.search("zzz", top_k=5) == []


def test_duplicate_ids_keep_first():
    index = BM25Index(tokenizer=SpaceTokenizer())
    count = index.build(["a", "a", "b"], ["x y", "z z z", "x"])

    assert count == 2
    assert index.size == 2


def test_search_requires_build():
    index = BM25Index(tokenizer=SpaceTokenizer())

    with pytest.raises(RuntimeError):
        index.search("a", top_k=1)


def test_search_respects_top_k():
    index = build_index()

    assert len(index.search("c", top_k=1)) == 1


# --------------------------------------------------------------------------- #
# SparseRetriever
# --------------------------------------------------------------------------- #
@pytest.fixture()
def prepared():
    config = load_config(environ={})
    return prepare_document(CORPUS / "sample_handbook.md", config.chunking)


@pytest.fixture()
def chunk_store(tmp_path, prepared) -> SqliteChunkStore:
    store = SqliteChunkStore(tmp_path / "rag.db")
    store.upsert_documents([DocumentRecord.from_document(prepared.document)])
    store.replace_chunks("v1", prepared.chunks)
    yield store
    store.close()


@pytest.fixture()
def retriever(chunk_store) -> SparseRetriever:
    return SparseRetriever(
        chunk_store,
        version="v1",
        tokenizer=create_tokenizer("char_bigram"),
        top_k=5,
    )


def test_sparse_retrieval_finds_keyword_match(retriever):
    result = retriever.retrieve("年假")

    assert result.hits, "语料里有年假相关段落，必须能命中"
    assert "年假" in result.hits[0].text
    assert result.hits[0].source == "sparse"
    assert result.hits[0].rank == 1


def test_sparse_metadata_mapping(retriever, prepared):
    hits = retriever.retrieve("年假", top_k=3).hits
    by_id = {chunk.chunk_id: chunk for chunk in prepared.chunks}

    for hit in hits:
        assert hit.chunk_id in by_id
        assert hit.text == by_id[hit.chunk_id].text
        assert hit.filename == "sample_handbook.md"
        assert hit.page_no == 1


def test_sparse_top_k(retriever):
    assert len(retriever.retrieve("公司", top_k=2).hits) <= 2


def test_sparse_min_score_filters(retriever):
    baseline = retriever.retrieve("年假", top_k=5).hits
    assert baseline

    strict = retriever.retrieve("年假", top_k=5, threshold=baseline[0].score + 1.0)

    assert strict.hits == []


def test_sparse_empty_query_raises(retriever):
    with pytest.raises(RetrievalError):
        retriever.retrieve("  ")


def test_sparse_empty_corpus(tmp_path):
    store = SqliteChunkStore(tmp_path / "empty.db")
    retriever = SparseRetriever(
        store, version="v1", tokenizer=create_tokenizer("char_bigram")
    )

    assert retriever.retrieve("年假").hits == []
    store.close()


def test_sparse_build_is_lazy_and_reported(chunk_store):
    retriever = SparseRetriever(
        chunk_store, version="v1", tokenizer=create_tokenizer("char_bigram")
    )
    assert "documents" not in retriever.describe(), "未构建时不应报告文档数"

    retriever.retrieve("年假")

    info = retriever.describe()
    assert info["documents"] > 0
    assert info["vocabulary"] > 0
    assert info["tokenizer"] == "char_bigram"


def test_sparse_timings_have_no_embedding(retriever):
    timings = retriever.retrieve("年假").timings

    assert timings.query_embed_ms == 0
    assert timings.total_ms >= 0


def test_bm25_params_dataclass_defaults():
    params = BM25Params()

    assert params.k1 == 1.5
    assert params.b == 0.75
