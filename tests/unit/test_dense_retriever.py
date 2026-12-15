"""DenseRetriever 测试。

两组用例刻意分开：

1. **合成向量**：分数是精确已知的，用来验证排序、阈值、Top-K 这些**检索语义**；
2. **真实语料**：用 P1 切出来的 chunk，验证 chunk_id → 元数据的映射没有错位。

不用 FakeEmbedder 来做排序断言：它是字符哈希，长短文本的相似度会被哈希碰撞干扰，
它只适合验证"链路通不通"，不适合验证"排序对不对"。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rag.config import load_config
from rag.embeddings import FakeEmbedder
from rag.exceptions import RetrievalError
from rag.ingestion import prepare_document
from rag.retrieval import DenseRetriever
from rag.schemas import Chunk, DocType
from rag.storage import DocumentRecord, SqliteChunkStore
from rag.storage.vector_store import FAISSVectorStore

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus"
DIM = 4


class QueryStub:
    """只实现 encode_query 的替身：顺带证明检索器不会重新编码文档。"""

    def __init__(self, vector: np.ndarray) -> None:
        self.model_id = "stub"
        self.revision = "0"
        self.dim = DIM
        self.normalize = True
        self.max_seq_length = 512
        self.last_stats = None
        self._vector = np.asarray(vector, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self._vector

    def encode_documents(self, texts, *, batch_size=None):  # pragma: no cover
        raise AssertionError("DenseRetriever 不应编码文档")


def unit(*values: float) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    for index, value in enumerate(values):
        vector[index] = value
    return vector


def make_chunk(chunk_id: str, text: str, *, page: int = 1) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc_1",
        filename="员工手册.md",
        doc_type=DocType.MARKDOWN,
        chunk_index=int(chunk_id[1:]),
        text=text,
        char_start=0,
        char_end=len(text),
        page_no=page,
        page_end=page,
        token_count=10,
        strategy="recursive",
        size=512,
        overlap=64,
        section="第一章",
    )


CHUNKS = [
    make_chunk("c1", "试用期最长不得超过六个月", page=1),
    make_chunk("c2", "年假天数为五天", page=2),
    make_chunk("c3", "报销需十个工作日内提交", page=3),
]

# 与查询 e0 的余弦分别是 0.9 / 0.5 / 0.0
VECTORS = np.stack(
    [
        unit(0.9, math.sqrt(1 - 0.81), 0.0, 0.0),
        unit(0.5, 0.0, math.sqrt(1 - 0.25), 0.0),
        unit(0.0, 0.0, 0.0, 1.0),
    ]
).astype(np.float32)

DOCUMENT = DocumentRecord(
    doc_id="doc_1",
    filename="员工手册.md",
    doc_type=DocType.MARKDOWN,
    sha256="a" * 64,
    n_chars=100,
    n_pages=3,
    created_at="2026-12-13T00:00:00Z",
)


@pytest.fixture()
def chunk_store(tmp_path) -> SqliteChunkStore:
    store = SqliteChunkStore(tmp_path / "rag.db")
    store.upsert_documents([DOCUMENT])
    store.replace_chunks("v1", CHUNKS)
    yield store
    store.close()


@pytest.fixture()
def retriever(chunk_store) -> DenseRetriever:
    vector_store = FAISSVectorStore(DIM)
    vector_store.add(VECTORS, [chunk.chunk_id for chunk in CHUNKS])
    return DenseRetriever(
        QueryStub(unit(1.0, 0.0, 0.0, 0.0)),
        vector_store,
        chunk_store,
        version="v1",
        top_k=5,
    )


# --------------------------------------------------------------------------- #
# 排序与分数
# --------------------------------------------------------------------------- #
def test_results_are_sorted_by_score(retriever):
    result = retriever.retrieve("任意查询")

    assert [hit.chunk_id for hit in result.hits] == ["c1", "c2", "c3"]
    assert [round(hit.score, 4) for hit in result.hits] == [0.9, 0.5, 0.0]


def test_rank_is_one_based_and_compact(retriever):
    result = retriever.retrieve("任意查询")

    assert [hit.rank for hit in result.hits] == [1, 2, 3]
    assert all(hit.source == "dense" for hit in result.hits)


def test_scores_are_not_transformed(retriever):
    """分数必须原样返回，阈值才有物理意义。"""
    result = retriever.retrieve("任意查询")

    assert result.hits[0].score == pytest.approx(0.9, abs=1e-6)


# --------------------------------------------------------------------------- #
# Top-K 与阈值
# --------------------------------------------------------------------------- #
def test_top_k_override(retriever):
    result = retriever.retrieve("任意查询", top_k=2)

    assert len(result.hits) == 2
    assert result.total_scanned == 2


def test_threshold_filters_low_scores(retriever):
    result = retriever.retrieve("任意查询", threshold=0.6)

    assert [hit.chunk_id for hit in result.hits] == ["c1"]
    assert [hit.rank for hit in result.hits] == [1], "过滤后名次重新从 1 开始"
    assert result.total_scanned == 3, "total_scanned 记录的是过滤前候选数"


def test_threshold_can_drop_everything(retriever):
    result = retriever.retrieve("任意查询", threshold=0.95)

    assert result.hits == []


def test_default_threshold_from_constructor(chunk_store):
    vector_store = FAISSVectorStore(DIM)
    vector_store.add(VECTORS, [chunk.chunk_id for chunk in CHUNKS])
    retriever = DenseRetriever(
        QueryStub(unit(1.0, 0.0, 0.0, 0.0)),
        vector_store,
        chunk_store,
        version="v1",
        top_k=5,
        threshold=0.4,
    )

    assert [hit.chunk_id for hit in retriever.retrieve("q").hits] == ["c1", "c2"]


# --------------------------------------------------------------------------- #
# 元数据映射与边界
# --------------------------------------------------------------------------- #
def test_chunk_metadata_is_mapped(retriever):
    hit = retriever.retrieve("任意查询").hits[1]

    assert hit.text == "年假天数为五天"
    assert hit.filename == "员工手册.md"
    assert hit.page_no == 2
    assert hit.citation() == "员工手册.md 第 2 页"
    assert hit.section == "第一章"


def test_empty_index_returns_no_hits(chunk_store):
    retriever = DenseRetriever(
        QueryStub(unit(1.0, 0.0, 0.0, 0.0)),
        FAISSVectorStore(DIM),
        chunk_store,
        version="v1",
        top_k=5,
    )

    result = retriever.retrieve("任意查询")

    assert result.hits == []
    assert result.total_scanned == 0


def test_missing_chunk_metadata_is_skipped_not_fatal(retriever, chunk_store):
    chunk_store.replace_chunks("v1", [])  # 索引还在，元数据被清空

    result = retriever.retrieve("任意查询")

    assert result.hits == []
    assert result.total_scanned == 3


def test_empty_query_raises(retriever):
    with pytest.raises(RetrievalError):
        retriever.retrieve("   ")


def test_invalid_constructor_arguments(chunk_store):
    with pytest.raises(RetrievalError):
        DenseRetriever(
            QueryStub(unit(1.0, 0.0, 0.0, 0.0)),
            FAISSVectorStore(DIM),
            chunk_store,
            version="",
        )


def test_timings_are_recorded(retriever):
    timings = retriever.retrieve("任意查询").timings

    assert timings.total_ms >= 0
    assert timings.total_ms >= timings.query_embed_ms
    assert timings.search_ms >= 0
    assert timings.fetch_ms >= 0


def test_describe(retriever):
    info = retriever.describe()

    assert info["type"] == "dense"
    assert info["version"] == "v1"
    assert info["index_vectors"] == 3


# --------------------------------------------------------------------------- #
# 真实语料：验证 id → 元数据映射
# --------------------------------------------------------------------------- #
def test_real_corpus_chunk_mapping(tmp_path):
    config = load_config(environ={})
    prepared = prepare_document(CORPUS / "sample_handbook.md", config.chunking)

    embedder = FakeEmbedder(dim=256)
    vectors = embedder.encode_documents([chunk.text for chunk in prepared.chunks])
    vector_store = FAISSVectorStore(256)
    vector_store.add(vectors, [chunk.chunk_id for chunk in prepared.chunks])

    chunk_store = SqliteChunkStore(tmp_path / "rag.db")
    chunk_store.upsert_documents([DocumentRecord.from_document(prepared.document)])
    chunk_store.replace_chunks("v1", prepared.chunks)

    retriever = DenseRetriever(embedder, vector_store, chunk_store, version="v1", top_k=3)
    result = retriever.retrieve("年假有多少天")

    assert result.hits, "真实语料上至少应召回一条"
    by_id = {chunk.chunk_id: chunk for chunk in prepared.chunks}
    for hit in result.hits:
        assert hit.chunk_id in by_id
        assert hit.text == by_id[hit.chunk_id].text
        assert hit.filename == "sample_handbook.md"
        assert hit.page_no == 1

    chunk_store.close()
