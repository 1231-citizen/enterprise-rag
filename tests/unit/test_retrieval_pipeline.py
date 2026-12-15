"""检索装配测试：四种模式都能建起来，且行为符合预期。

用真实语料 + FakeEmbedder 建最小索引，验证装配逻辑（而不是检索算法本身）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import load_config
from rag.embeddings import FakeEmbedder
from rag.exceptions import RetrievalError
from rag.ingestion import prepare_document
from rag.retrieval import (
    MODES,
    DenseRetriever,
    HybridRetriever,
    RerankedRetriever,
    SparseRetriever,
    build_retriever,
)
from rag.storage import DocumentRecord, SqliteChunkStore
from rag.storage.vector_store import FAISSVectorStore

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus"
DIM = 64


@pytest.fixture()
def config():
    return load_config(
        environ={},
        overrides={
            "embedding": {"provider": "fake", "dim": DIM},
            "retrieval": {"rerank_provider": "fake"},
        },
    )


@pytest.fixture()
def prepared(config):
    return prepare_document(CORPUS / "sample_handbook.md", config.chunking)


@pytest.fixture()
def store(prepared) -> FAISSVectorStore:
    embedder = FakeEmbedder(dim=DIM)
    vectors = embedder.encode_documents([chunk.text for chunk in prepared.chunks])
    vector_store = FAISSVectorStore(DIM)
    vector_store.add(vectors, [chunk.chunk_id for chunk in prepared.chunks])
    return vector_store


@pytest.fixture()
def chunk_store(tmp_path, prepared, config) -> SqliteChunkStore:
    db = SqliteChunkStore(config.paths.db_file)
    db.upsert_documents([DocumentRecord.from_document(prepared.document)])
    db.replace_chunks("v1", prepared.chunks)
    yield db
    db.close()


@pytest.fixture()
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dim=DIM)


def build(config, mode, *, embedder, store, chunk_store):
    return build_retriever(
        config, mode, embedder=embedder, store=store, chunk_store=chunk_store, version="v1"
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("dense", DenseRetriever),
        ("sparse", SparseRetriever),
        ("hybrid", HybridRetriever),
        ("hybrid+rerank", RerankedRetriever),
        ("rerank", RerankedRetriever),  # 简写
    ],
)
def test_modes_build_expected_retriever(config, mode, expected, embedder, store, chunk_store):
    retriever = build(config, mode, embedder=embedder, store=store, chunk_store=chunk_store)

    assert isinstance(retriever, expected)


def test_modes_tuple_matches_docs():
    assert MODES == ("dense", "sparse", "hybrid", "hybrid+rerank")


def test_sparse_works_without_embedder(config, store, chunk_store):
    retriever = build(
        config, "sparse", embedder=None, store=None, chunk_store=chunk_store
    )

    result = retriever.retrieve("年假")

    assert isinstance(retriever, SparseRetriever)
    assert result.hits
    assert result.hits[0].source == "sparse"


def test_dense_requires_embedder(config, store, chunk_store):
    with pytest.raises(RetrievalError):
        build(config, "dense", embedder=None, store=store, chunk_store=chunk_store)


def test_hybrid_requires_vector_store(config, embedder, chunk_store):
    with pytest.raises(RetrievalError):
        build(config, "hybrid", embedder=embedder, store=None, chunk_store=chunk_store)


def test_unknown_mode_rejected(config, embedder, store, chunk_store):
    with pytest.raises(RetrievalError) as excinfo:
        build(config, "graph", embedder=embedder, store=store, chunk_store=chunk_store)

    assert "graph" in str(excinfo.value)


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid", "hybrid+rerank"])
def test_every_mode_returns_hits_and_source(config, mode, embedder, store, chunk_store):
    retriever = build(config, mode, embedder=embedder, store=store, chunk_store=chunk_store)

    # 阈值语义随模式变化：这里统一传 0（dense 的 0.35 会把假向量全过滤掉）
    result = retriever.retrieve("年假有几天", top_k=3, threshold=0.0)

    assert result.hits, f"{mode} 在示例语料上应至少召回一条"
    sources = {hit.source for hit in result.hits}
    assert sources == {expected_source(mode)}
    assert [hit.rank for hit in result.hits] == list(range(1, len(result.hits) + 1))


def expected_source(mode: str) -> str:
    return {
        "dense": "dense",
        "sparse": "sparse",
        "hybrid": "fused",
        "hybrid+rerank": "rerank",
    }[mode]


def test_rerank_mode_wraps_hybrid(config, embedder, store, chunk_store):
    retriever = build(
        config, "hybrid+rerank", embedder=embedder, store=store, chunk_store=chunk_store
    )

    info = retriever.describe()

    assert info["type"] == "rerank"
    assert info["base"]["type"] == "hybrid"
    assert info["reranker"] == "fake/lexical-reranker"
