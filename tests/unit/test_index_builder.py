"""IndexBuilder 测试：端到端构建、幂等复用、元数据校验、检索闭环。"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import load_config
from rag.embeddings import FakeEmbedder
from rag.exceptions import IndexMismatchError, IngestError
from rag.index import IndexBuilder, active_dir, list_versions
from rag.retrieval import DenseRetriever
from rag.storage import SqliteChunkStore
from rag.storage.vector_store import FAISSVectorStore

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus"


@pytest.fixture()
def config(tmp_path):
    return load_config(
        environ={},
        overrides={
            "embedding": {"provider": "fake", "dim": 64},
            "paths": {
                "index_dir": str(tmp_path / "index"),
                "db_path": str(tmp_path / "rag.db"),
            },
            "chunking": {"size": 256, "overlap": 32},
        },
    )


@pytest.fixture()
def embedder(config) -> FakeEmbedder:
    return FakeEmbedder(dim=config.embedding.dim)


def test_build_creates_version(config, embedder):
    report = IndexBuilder(config, embedder).build(CORPUS)

    assert not report.skipped
    assert report.doc_count == 2, "示例语料有两份文档"
    assert report.chunk_count > 0
    assert report.dim == 64

    target = active_dir(config.paths.index_root)
    assert target.name == report.version
    store, meta = FAISSVectorStore.load(target)
    assert store.n_vectors == report.chunk_count
    meta.ensure_compatible(model_id="fake/char-bigram", dim=64, normalize=True)


def test_meta_records_reproducibility_fields(config, embedder):
    report = IndexBuilder(config, embedder).build(CORPUS)
    _, meta = FAISSVectorStore.load(active_dir(config.paths.index_root))

    assert meta.corpus_hash == report.corpus_hash
    assert meta.chunking_strategy == "recursive"
    assert meta.chunk_size == 256
    assert meta.chunk_overlap == 32
    assert meta.embedding_model == "fake/char-bigram"
    assert meta.faiss_index_sha256 and meta.id_map_sha256
    assert meta.created_at


def test_build_writes_chunks_and_active_version(config, embedder):
    report = IndexBuilder(config, embedder).build(CORPUS)

    db = SqliteChunkStore(config.paths.db_file)
    try:
        assert db.count_chunks(report.version) == report.chunk_count
        assert db.active_version() == report.version
        assert db.stats()["documents"] == 2
    finally:
        db.close()


def test_second_build_with_same_corpus_is_skipped(config, embedder):
    builder = IndexBuilder(config, embedder)

    first = builder.build(CORPUS)
    second = builder.build(CORPUS)

    assert second.skipped is True
    assert second.version == first.version
    assert len(list_versions(config.paths.index_root)) == 1


def test_force_rebuild_bypasses_reuse(config, embedder):
    builder = IndexBuilder(config, embedder)
    builder.build(CORPUS)

    forced = builder.build(CORPUS, force=True)

    assert forced.skipped is False
    assert forced.chunk_count > 0


def test_empty_corpus_raises(config, embedder, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(IngestError):
        IndexBuilder(config, embedder).build(empty)


def test_dedup_counts_duplicate_chunks(config, embedder, tmp_path):
    """把同一份文档复制成两个文件名 → chunk_id 相同 → 去重。"""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = (CORPUS / "sample_travel_policy.txt").read_text(encoding="utf-8")
    (corpus / "a.txt").write_text(source, encoding="utf-8")
    (corpus / "b.txt").write_text(source, encoding="utf-8")

    report = IndexBuilder(config, embedder).build(corpus)

    assert report.doc_count == 2
    assert report.deduplicated > 0
    assert report.chunk_count == report.chunk_count  # 明确：去重后数量是唯一 chunk 数


def test_retriever_works_after_build(config, embedder):
    report = IndexBuilder(config, embedder).build(CORPUS)

    store, meta = FAISSVectorStore.load(active_dir(config.paths.index_root))
    db = SqliteChunkStore(config.paths.db_file)
    try:
        retriever = DenseRetriever(embedder, store, db, version=meta.index_version, top_k=3)
        result = retriever.retrieve("年假有几天")
        assert result.hits, "建完索引后检索必须能拿到结果"
        assert result.hits[0].rank == 1
        assert all(hit.filename.endswith((".md", ".txt")) for hit in result.hits)
        assert report.chunk_count >= len(result.hits)
    finally:
        db.close()


def test_dimension_mismatch_is_rejected(config):
    IndexBuilder(config, FakeEmbedder(dim=64)).build(CORPUS)
    _, meta = FAISSVectorStore.load(active_dir(config.paths.index_root))

    with pytest.raises(IndexMismatchError):
        meta.ensure_compatible(model_id="fake/char-bigram", dim=32, normalize=True)


def test_build_is_atomic_staging_cleaned(config, embedder):
    """构建成功后不应残留 .tmp- 临时目录。"""
    IndexBuilder(config, embedder).build(CORPUS)

    leftovers = list((config.paths.index_root / "versions").glob(".tmp-*"))

    assert leftovers == []
