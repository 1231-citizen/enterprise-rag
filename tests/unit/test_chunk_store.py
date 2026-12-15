"""ChunkStore 测试：写入/读取/版本隔离/异常路径。

数据来源直接用 P1 的真实切分结果，而不是手工构造 Chunk——
这样如果 P1 的字段变了（比如加了新字段），这里会立刻暴露"存不下去/读不回来"。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import load_config
from rag.exceptions import ChunkStoreError
from rag.ingestion import prepare_document
from rag.storage import DocumentRecord, SqliteChunkStore
from rag.storage.db import connect

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus"


@pytest.fixture()
def store(tmp_path):
    chunk_store = SqliteChunkStore(tmp_path / "rag.db")
    yield chunk_store
    chunk_store.close()


@pytest.fixture()
def prepared():
    config = load_config(environ={}).chunking
    return prepare_document(CORPUS / "sample_handbook.md", config)


def seed(store: SqliteChunkStore, prepared, version: str = "v1", limit: int | None = None) -> int:
    store.upsert_documents([DocumentRecord.from_document(prepared.document)])
    chunks = prepared.chunks if limit is None else prepared.chunks[:limit]
    return store.replace_chunks(version, chunks)


# --------------------------------------------------------------------------- #
# 基本读写
# --------------------------------------------------------------------------- #
def test_roundtrip_preserves_every_field(store, prepared):
    seed(store, prepared)

    fetched = store.get_chunks("v1", [chunk.chunk_id for chunk in prepared.chunks])

    assert len(fetched) == len(prepared.chunks)
    for chunk in prepared.chunks:
        assert fetched[chunk.chunk_id] == chunk, "存进去和读出来的 Chunk 必须完全一致"


def test_count_chunks(store, prepared):
    seed(store, prepared, limit=3)

    assert store.count_chunks("v1") == 3
    assert store.count_chunks("missing") == 0


def test_get_chunks_ignores_unknown_ids(store, prepared):
    seed(store, prepared, limit=1)

    fetched = store.get_chunks("v1", [prepared.chunks[0].chunk_id, "not-exist"])

    assert set(fetched) == {prepared.chunks[0].chunk_id}


def test_get_chunks_with_empty_input(store):
    assert store.get_chunks("v1", []) == {}


def test_document_upsert_is_idempotent(store, prepared):
    record = DocumentRecord.from_document(prepared.document)

    store.upsert_documents([record])
    store.upsert_documents([record])

    assert store.stats()["documents"] == 1


# --------------------------------------------------------------------------- #
# 版本
# --------------------------------------------------------------------------- #
def test_versions_are_isolated(store, prepared):
    seed(store, prepared, version="v1", limit=2)
    store.replace_chunks("v2", prepared.chunks[:3])

    assert store.count_chunks("v1") == 2
    assert store.count_chunks("v2") == 3


def test_replace_chunks_is_idempotent_per_version(store, prepared):
    seed(store, prepared, version="v1", limit=3)
    seed(store, prepared, version="v1", limit=3)

    assert store.count_chunks("v1") == 3


def test_active_version_switching(store):
    store.register_version("v1", corpus_hash="h1", chunk_count=3, path="/tmp/v1")
    store.register_version("v2", corpus_hash="h2", chunk_count=5, path="/tmp/v2")

    store.set_active_version("v1")
    assert store.active_version() == "v1"

    store.set_active_version("v2")
    assert store.active_version() == "v2"
    assert len([item for item in store.list_versions() if item["active"]]) == 1


def test_unknown_version_cannot_be_activated(store):
    with pytest.raises(ChunkStoreError):
        store.set_active_version("nope")


def test_delete_version_removes_chunks(store, prepared):
    seed(store, prepared, version="v1", limit=2)
    store.register_version("v1", corpus_hash="h1", chunk_count=2, path="/tmp/v1")
    store.set_active_version("v1")

    deleted = store.delete_version("v1")

    assert deleted == 2
    assert store.count_chunks("v1") == 0
    assert store.active_version() is None


# --------------------------------------------------------------------------- #
# 异常路径
# --------------------------------------------------------------------------- #
def test_chunks_require_existing_document(store, prepared):
    """忘了先 upsert 文档 → 外键失败，必须转成领域异常而不是裸 sqlite3 错误。"""
    with pytest.raises(ChunkStoreError):
        store.replace_chunks("v1", prepared.chunks[:1])


def test_schema_version_mismatch_is_rejected(tmp_path):
    path = tmp_path / "weird.db"
    SqliteChunkStore(path).close()

    connection = connect(path)
    connection.execute("PRAGMA user_version=99")
    connection.commit()
    connection.close()

    with pytest.raises(ChunkStoreError):
        SqliteChunkStore(path)


def test_stats(store, prepared):
    seed(store, prepared, version="v1", limit=2)
    store.register_version("v1", corpus_hash="h1", chunk_count=2, path="/tmp/v1")

    stats = store.stats()

    assert stats == {"documents": 1, "chunks": 2, "versions": 1}
