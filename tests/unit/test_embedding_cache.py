"""Embedding 缓存测试：命中、失效、批量去重、后端持久化。

全部使用 FakeEmbedder，不下载模型。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from rag.config import load_config
from rag.embeddings import (
    CachedEmbedder,
    CacheStats,
    FakeEmbedder,
    MemoryCache,
    SqliteCache,
    create_embedder,
    embedding_fingerprint,
)
from rag.embeddings.base import EncodeStats


class CountingEmbedder:
    """计数器装饰器：用来断言"缓存命中时底层根本没被调用"。"""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.doc_batches: list[list[str]] = []
        self.query_calls: list[str] = []
        self.model_id = inner.model_id
        self.revision = inner.revision
        self.dim = inner.dim
        self.normalize = inner.normalize
        self.max_seq_length = inner.max_seq_length
        self.last_stats: EncodeStats | None = None

    def encode_documents(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        self.doc_batches.append(list(texts))
        vectors = self.inner.encode_documents(texts, batch_size=batch_size)
        self.last_stats = self.inner.last_stats
        return vectors

    def encode_query(self, text: str) -> np.ndarray:
        self.query_calls.append(text)
        vector = self.inner.encode_query(text)
        self.last_stats = self.inner.last_stats
        return vector


@pytest.fixture()
def fake() -> FakeEmbedder:
    return FakeEmbedder(dim=64)


def wrap(fake, fingerprint: str = "model-a", backend=None):
    backend = backend if backend is not None else MemoryCache()
    spy = CountingEmbedder(fake)
    return CachedEmbedder(spy, backend, fingerprint=fingerprint), spy, backend


# --------------------------------------------------------------------------- #
# 后端
# --------------------------------------------------------------------------- #
def test_memory_cache_roundtrip():
    cache = MemoryCache()
    vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    cache.set_many({"k": vector})

    assert len(cache) == 1
    assert np.allclose(cache.get_many(["k", "missing"])["k"], vector)


def test_memory_cache_evicts_oldest():
    cache = MemoryCache(max_entries=2)
    cache.set_many({name: np.zeros(2, dtype=np.float32) for name in ("a", "b", "c")})

    assert len(cache) == 2
    assert cache.get_many(["a"]) == {}
    assert set(cache.get_many(["b", "c"])) == {"b", "c"}


def test_sqlite_cache_persists_across_instances(tmp_path):
    path = tmp_path / "cache.db"
    vector = np.array([0.5, 0.25], dtype=np.float32)

    first = SqliteCache(path)
    first.set_many({"key-1": vector})
    first.close()

    second = SqliteCache(path)
    assert len(second) == 1
    assert np.allclose(second.get_many(["key-1"])["key-1"], vector)
    second.close()


def test_sqlite_cache_handles_more_keys_than_in_clause_limit(tmp_path):
    cache = SqliteCache(tmp_path / "big.db")
    keys = [f"k{index}" for index in range(1200)]
    cache.set_many({key: np.ones(4, dtype=np.float32) for key in keys})

    found = cache.get_many(keys)

    assert len(found) == 1200
    cache.close()


# --------------------------------------------------------------------------- #
# CachedEmbedder
# --------------------------------------------------------------------------- #
def test_cached_values_equal_uncached(fake):
    cached, _, _ = wrap(fake)
    texts = ["年假有几天", "报销流程是什么"]

    assert np.allclose(cached.encode_documents(texts), fake.encode_documents(texts))


def test_second_call_is_served_from_cache(fake):
    cached, spy, _ = wrap(fake)

    cached.encode_documents(["甲", "乙"])
    cached.encode_documents(["甲", "乙"])

    assert len(spy.doc_batches) == 1, "第二次不应再调用底层模型"
    assert cached.cache_stats == CacheStats(hits=2, misses=0)
    assert cached.cache_stats.hit_rate == 1.0


def test_partial_hit_only_encodes_misses(fake):
    cached, spy, _ = wrap(fake)
    cached.encode_documents(["甲", "乙"])

    cached.encode_documents(["乙", "丙"])

    assert spy.doc_batches[-1] == ["丙"]
    assert cached.cache_stats == CacheStats(hits=1, misses=1)


def test_duplicate_texts_within_batch_encoded_once(fake):
    cached, spy, _ = wrap(fake)

    vectors = cached.encode_documents(["重复", "重复", "重复"])

    assert spy.doc_batches == [["重复"]]
    assert vectors.shape == (3, 64)
    assert np.array_equal(vectors[0], vectors[2])


def test_fingerprint_change_invalidates_cache(fake):
    backend = MemoryCache()
    first, _, _ = wrap(fake, "model-a", backend)
    second, spy_second, _ = wrap(fake, "model-b", backend)

    first.encode_documents(["同样的文本"])
    second.encode_documents(["同样的文本"])

    assert spy_second.doc_batches == [["同样的文本"]], "换模型后不能复用旧向量"


def test_document_and_query_keys_are_separate(fake):
    cached, spy, _ = wrap(fake)

    cached.encode_documents(["同一句话"])
    cached.encode_query("同一句话")
    cached.encode_query("同一句话")

    assert spy.doc_batches == [["同一句话"]]
    assert spy.query_calls == ["同一句话"], "doc 与 query 是两套键，不能互相命中"
    assert cached.cache_stats == CacheStats(hits=1, misses=0)


def test_empty_batch_returns_empty_matrix(fake):
    cached, spy, _ = wrap(fake)

    vectors = cached.encode_documents([])

    assert vectors.shape == (0, 64)
    assert spy.doc_batches == [] or spy.doc_batches == [[]]


def test_wrong_dimension_in_cache_is_treated_as_miss(fake):
    cached, spy, backend = wrap(fake)
    backend.set_many({cached.key_for("文本", "doc"): np.zeros(8, dtype=np.float32)})

    vectors = cached.encode_documents(["文本"])

    assert vectors.shape == (1, 64)
    assert spy.doc_batches == [["文本"]], "维度不符的旧条目必须被忽略并重算"


def test_backend_entries_grows_with_new_texts(fake):
    cached, _, _ = wrap(fake)

    cached.encode_documents(["甲", "乙", "丙"])

    assert cached.backend_entries == 3


# --------------------------------------------------------------------------- #
# 指纹与工厂
# --------------------------------------------------------------------------- #
def test_fingerprint_tracks_model_and_prefix():
    base = load_config(environ={}).embedding
    other_model = load_config(environ={}, overrides={"embedding": {"model": "x/y"}}).embedding
    other_prefix = load_config(
        environ={}, overrides={"embedding": {"query_prefix": "为这个句子生成表示："}}
    ).embedding

    assert embedding_fingerprint(base) != embedding_fingerprint(other_model)
    assert embedding_fingerprint(base) != embedding_fingerprint(other_prefix)


def test_fingerprint_ignores_runtime_only_settings():
    """device / batch_size 不影响向量数值，不该让缓存失效。"""
    base = load_config(environ={}).embedding
    tuned = load_config(
        environ={}, overrides={"embedding": {"device": "cuda", "batch_size": 8}}
    ).embedding

    assert embedding_fingerprint(base) == embedding_fingerprint(tuned)


def test_factory_wraps_cache_when_requested():
    config = load_config(
        environ={},
        overrides={"embedding": {"provider": "fake", "dim": 32, "cache_backend": "memory"}},
    )

    embedder = create_embedder(config.embedding, with_cache=True)

    assert isinstance(embedder, CachedEmbedder)
    assert embedder.dim == 32
    embedder.encode_documents(["测试"])
    assert embedder.backend_entries == 1
    embedder.close()


def test_cache_is_off_by_default():
    config = load_config(environ={}, overrides={"embedding": {"provider": "fake"}})

    embedder = create_embedder(config.embedding)

    assert isinstance(embedder, FakeEmbedder)
