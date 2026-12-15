"""Embedding 契约与假实现的测试（全程不下载模型）。

测试顺序刻意从"最底层的纯函数"到"最高层的工厂"：
归一化/形状校验是地基，假实现是验证地基的镜子，工厂只负责选型。
"""

from __future__ import annotations

import numpy as np
import pytest

from rag.config import load_config
from rag.embeddings import (
    FakeEmbedder,
    create_embedder,
    ensure_float32_matrix,
    l2_normalize,
)
from rag.exceptions import ConfigError, EmbeddingError


# --------------------------------------------------------------------------- #
# l2_normalize
# --------------------------------------------------------------------------- #
def test_l2_normalize_rows_have_unit_norm():
    matrix = np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float64)

    normalized = l2_normalize(matrix)

    assert normalized.dtype == np.float32
    assert np.allclose(np.linalg.norm(normalized, axis=1), [1.0, 1.0])


def test_l2_normalize_keeps_direction():
    normalized = l2_normalize(np.array([[3.0, 4.0]], dtype=np.float32))

    assert normalized[0, 0] == pytest.approx(0.6)
    assert normalized[0, 1] == pytest.approx(0.8)


def test_l2_normalize_zero_vector_stays_zero_not_nan():
    normalized = l2_normalize(np.zeros((2, 4), dtype=np.float32))

    assert np.all(normalized == 0)
    assert np.isfinite(normalized).all()


def test_l2_normalize_accepts_one_dimensional_input():
    vector = l2_normalize(np.array([1.0, 0.0, 0.0], dtype=np.float32))

    assert vector.shape == (3,)


# --------------------------------------------------------------------------- #
# ensure_float32_matrix
# --------------------------------------------------------------------------- #
def test_matrix_accepts_one_dimensional_as_single_row():
    matrix = ensure_float32_matrix([1.0, 2.0, 3.0], dim=3)

    assert matrix.shape == (1, 3)
    assert matrix.dtype == np.float32


def test_matrix_rejects_wrong_dimension():
    with pytest.raises(EmbeddingError) as excinfo:
        ensure_float32_matrix(np.zeros((2, 3), dtype=np.float32), dim=4)

    assert "(2, 3)" in str(excinfo.value)


def test_matrix_rejects_nan():
    bad = np.array([[1.0, np.nan]], dtype=np.float32)

    with pytest.raises(EmbeddingError):
        ensure_float32_matrix(bad, dim=2)


# --------------------------------------------------------------------------- #
# FakeEmbedder
# --------------------------------------------------------------------------- #
@pytest.fixture()
def fake() -> FakeEmbedder:
    return FakeEmbedder(dim=256)


def test_fake_shape_dtype_and_norm(fake):
    vectors = fake.encode_documents(["第一个句子", "第二个句子", "第三个句子"])

    assert vectors.shape == (3, 256)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_fake_is_deterministic_across_instances(fake):
    first = fake.encode_documents(["同样的文本"])
    second = FakeEmbedder(dim=256).encode_documents(["同样的文本"])

    assert np.array_equal(first, second), "假实现必须可复现，否则测试没有意义"


def test_fake_batch_equals_individual(fake):
    texts = ["年假天数按工作年限计算", "报销需要发票", "试用期不得超过六个月"]

    batch = fake.encode_documents(texts)
    individual = np.stack([fake.encode_documents([text])[0] for text in texts])

    assert np.allclose(batch, individual, atol=1e-6)


def test_fake_empty_text_is_zero_vector(fake):
    vectors = fake.encode_documents(["", "   ", "有内容"])

    assert np.all(vectors[0] == 0)
    assert np.all(vectors[1] == 0)
    assert np.linalg.norm(vectors[2]) == pytest.approx(1.0, abs=1e-5)
    assert fake.last_stats is not None
    assert fake.last_stats.n_empty == 2


def test_fake_empty_batch_returns_empty_matrix(fake):
    vectors = fake.encode_documents([])

    assert vectors.shape == (0, 256)
    assert fake.last_stats is not None
    assert fake.last_stats.n_texts == 0


def test_fake_query_rejects_blank(fake):
    with pytest.raises(EmbeddingError):
        fake.encode_query("   ")


def test_fake_query_prefers_lexically_similar_text(fake):
    chunk_leave = "年假天数按累计工作年限计算，满一年不满十年为五天。"
    chunk_expense = "报销应在出差结束后十个工作日内提交发票。"

    query = fake.encode_query("年假有多少天")
    score_leave = float(query @ fake.encode_documents([chunk_leave])[0])
    score_expense = float(query @ fake.encode_documents([chunk_expense])[0])

    assert score_leave > score_expense


def test_fake_exposes_protocol_attributes(fake):
    for attribute in ("model_id", "revision", "dim", "normalize", "max_seq_length"):
        assert hasattr(fake, attribute)
    assert callable(fake.encode_documents)
    assert callable(fake.encode_query)


def test_fake_stats_are_populated(fake):
    fake.encode_documents(["a" * 10, "b" * 20])

    assert fake.last_stats is not None
    assert fake.last_stats.n_texts == 2
    assert fake.last_stats.max_tokens == 20


# --------------------------------------------------------------------------- #
# 工厂与配置
# --------------------------------------------------------------------------- #
def test_create_embedder_returns_fake_for_fake_provider():
    config = load_config(environ={}, overrides={"embedding": {"provider": "fake", "dim": 64}})

    embedder = create_embedder(config.embedding)

    assert isinstance(embedder, FakeEmbedder)
    assert embedder.dim == 64


def test_create_embedder_rejects_unknown_provider():
    config = load_config(environ={}, overrides={"embedding": {"provider": "openai"}})

    with pytest.raises(ConfigError) as excinfo:
        create_embedder(config.embedding)

    assert "provider" in str(excinfo.value)


def test_embedding_config_defaults():
    config = load_config(environ={})

    assert config.embedding.dim == 512
    assert config.embedding.max_seq_length == 512
    assert config.embedding.batch_size == 32
    assert config.embedding.normalize is True


def test_resolved_revision_treats_empty_as_none():
    config = load_config(environ={}, overrides={"embedding": {"revision": ""}})

    assert config.embedding.resolved_revision is None
