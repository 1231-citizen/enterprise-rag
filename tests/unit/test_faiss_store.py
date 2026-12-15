"""FAISS 向量库测试：排序、重复 ID、维度、持久化、元数据校验。

全部用确定性小向量，不需要模型，也不依赖语料。
"""

from __future__ import annotations

import numpy as np
import pytest

from rag.exceptions import (
    DuplicateVectorIdError,
    IndexCorruptError,
    IndexMismatchError,
    VectorStoreError,
)
from rag.storage.vector_store import (
    FAISSVectorStore,
    IndexMeta,
    compute_corpus_hash,
)

DIM = 4


def unit(*values: float) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    for index, value in enumerate(values):
        vector[index] = value
    return vector


VECTORS = np.stack(
    [
        unit(1.0, 0.0, 0.0, 0.0),  # a：与查询完全相同
        unit(0.6, 0.8, 0.0, 0.0),  # b：余弦 0.6
        unit(0.0, 0.0, 1.0, 0.0),  # c：余弦 0
    ]
)
IDS = ["a", "b", "c"]


def make_meta(**overrides) -> IndexMeta:
    payload = {
        "index_version": "v-test",
        "embedding_model": "fake/char-bigram",
        "model_revision": "0",
        "embedding_dimension": DIM,
        "normalize_embeddings": True,
        "chunk_count": len(IDS),
        "corpus_hash": "sha256:test",
        "chunking_strategy": "recursive",
        "chunk_size": 512,
        "chunk_overlap": 64,
        "created_at": "2026-12-13T00:00:00Z",
    }
    payload.update(overrides)
    return IndexMeta(**payload)


@pytest.fixture()
def store() -> FAISSVectorStore:
    vector_store = FAISSVectorStore(DIM)
    vector_store.add(VECTORS, IDS)
    return vector_store


# --------------------------------------------------------------------------- #
# 写入与检索
# --------------------------------------------------------------------------- #
def test_add_reports_added_count():
    vector_store = FAISSVectorStore(DIM)

    report = vector_store.add(VECTORS[:2], IDS[:2])

    assert report.added == 2
    assert report.skipped_duplicate == 0
    assert vector_store.n_vectors == 2


def test_search_returns_descending_scores(store):
    hits = store.search(unit(1.0, 0.0, 0.0, 0.0), top_k=3)[0]

    assert [hit.id for hit in hits] == ["a", "b", "c"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[1].score == pytest.approx(0.6, abs=1e-6)
    assert hits[2].score == pytest.approx(0.0, abs=1e-6)
    assert [hit.row for hit in hits] == [0, 1, 2]


def test_search_respects_top_k(store):
    hits = store.search(unit(1.0, 0.0, 0.0, 0.0), top_k=2)[0]

    assert len(hits) == 2
    assert [hit.id for hit in hits] == ["a", "b"]


def test_search_top_k_larger_than_index(store):
    hits = store.search(unit(1.0, 0.0, 0.0, 0.0), top_k=99)[0]

    assert len(hits) == store.n_vectors


def test_search_batch_returns_per_query_results(store):
    queries = np.stack([unit(1.0, 0.0, 0.0, 0.0), unit(0.0, 0.0, 1.0, 0.0)])

    results = store.search(queries, top_k=1)

    assert len(results) == 2
    assert results[0][0].id == "a"
    assert results[1][0].id == "c"


def test_search_on_empty_index_returns_empty(store):
    empty = FAISSVectorStore(DIM)

    results = empty.search(unit(1.0, 0.0, 0.0, 0.0), top_k=5)

    assert results == [[]]


def test_search_rejects_non_positive_top_k(store):
    with pytest.raises(VectorStoreError):
        store.search(unit(1.0, 0.0, 0.0, 0.0), top_k=0)


def test_scores_are_raw_cosine(store):
    """分数必须是原始余弦，不做任何缩放——阈值才有物理意义。"""
    score = store.search(unit(0.6, 0.8, 0.0, 0.0), top_k=1)[0][0].score

    assert score == pytest.approx(1.0, abs=1e-6)  # 与 b 完全同向


# --------------------------------------------------------------------------- #
# 重复 ID 与维度
# --------------------------------------------------------------------------- #
def test_duplicate_ids_are_skipped_by_default(store):
    report = store.add(VECTORS[:1], IDS[:1])

    assert report.added == 0
    assert report.skipped_duplicate == 1
    assert store.n_vectors == 3


def test_duplicate_ids_can_raise(store):
    with pytest.raises(DuplicateVectorIdError):
        store.add(VECTORS[:1], IDS[:1], on_duplicate="error")


def test_duplicate_within_single_batch_is_skipped():
    vector_store = FAISSVectorStore(DIM)

    report = vector_store.add(np.stack([unit(1.0, 0.0, 0.0, 0.0)] * 2), ["x", "x"])

    assert report.added == 1
    assert report.skipped_duplicate == 1
    assert vector_store.n_vectors == 1


def test_dimension_mismatch_on_add(store):
    with pytest.raises(IndexMismatchError):
        store.add(np.zeros((1, 8), dtype=np.float32), ["bad"])


def test_dimension_mismatch_on_search(store):
    with pytest.raises(IndexMismatchError):
        store.search(np.zeros(8, dtype=np.float32), top_k=1)


def test_nan_vectors_are_rejected(store):
    bad = np.zeros((1, DIM), dtype=np.float32)
    bad[0, 0] = np.nan

    with pytest.raises(VectorStoreError):
        store.add(bad, ["nan"])


def test_vector_id_count_must_match(store):
    with pytest.raises(VectorStoreError):
        store.add(VECTORS[:2], ["only-one"])


# --------------------------------------------------------------------------- #
# 持久化
# --------------------------------------------------------------------------- #
def test_save_and_load_roundtrip(store, tmp_path):
    meta = make_meta()
    store.save(tmp_path, meta)

    loaded, loaded_meta = FAISSVectorStore.load(tmp_path)

    assert loaded.ids() == IDS
    assert loaded.n_vectors == 3
    assert loaded_meta.chunk_count == 3
    assert loaded_meta.faiss_index_sha256 and loaded_meta.id_map_sha256

    before = store.search(unit(1.0, 0.0, 0.0, 0.0), top_k=3)[0]
    after = loaded.search(unit(1.0, 0.0, 0.0, 0.0), top_k=3)[0]
    assert [(hit.id, round(hit.score, 6)) for hit in before] == [
        (hit.id, round(hit.score, 6)) for hit in after
    ]


def test_load_detects_missing_files(store, tmp_path):
    store.save(tmp_path, make_meta())
    (tmp_path / "id_map.json").unlink()

    with pytest.raises(IndexCorruptError):
        FAISSVectorStore.load(tmp_path)


def test_load_detects_tampered_index(store, tmp_path):
    store.save(tmp_path, make_meta())
    index_path = tmp_path / "index.faiss"
    payload = bytearray(index_path.read_bytes())
    payload[-1] ^= 0xFF
    index_path.write_bytes(bytes(payload))

    with pytest.raises(IndexCorruptError):
        FAISSVectorStore.load(tmp_path)


def test_load_detects_count_mismatch(store, tmp_path):
    store.save(tmp_path, make_meta())
    meta = IndexMeta.from_file(tmp_path / "index_meta.json")
    broken = meta.model_copy(
        update={"chunk_count": 99, "faiss_index_sha256": "", "id_map_sha256": ""}
    )
    (tmp_path / "index_meta.json").write_text(broken.to_json(), encoding="utf-8")

    with pytest.raises(IndexCorruptError):
        FAISSVectorStore.load(tmp_path)


def test_load_rejects_unknown_meta_version(store, tmp_path):
    store.save(tmp_path, make_meta())
    meta = IndexMeta.from_file(tmp_path / "index_meta.json")
    broken = meta.model_copy(update={"meta_version": 99})
    (tmp_path / "index_meta.json").write_text(broken.to_json(), encoding="utf-8")

    with pytest.raises(IndexMismatchError):
        FAISSVectorStore.load(tmp_path)


# --------------------------------------------------------------------------- #
# 元数据兼容性
# --------------------------------------------------------------------------- #
def test_ensure_compatible_accepts_same_config(store, tmp_path):
    store.save(tmp_path, make_meta())
    _, meta = FAISSVectorStore.load(tmp_path)

    meta.ensure_compatible(model_id="fake/char-bigram", dim=DIM, normalize=True)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"model_id": "other/model", "dim": DIM, "normalize": True}, "模型不同"),
        ({"model_id": "fake/char-bigram", "dim": 8, "normalize": True}, "维度不同"),
        ({"model_id": "fake/char-bigram", "dim": DIM, "normalize": False}, "归一化设置不同"),
        (
            {"model_id": "fake/char-bigram", "dim": DIM, "normalize": True, "chunk_size": 256},
            "chunk_size 不同",
        ),
    ],
)
def test_ensure_compatible_rejects_mismatch(kwargs, reason):
    meta = make_meta()

    with pytest.raises(IndexMismatchError) as excinfo:
        meta.ensure_compatible(**kwargs)

    assert reason in str(excinfo.value)


def test_corpus_hash_changes_with_chunking():
    class Chunking:
        strategy = "recursive"
        size = 512
        overlap = 64

    class OtherChunking:
        strategy = "recursive"
        size = 256
        overlap = 64

    base = compute_corpus_hash(["sha-a", "sha-b"], Chunking())
    assert base.startswith("sha256:")
    assert base == compute_corpus_hash(["sha-b", "sha-a"], Chunking()), "文档顺序不影响哈希"
    assert base != compute_corpus_hash(["sha-a", "sha-b"], OtherChunking())
