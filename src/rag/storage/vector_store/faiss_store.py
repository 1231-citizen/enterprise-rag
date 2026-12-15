"""FAISS 实现（第一版：``IndexFlatIP`` 暴力精确检索）。

**ID 映射**是这里最关键的设计：FAISS 的 ID 是 int64，而业务 ID 是字符串
（``c_<16 hex>``）。这里让 ``IndexFlatIP`` 用"行号"作为 label，
自己维护 ``_ids: list[str]``，检索回来先查表再交给 ChunkStore。

为什么不塞进 ``IndexIDMap2``：它同样只接受 int64，而且"索引里有哪些 ID"
和"元数据里有哪些 ID"会变成两份互相独立的真相，对账更难。

**分数的语义**：入参向量必须已 L2 归一化，此时内积 == 余弦，分数范围 [-1, 1]。
这里不做任何分数变换（min-max、sigmoid 都不做）——变换会让阈值失去物理意义，
也让不同索引版本之间的分数不可比。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rag.exceptions import (
    DuplicateVectorIdError,
    IndexCorruptError,
    IndexMismatchError,
    VectorStoreError,
)
from rag.logging import get_logger
from rag.storage.vector_store.base import (
    DISTANCE_METRIC,
    AddReport,
    IndexMeta,
    ScoredId,
)

try:
    import faiss
except ImportError as exc:  # pragma: no cover - 取决于环境
    raise ImportError("缺少 faiss，请执行 pip install faiss-cpu") from exc

logger = get_logger(__name__)

INDEX_FILENAME = "index.faiss"
ID_MAP_FILENAME = "id_map.json"
META_FILENAME = "index_meta.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_matrix(vectors: object, dim: int, *, allow_1d: bool = False) -> np.ndarray:
    """入参规整：float32、C 连续、维度校验、NaN 校验。"""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1 and allow_1d:
        matrix = matrix[None, :]
    if matrix.ndim != 2:
        raise VectorStoreError(f"向量必须是二维数组，收到形状 {matrix.shape}")
    if matrix.shape[1] != dim:
        raise IndexMismatchError(
            f"向量维度 {matrix.shape[1]} 与索引维度 {dim} 不符"
        )
    if matrix.shape[0] and not np.isfinite(matrix).all():
        raise VectorStoreError("向量包含 NaN 或 Inf")
    return np.ascontiguousarray(matrix, dtype=np.float32)


class FAISSVectorStore:
    """基于 FAISS ``IndexFlatIP`` 的向量库。"""

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise VectorStoreError(f"维度必须为正数，收到 {dim}")
        self.dim = int(dim)
        self._index = faiss.IndexFlatIP(self.dim)
        self._ids: list[str] = []
        self._positions: dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    @property
    def n_vectors(self) -> int:
        return int(self._index.ntotal)

    def add(
        self,
        vectors: np.ndarray,
        ids: Sequence[str],
        *,
        on_duplicate: str = "skip",
    ) -> AddReport:
        """批量写入。

        :param on_duplicate: ``skip`` 跳过重复 ID（重建幂等），``error`` 直接抛错
        """
        matrix = _as_matrix(vectors, self.dim)
        id_list = [str(item) for item in ids]
        if matrix.shape[0] != len(id_list):
            raise VectorStoreError(
                f"向量数 {matrix.shape[0]} 与 ID 数 {len(id_list)} 不一致"
            )
        if matrix.shape[0] == 0:
            return AddReport()

        keep_rows: list[int] = []
        keep_ids: list[str] = []
        seen: set[str] = set()
        duplicates = 0

        for row, chunk_id in enumerate(id_list):
            # seen 处理"同一批次内自身重复"，_positions 处理"与历史重复"
            if chunk_id in self._positions or chunk_id in seen:
                if on_duplicate == "error":
                    raise DuplicateVectorIdError(f"向量 ID 重复：{chunk_id}")
                duplicates += 1
                continue
            seen.add(chunk_id)
            keep_rows.append(row)
            keep_ids.append(chunk_id)

        if keep_ids:
            self._index.add(np.ascontiguousarray(matrix[keep_rows], dtype=np.float32))
            base = len(self._ids)
            self._ids.extend(keep_ids)
            for offset, chunk_id in enumerate(keep_ids):
                self._positions[chunk_id] = base + offset

        if duplicates:
            logger.debug("跳过 %s 个重复向量 ID", duplicates)
        return AddReport(added=len(keep_ids), skipped_duplicate=duplicates)

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def search(self, vectors: np.ndarray, top_k: int) -> list[list[ScoredId]]:
        if top_k <= 0:
            raise VectorStoreError(f"top_k 必须为正数，收到 {top_k}")

        matrix = _as_matrix(vectors, self.dim, allow_1d=True)
        if self.n_vectors == 0:
            logger.warning("向量索引为空，返回空结果")
            return [[] for _ in range(matrix.shape[0])]

        k = min(int(top_k), self.n_vectors)
        scores, labels = self._index.search(matrix, k)

        results: list[list[ScoredId]] = []
        for row_scores, row_labels in zip(scores, labels, strict=True):
            hits = [
                ScoredId(id=self._ids[int(label)], score=float(score), row=int(label))
                for score, label in zip(row_scores, row_labels, strict=True)
                if int(label) >= 0
            ]
            results.append(hits)
        return results

    # ------------------------------------------------------------------ #
    # 持久化
    # ------------------------------------------------------------------ #
    def save(self, directory: str | Path, meta: IndexMeta) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        if meta.embedding_dimension != self.dim:
            raise IndexMismatchError(
                f"元数据维度 {meta.embedding_dimension} 与索引维度 {self.dim} 不符"
            )

        index_path = target / INDEX_FILENAME
        faiss.write_index(self._index, str(index_path))

        id_map_path = target / ID_MAP_FILENAME
        id_map_path.write_text(
            json.dumps({"dim": self.dim, "ids": self._ids}, ensure_ascii=False),
            encoding="utf-8",
        )

        # 元数据里记录真实数量与文件校验和；读回时据此判断文件是否被截断/篡改
        meta.chunk_count = self.n_vectors
        meta.faiss_index_sha256 = _sha256_file(index_path)
        meta.id_map_sha256 = _sha256_file(id_map_path)
        (target / META_FILENAME).write_text(meta.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> tuple[FAISSVectorStore, IndexMeta]:
        """读回索引；任何不一致都抛错，不做"尽力修复"。"""
        target = Path(directory)
        for name in (META_FILENAME, INDEX_FILENAME, ID_MAP_FILENAME):
            if not (target / name).is_file():
                raise IndexCorruptError(f"索引不完整，缺少文件：{name}")

        try:
            meta = IndexMeta.from_file(target / META_FILENAME)
        except Exception as exc:
            raise IndexCorruptError(f"index_meta.json 解析失败：{exc}") from exc

        if meta.meta_version != 1:
            raise IndexMismatchError(
                f"索引元数据版本 {meta.meta_version} 不被当前代码支持（期望 1）"
            )
        if meta.distance_metric != DISTANCE_METRIC:
            raise IndexMismatchError(
                f"距离度量不匹配：索引为 {meta.distance_metric}，当前代码只支持 {DISTANCE_METRIC}"
            )

        if meta.faiss_index_sha256:
            actual = _sha256_file(target / INDEX_FILENAME)
            if actual != meta.faiss_index_sha256:
                raise IndexCorruptError("index.faiss 校验和不符，文件可能被损坏或替换")
        if meta.id_map_sha256:
            actual = _sha256_file(target / ID_MAP_FILENAME)
            if actual != meta.id_map_sha256:
                raise IndexCorruptError("id_map.json 校验和不符")

        try:
            index = faiss.read_index(str(target / INDEX_FILENAME))
        except Exception as exc:
            raise IndexCorruptError(f"FAISS 索引读取失败：{exc}") from exc

        try:
            id_map = json.loads((target / ID_MAP_FILENAME).read_text(encoding="utf-8"))
            ids = [str(item) for item in id_map["ids"]]
        except Exception as exc:
            raise IndexCorruptError(f"id_map.json 解析失败：{exc}") from exc

        if int(index.d) != meta.embedding_dimension:
            raise IndexCorruptError(
                f"索引维度 {index.d} 与元数据 {meta.embedding_dimension} 不符"
            )
        if not (int(index.ntotal) == len(ids) == meta.chunk_count):
            raise IndexCorruptError(
                f"数量不一致：faiss={index.ntotal} id_map={len(ids)} meta={meta.chunk_count}"
            )
        if len(set(ids)) != len(ids):
            raise IndexCorruptError("id_map 中存在重复 ID")

        store = cls(meta.embedding_dimension)
        store._index = index
        store._ids = ids
        store._positions = {chunk_id: row for row, chunk_id in enumerate(ids)}
        return store, meta

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, object]:
        return {
            "index_type": "IndexFlatIP",
            "dim": self.dim,
            "n_vectors": self.n_vectors,
        }

    def ids(self) -> list[str]:
        """返回 id 列表的副本（调试与一致性校验用）。"""
        return list(self._ids)
