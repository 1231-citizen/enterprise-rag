"""Embedding 层的契约与公共工具。

把 ``Embedder`` 定义成 Protocol 而不是 ABC，有三个实际理由：

1. 测试替身（``FakeEmbedder``）不必继承任何基类；
2. 将来接 API 型 embedding（OpenAI text-embedding-3 之类）时，不用为了满足继承关系写一层适配器；
3. 结构化子类型让"实现即契约"，少一层无意义的耦合。

所有实现必须遵守的约定：

- 输出永远是 ``float32`` 的二维数组，形状 ``(n, dim)``；
- 归一化开启时，每行 L2 范数为 1；空文本输出零向量（范数为 0，余弦恒为 0）；
- 空**查询**抛 :class:`EmbeddingError`——空查询是调用方的 bug，不该静默返回空结果。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from rag.exceptions import EmbeddingError

#: 归一化时的除数下限，避免零向量产生 NaN
EPS = 1e-12


@dataclass(frozen=True)
class EncodeStats:
    """一次编码的诊断数据。

    只进日志和报告，不参与任何业务判断——所以它可以"尽力而为"，
    接口实现不必为它保证线程安全。
    """

    n_texts: int = 0
    n_empty: int = 0
    n_truncated: int = 0
    max_tokens: int = 0
    elapsed_ms: int = 0
    batch_size: int = 0

    @property
    def texts_per_sec(self) -> float:
        if self.elapsed_ms <= 0:
            return 0.0
        return round(self.n_texts * 1000 / self.elapsed_ms, 1)

    @property
    def truncation_ratio(self) -> float:
        if self.n_texts <= 0:
            return 0.0
        return round(self.n_truncated / self.n_texts, 4)


@runtime_checkable
class Embedder(Protocol):
    """文本 → 向量的统一接口（结构化子类型）。"""

    model_id: str
    revision: str
    dim: int
    normalize: bool
    max_seq_length: int
    last_stats: EncodeStats | None

    def encode_documents(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        """批量编码文档，返回 ``(len(texts), dim)`` 的 float32 矩阵。"""

    def encode_query(self, text: str) -> np.ndarray:
        """编码单条查询，返回 ``(dim,)`` 的 float32 向量。"""


def ensure_float32_matrix(
    vectors: object, *, dim: int, context: str = "embedding"
) -> np.ndarray:
    """把模型输出规整成 ``(n, dim)`` 的 float32 矩阵，并做基本体检。

    模型的输出形状偶尔会因为单条/批量而不同（``(dim,)`` vs ``(1, dim)``），
    这里统一成二维，把"形状问题"挡在业务层之外。
    """
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != dim:
        raise EmbeddingError(f"{context}：输出形状 {array.shape} 与期望 (n, {dim}) 不符")
    if not np.isfinite(array).all():
        raise EmbeddingError(f"{context}：输出包含 NaN 或 Inf")
    return np.ascontiguousarray(array, dtype=np.float32)


def l2_normalize(vectors: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    """按行做 L2 归一化。

    归一化之后，内积就等于余弦相似度——这是 FAISS ``IndexFlatIP`` 能当余弦用的前提。
    零向量保持零向量（``0 / eps == 0``），不会出现 NaN 把整个索引污染掉。
    """
    array = np.asarray(vectors, dtype=np.float32)
    single = array.ndim == 1
    if single:
        array = array[None, :]

    norms = np.linalg.norm(array, axis=1, keepdims=True)
    normalized = array / np.maximum(norms, eps)
    normalized = np.ascontiguousarray(normalized, dtype=np.float32)
    return normalized[0] if single else normalized


def elapsed_ms(started: float) -> int:
    """从 ``time.perf_counter()`` 起点算毫秒，取整避免日志噪音。"""
    return int((time.perf_counter() - started) * 1000)
