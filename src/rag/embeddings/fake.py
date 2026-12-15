"""确定性假 Embedder：字符 n-gram 哈希。

存在的意义有三个：

1. **单测不下载模型**：缓存、索引、检索链路的正确性与"向量质量"无关，
   用一个行为可预测的替身就能验证；
2. **离线演示**：没有网络或没有 GPU 的机器也能把整条链路跑通；
3. **可解释的对照**：它的"语义"就是字面相似，
   所以当 Dense 检索表现异常时，可以先排除"向量质量问题"。

原理：把文本的字符 unigram / bigram 用 CRC32 散列到固定维度，累加权重后 L2 归一化。
这等价于一个稀疏的"字符 n-gram 词袋模型"，共享字面的文本相似度更高。

用 ``zlib.crc32`` 而不是内置 ``hash()``：后者每个进程随机加盐，结果不可复现，
而"确定性"正是这个替身存在的理由。
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Sequence

import numpy as np

from rag.embeddings.base import EncodeStats, l2_normalize
from rag.exceptions import EmbeddingError


class FakeEmbedder:
    """字符 n-gram 哈希向量器（不是神经网络，纯确定性）。"""

    def __init__(
        self,
        *,
        dim: int = 256,
        normalize: bool = True,
        max_seq_length: int = 512,
        model_id: str = "fake/char-bigram",
        revision: str = "0",
    ) -> None:
        if dim <= 0:
            raise EmbeddingError(f"dim 必须为正数，收到 {dim}")
        self.model_id = model_id
        self.revision = revision
        self.dim = int(dim)
        self.normalize = normalize
        self.max_seq_length = max_seq_length
        self.last_stats: EncodeStats | None = None

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        cleaned = (text or "").strip()
        if not cleaned:
            return vector

        # unigram 权重低一些：单个汉字太常见，区分度不如 bigram
        for char in cleaned:
            vector[zlib.crc32(char.encode("utf-8")) % self.dim] += 0.5
        for index in range(len(cleaned) - 1):
            gram = cleaned[index : index + 2]
            vector[zlib.crc32(gram.encode("utf-8")) % self.dim] += 1.0
        return vector

    def _finish(self, matrix: np.ndarray) -> np.ndarray:
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        return l2_normalize(matrix) if self.normalize else matrix

    # ------------------------------------------------------------------ #
    # Embedder 接口
    # ------------------------------------------------------------------ #
    def encode_documents(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        items = list(texts)
        started = time.perf_counter()
        if not items:
            self.last_stats = EncodeStats(n_texts=0, batch_size=int(batch_size or 0))
            return np.zeros((0, self.dim), dtype=np.float32)

        matrix = np.zeros((len(items), self.dim), dtype=np.float32)
        n_empty = 0
        max_chars = 0
        for index, text in enumerate(items):
            cleaned = text if isinstance(text, str) else ""
            if not cleaned.strip():
                n_empty += 1
                continue
            matrix[index] = self._vector(cleaned)
            max_chars = max(max_chars, len(cleaned))

        self.last_stats = EncodeStats(
            n_texts=len(items),
            n_empty=n_empty,
            n_truncated=0,  # 假实现不做截断，长度只受内存影响
            max_tokens=max_chars,  # 用字符数近似，仅用于日志
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            batch_size=int(batch_size or len(items)),
        )
        return self._finish(matrix)

    def encode_query(self, text: str) -> np.ndarray:
        cleaned = (text or "").strip()
        if not cleaned:
            raise EmbeddingError("查询文本为空，无法编码")
        started = time.perf_counter()
        vector = self._vector(cleaned)
        self.last_stats = EncodeStats(
            n_texts=1,
            max_tokens=len(cleaned),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            batch_size=1,
        )
        return self._finish(vector[None, :])[0]
