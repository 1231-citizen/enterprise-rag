"""BGE（BAAI General Embedding）本地实现。

默认模型 ``BAAI/bge-small-zh-v1.5``：中文、512 维、约 95MB，CPU 可跑。

模型结构：BERT-like 编码器 → 取 ``[CLS]`` 位置的隐状态 → L2 归一化。
训练方式是**对比学习**：同一个句子对（正样本）在向量空间里被拉近，
随机配对（负样本）被推远，所以"语义相似"最终体现为"余弦相似度高"。

本实现显式处理三件容易做错的事：

1. **最大长度按 token 计**（``max_seq_length``），不是字符数；
2. **截断不能静默**：超限文本计数并告警，否则会得到"丢掉了后半段"的向量；
3. **查询前缀由配置决定且默认关闭**：v1.5 官方说明指令非必需，
   加不加必须用评测集 A/B 验证，不能凭感觉加。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rag.config import PROJECT_ROOT, EmbeddingConfig
from rag.embeddings.base import EncodeStats, ensure_float32_matrix, l2_normalize
from rag.exceptions import EmbeddingError, ModelLoadError
from rag.logging import get_logger

logger = get_logger(__name__)

#: 统计 token 长度时每次喂给 tokenizer 的条数（避免一次性吃满内存）
_TOKENIZE_CHUNK = 256

#: 让 tokenizer 不要因为"超长"反复打警告——真正的截断由 ST 按 max_seq_length 做
_NO_WARN_MAX_LENGTH = 10**9


class BGEEmbedder:
    """本地 BGE 模型封装（懒加载 + 一次性预检）。"""

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self.model_id = config.model
        self.revision = config.revision.strip() or "default"
        self.dim = config.dim
        self.normalize = config.normalize
        self.max_seq_length = config.max_seq_length
        self.batch_size = config.batch_size
        self.device = config.device
        self.query_prefix = config.query_prefix
        self.cache_dir = config.cache_dir

        self.last_stats: EncodeStats | None = None
        #: 模型加载耗时（毫秒），加载前为 None
        self.load_ms: int | None = None

        self._model = None
        self._tokenizer = None

    # ------------------------------------------------------------------ #
    # 加载
    # ------------------------------------------------------------------ #
    def load(self) -> BGEEmbedder:
        """加载模型并校验维度。**维度不符直接失败**，不自动改配置。"""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - 依赖缺失
            raise ModelLoadError(
                "缺少 sentence-transformers，请执行 pip install sentence-transformers"
            ) from exc

        started = time.perf_counter()
        try:
            model = SentenceTransformer(
                self.model_id,
                device=self.device,
                revision=self._config.resolved_revision,
                cache_folder=str(self._cache_path()),
                local_files_only=self._config.local_files_only,
            )
        except Exception as exc:  # 网络、权限、文件损坏都会走到这里
            raise ModelLoadError(
                f"加载模型失败：{self.model_id}（device={self.device}）：{exc}"
            ) from exc

        model.max_seq_length = self.max_seq_length
        tokenizer = model.tokenizer
        if tokenizer is not None:
            # 只关掉"超长"警告；真正的截断仍由 ST 按 max_seq_length 执行
            tokenizer.model_max_length = _NO_WARN_MAX_LENGTH

        # 维度取法在 sentence-transformers 5.x 里改过名，两种都兼容
        dimension_getter = getattr(model, "get_embedding_dimension", None)
        if dimension_getter is None:
            dimension_getter = model.get_sentence_embedding_dimension
        actual_dim = int(dimension_getter() or 0)
        if actual_dim != self.dim:
            raise ModelLoadError(
                f"模型维度不匹配：配置 embedding.dim={self.dim}，实际 {actual_dim}。"
                f"请把 config/settings.yaml 的 embedding.dim 改成 {actual_dim} 后重建索引。"
            )

        self._model = model
        self._tokenizer = tokenizer
        self.load_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "模型加载完成 | model=%s | dim=%s | device=%s | max_seq=%s | %s ms",
            self.model_id,
            actual_dim,
            self.device,
            self.max_seq_length,
            self.load_ms,
        )
        return self

    def _cache_path(self) -> Path:
        path = Path(self.cache_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _ensure_loaded(self):
        if self._model is None:
            self.load()
        return self._model

    # ------------------------------------------------------------------ #
    # 编码
    # ------------------------------------------------------------------ #
    def encode_documents(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        """批量编码文档。

        空文本（或只有空白）**不交给模型**，直接落零向量：
        不同模型对空串的行为不一致（有的给 [CLS]，有的给均值），显式定义更可控。
        """
        items = list(texts)
        size = int(batch_size or self.batch_size)
        if not items:
            self.last_stats = EncodeStats(n_texts=0, batch_size=size)
            return np.zeros((0, self.dim), dtype=np.float32)

        model = self._ensure_loaded()
        started = time.perf_counter()

        cleaned = [text if isinstance(text, str) else "" for text in items]
        non_empty = [index for index, text in enumerate(cleaned) if text.strip()]
        n_empty = len(items) - len(non_empty)
        payload = [cleaned[index] for index in non_empty]

        token_lengths = self._token_lengths(payload)
        n_truncated = sum(1 for length in token_lengths if length > self.max_seq_length)

        vectors = np.zeros((len(items), self.dim), dtype=np.float32)
        if payload:
            raw = model.encode(
                payload,
                batch_size=size,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=False,
            )
            matrix = ensure_float32_matrix(raw, dim=self.dim, context="encode_documents")
            if self.normalize:
                matrix = l2_normalize(matrix)
            vectors[non_empty] = matrix

        took = int((time.perf_counter() - started) * 1000)
        self.last_stats = EncodeStats(
            n_texts=len(items),
            n_empty=n_empty,
            n_truncated=n_truncated,
            max_tokens=max(token_lengths, default=0),
            elapsed_ms=took,
            batch_size=size,
        )
        if n_truncated:
            logger.warning(
                "%s 条文本超过 max_seq_length=%s（最长 %s token），尾部已被截断；"
                "请检查 chunk_size 是否过大",
                n_truncated,
                self.max_seq_length,
                self.last_stats.max_tokens,
            )
        logger.debug(
            "encode_documents | n=%s | empty=%s | truncated=%s | batch=%s | %s ms | %.0f 条/秒",
            len(items),
            n_empty,
            n_truncated,
            size,
            took,
            self.last_stats.texts_per_sec,
        )
        return vectors

    def encode_query(self, text: str) -> np.ndarray:
        """编码单条查询。空查询是调用方的 bug，直接抛错。"""
        cleaned = (text or "").strip()
        if not cleaned:
            raise EmbeddingError("查询文本为空，无法编码")

        payload = f"{self.query_prefix}{cleaned}" if self.query_prefix else cleaned
        model = self._ensure_loaded()

        started = time.perf_counter()
        raw = model.encode(
            [payload],
            batch_size=1,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=False,
        )
        matrix = ensure_float32_matrix(raw, dim=self.dim, context="encode_query")
        if self.normalize:
            matrix = l2_normalize(matrix)

        token_lengths = self._token_lengths([payload])
        took = int((time.perf_counter() - started) * 1000)
        self.last_stats = EncodeStats(
            n_texts=1,
            n_truncated=sum(1 for length in token_lengths if length > self.max_seq_length),
            max_tokens=max(token_lengths, default=0),
            elapsed_ms=took,
            batch_size=1,
        )
        return matrix[0]

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _token_lengths(self, texts: Sequence[str]) -> list[int]:
        """用模型自带 tokenizer 统计 token 数。

        为什么必须做这一步：字符数和 token 数没有固定比例。
        512 个中文字符大约 300–400 个 token，但英文段落、代码块可能超过 512 token，
        此时模型会**静默截断**，向量只代表前半段。
        """
        if not texts or self._tokenizer is None:
            return []
        lengths: list[int] = []
        for offset in range(0, len(texts), _TOKENIZE_CHUNK):
            window = list(texts[offset : offset + _TOKENIZE_CHUNK])
            encoded = self._tokenizer(
                window, add_special_tokens=True, truncation=False, padding=False
            )
            lengths.extend(len(ids) for ids in encoded["input_ids"])
        return lengths

    def describe(self) -> dict[str, object]:
        """写进日志与索引元数据的模型身份信息。"""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "dim": self.dim,
            "normalize": self.normalize,
            "max_seq_length": self.max_seq_length,
            "device": self.device,
            "load_ms": self.load_ms,
        }
