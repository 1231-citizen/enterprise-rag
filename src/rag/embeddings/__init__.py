"""Embedding 子包：契约、实现、缓存装饰器、工厂。

工厂放在这里而不是 ``embeddings/base.py``，是因为"选哪个实现、要不要加缓存"属于装配，
不是契约的一部分——契约文件不应该 import 具体实现。
"""

from __future__ import annotations

from rag.config import EmbeddingConfig
from rag.embeddings.base import (
    Embedder,
    EncodeStats,
    ensure_float32_matrix,
    l2_normalize,
)
from rag.embeddings.bge import BGEEmbedder
from rag.embeddings.cache import (
    CachedEmbedder,
    CacheBackend,
    CacheStats,
    MemoryCache,
    SqliteCache,
    create_cache_backend,
    embedding_fingerprint,
)
from rag.embeddings.fake import FakeEmbedder
from rag.exceptions import ConfigError

#: provider 别名 → 实现。新增实现只需要在这里登记。
_ALIASES = {
    "bge": "bge",
    "sentence-transformers": "bge",
    "sentence_transformers": "bge",
    "fake": "fake",
}


def create_embedder(
    config: EmbeddingConfig,
    *,
    load: bool = True,
    with_cache: bool | None = None,
) -> Embedder:
    """按配置构造 Embedder，可选套一层缓存装饰器。

    :param load: 是否立即加载模型。CLI 里传 True，尽早暴露下载/维度问题。
    :param with_cache: None 表示跟随 ``config.cache_enabled``；
                       显式 True/False 可覆盖配置（测试与实验常用）。
    """
    provider = _ALIASES.get((config.provider or "").strip().lower())
    if provider is None:
        raise ConfigError(
            f"未知的 embedding provider：{config.provider!r}（可选：bge / fake）"
        )

    if provider == "fake":
        inner: Embedder = FakeEmbedder(
            dim=config.dim,
            normalize=config.normalize,
            max_seq_length=config.max_seq_length,
        )
    else:
        embedder = BGEEmbedder(config)
        inner = embedder.load() if load else embedder

    enabled = config.cache_enabled if with_cache is None else with_cache
    if not enabled:
        return inner

    return CachedEmbedder(
        inner,
        create_cache_backend(config),
        fingerprint=embedding_fingerprint(config),
    )


__all__ = [
    "BGEEmbedder",
    "CacheBackend",
    "CacheStats",
    "CachedEmbedder",
    "Embedder",
    "EncodeStats",
    "FakeEmbedder",
    "MemoryCache",
    "SqliteCache",
    "create_cache_backend",
    "create_embedder",
    "embedding_fingerprint",
    "ensure_float32_matrix",
    "l2_normalize",
]
