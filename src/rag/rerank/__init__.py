"""重排子包：契约、BGE 实现、假实现、工厂。"""

from __future__ import annotations

from rag.config import AppConfig
from rag.exceptions import ConfigError
from rag.rerank.base import Reranker, RerankStats
from rag.rerank.bge import BgeReranker
from rag.rerank.fake import FakeReranker


def create_reranker(config: AppConfig, *, load: bool = True) -> Reranker:
    """按配置构造重排器。

    ``load=False`` 时只构造不加载：CLI 里先做"索引是否存在"等前置检查，
    避免白等一次 1.1GB 模型的加载。
    """
    provider = (config.retrieval.rerank_provider or "").strip().lower()
    if provider == "fake":
        return FakeReranker()
    if provider == "bge":
        reranker = BgeReranker(
            config.retrieval.rerank_model,
            device=config.embedding.device,
            batch_size=config.retrieval.rerank_batch_size,
            max_length=config.retrieval.rerank_max_length,
            score_type=config.retrieval.rerank_score_type,
            cache_dir=config.embedding.cache_dir,
            local_files_only=config.embedding.local_files_only,
        )
        return reranker.load() if load else reranker
    raise ConfigError(
        f"未知的 rerank_provider：{config.retrieval.rerank_provider!r}（可选：bge / fake）"
    )


__all__ = [
    "BgeReranker",
    "FakeReranker",
    "RerankStats",
    "Reranker",
    "create_reranker",
]
