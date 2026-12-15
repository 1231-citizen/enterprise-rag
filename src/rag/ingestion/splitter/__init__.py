"""切分器注册表。

新增一种策略只需要：实现一个 ``BaseSplitter`` 子类 → 在这里注册 →
在 ``ChunkingConfig.strategy`` 的 Literal 里加一个值。
"""

from __future__ import annotations

from rag.config import ChunkingConfig
from rag.exceptions import SplitterError

from .base import DEFAULT_SEPARATORS, BaseSplitter
from .fixed import FixedSizeSplitter
from .recursive import RecursiveSplitter
from .sliding import SlidingWindowSplitter

_REGISTRY: dict[str, type[BaseSplitter]] = {
    FixedSizeSplitter.name: FixedSizeSplitter,
    RecursiveSplitter.name: RecursiveSplitter,
    SlidingWindowSplitter.name: SlidingWindowSplitter,
}

STRATEGIES: tuple[str, ...] = tuple(_REGISTRY)


def create_splitter(config: ChunkingConfig) -> BaseSplitter:
    """按配置构造切分器。"""
    splitter_cls = _REGISTRY.get(config.strategy)
    if splitter_cls is None:
        raise SplitterError(
            f"未知切分策略 {config.strategy!r}，可选：{', '.join(STRATEGIES)}"
        )
    return splitter_cls(
        size=config.size,
        overlap=config.overlap,
        min_chunk_chars=config.min_chunk_chars,
        separators=config.separators,
    )


__all__ = [
    "DEFAULT_SEPARATORS",
    "STRATEGIES",
    "BaseSplitter",
    "FixedSizeSplitter",
    "RecursiveSplitter",
    "SlidingWindowSplitter",
    "create_splitter",
]
