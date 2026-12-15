"""Reranker 契约。

Reranker 和 Embedder 的区别就一句话：

- Embedder 是 **bi-encoder**：query 与 doc 分别编码，doc 向量可以预计算 → 快，
  但编码 doc 时看不到 query，细粒度匹配会丢。
- Reranker 是 **cross-encoder**：把 ``(query, doc)`` 拼成一条输入一起过模型，
  query 的每个词都能与 doc 的每个词做注意力 → 准，但**无法预计算**，
  成本是 N 次前向。

所以它只能对候选池重排，不能做全量检索。这个"只能对 N 条做"的限制，
决定了它必须接在召回之后，也决定了 N 的取值是"效果 vs 延迟"的权衡点。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from rag.schemas import Hit


@dataclass(frozen=True)
class RerankStats:
    """一次重排的诊断数据（只进日志与报告）。"""

    n_pairs: int = 0
    elapsed_ms: int = 0
    batch_size: int = 0

    @property
    def pairs_per_sec(self) -> float:
        if self.elapsed_ms <= 0:
            return 0.0
        return round(self.n_pairs * 1000 / self.elapsed_ms, 1)


@runtime_checkable
class Reranker(Protocol):
    """对候选 Hit 重新打分排序。"""

    model_id: str

    def rerank(
        self, query: str, hits: Sequence[Hit], *, top_k: int | None = None
    ) -> list[Hit]:
        """返回重新排序后的 Hit（rank 从 1 重新编号，source 应为 ``rerank``）。"""
