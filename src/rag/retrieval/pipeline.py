"""检索模式装配：把配置翻译成一个可用的 Retriever。

这一层是**唯一**同时认识 Dense / Sparse / Hybrid / Rerank 的地方。
放成工厂而不是塞进 CLI，是因为 P4 的 API 也要用同一套装配逻辑——
如果要改"hybrid 之后接不接 rerank"，只改这一个函数。

四种模式的分数语义完全不同，调用方必须知道自己在看什么：

=====  ==============  ==========================
模式    score 含义        threshold 作用对象
=====  ==============  ==========================
dense   余弦 [0,1]      余弦
sparse  BM25（无上界）   BM25 分
hybrid  RRF（约 0.01）  **不生效**
rerank  sigmoid [0,1]  重排分
=====  ==============  ==========================
"""

from __future__ import annotations

from typing import Literal

from rag.config import AppConfig
from rag.embeddings.base import Embedder
from rag.exceptions import RetrievalError
from rag.rerank import create_reranker
from rag.retrieval.dense import DenseRetriever
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.reranked import RerankedRetriever
from rag.retrieval.sparse import SparseRetriever
from rag.retrieval.tokenizer import create_tokenizer
from rag.storage.chunk_store import ChunkStore
from rag.storage.vector_store.base import VectorStore

RetrievalMode = Literal["dense", "sparse", "hybrid", "hybrid+rerank"]

MODES: tuple[str, ...] = ("dense", "sparse", "hybrid", "hybrid+rerank")


def build_retriever(
    config: AppConfig,
    mode: str,
    *,
    embedder: Embedder | None,
    store: VectorStore | None,
    chunk_store: ChunkStore,
    version: str,
):
    """按模式装配检索器。

    sparse 模式不需要 embedder / 向量库（传 None 即可），避免为了跑
    BM25 白白加载一次 500MB 的 embedding 模型。
    """
    key = (mode or "").strip().lower()
    if key == "rerank":  # 允许简写
        key = "hybrid+rerank"
    if key not in MODES:
        raise RetrievalError(f"未知检索模式：{mode!r}（可选：{' / '.join(MODES)}）")

    retrieval = config.retrieval

    if key == "sparse":
        return SparseRetriever(
            chunk_store,
            version=version,
            tokenizer=create_tokenizer(retrieval.tokenizer),
            top_k=retrieval.sparse_top_n,
            k1=retrieval.sparse_k1,
            b=retrieval.sparse_b,
        )

    if embedder is None or store is None:
        raise RetrievalError(f"模式 {key} 需要 embedder 与向量库")

    dense = DenseRetriever(
        embedder,
        store,
        chunk_store,
        version=version,
        top_k=retrieval.dense_top_n,
        threshold=retrieval.score_threshold,
    )
    if key == "dense":
        return dense

    sparse = SparseRetriever(
        chunk_store,
        version=version,
        tokenizer=create_tokenizer(retrieval.tokenizer),
        top_k=retrieval.sparse_top_n,
        k1=retrieval.sparse_k1,
        b=retrieval.sparse_b,
    )
    hybrid = HybridRetriever(
        dense,
        sparse,
        fusion=retrieval.fusion,
        rrf_k=retrieval.rrf_k,
        alpha=retrieval.hybrid_alpha,
        top_k=retrieval.final_top_k,
    )
    if key == "hybrid":
        return hybrid

    return RerankedRetriever(
        hybrid,
        create_reranker(config),
        top_n=retrieval.rerank_top_n,
        top_k=retrieval.final_top_k,
    )
