"""实验执行器：固定评测集 + 固定参数，只改一个变量。

每行结果都落盘（Markdown 表格 + 可选 JSON），并且记录**构建耗时**与
**平均检索延迟**——脱离成本的效果对比没有工程意义。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

from rag.config import AppConfig, ChunkingConfig
from rag.embeddings.base import Embedder
from rag.evaluation.dataset import GoldenSample
from rag.evaluation.metrics_retrieval import aggregate, score_retrieval
from rag.index import IndexBuilder, active_dir
from rag.retrieval.pipeline import build_retriever
from rag.storage import SqliteChunkStore
from rag.storage.vector_store import FAISSVectorStore


@dataclass
class ExperimentRow:
    name: str
    mode: str
    strategy: str
    chunk_size: int
    overlap: int
    chunk_count: int
    precision: float
    recall: float
    mrr: float
    hit_rate: float
    coverage: float
    avg_latency_ms: float
    build_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _variant(config: AppConfig, chunking: ChunkingConfig, workdir: Path) -> AppConfig:
    """复制配置并改掉切分参数与索引/数据库位置。"""
    variant = config.model_copy(deep=True)
    variant.chunking = chunking
    variant.paths.index_dir = str(workdir / "index")
    variant.paths.db_path = str(workdir / "rag.db")
    return variant


def run_config(
    config: AppConfig,
    *,
    chunking: ChunkingConfig,
    mode: str,
    questions: list[GoldenSample],
    embedder: Embedder,
    workdir: str | Path,
    k: int = 5,
) -> ExperimentRow:
    """构建一个配置的索引并跑完全部问题。"""
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    variant = _variant(config, chunking, root)

    started = time.perf_counter()
    IndexBuilder(variant, embedder).build(
        variant.paths.corpus_root, force=True, keep_last=2
    )
    build_ms = int((time.perf_counter() - started) * 1000)

    store, meta = FAISSVectorStore.load(active_dir(variant.paths.index_root))
    chunks = SqliteChunkStore(variant.paths.db_file)
    try:
        retriever = build_retriever(
            variant,
            mode,
            embedder=embedder,
            store=store,
            chunk_store=chunks,
            version=meta.index_version,
        )
        scores = []
        latencies: list[int] = []
        for sample in questions:
            if not sample.answerable:
                continue  # 检索指标只在有证据的题上计算
            result = retriever.retrieve(sample.question, top_k=k)
            latencies.append(result.timings.total_ms)
            ordered = chunks.get_chunks(
                meta.index_version, [hit.chunk_id for hit in result.hits]
            )
            ranked = [ordered[hit.chunk_id] for hit in result.hits if hit.chunk_id in ordered]
            scores.append(score_retrieval(ranked, sample.evidence, k=k))
    finally:
        chunks.close()

    metrics = aggregate(scores)
    return ExperimentRow(
        name=f"{chunking.strategy}-{chunking.size}-{chunking.overlap}+{mode}",
        mode=mode,
        strategy=chunking.strategy,
        chunk_size=chunking.size,
        overlap=chunking.overlap,
        chunk_count=meta.chunk_count,
        avg_latency_ms=round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        build_ms=build_ms,
        **metrics,
    )


def run_matrix(
    config: AppConfig,
    *,
    questions: list[GoldenSample],
    embedder: Embedder,
    chunkings: list[ChunkingConfig],
    modes: list[str],
    workdir: str | Path,
    k: int = 5,
) -> list[ExperimentRow]:
    rows: list[ExperimentRow] = []
    for chunking in chunkings:
        for mode in modes:
            rows.append(
                run_config(
                    config,
                    chunking=chunking,
                    mode=mode,
                    questions=questions,
                    embedder=embedder,
                    workdir=workdir,
                    k=k,
                )
            )
    return rows
