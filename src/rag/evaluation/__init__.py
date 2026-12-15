"""评估子包：评测集、检索指标、实验执行、报告。"""

from __future__ import annotations

from rag.evaluation.dataset import (
    EvidenceRef,
    EvidenceSpec,
    GoldenSample,
    load_documents,
    load_golden_set,
)
from rag.evaluation.metrics_retrieval import (
    MIN_OVERLAP,
    RetrievalScore,
    aggregate,
    overlap_ratio,
    score_retrieval,
)
from rag.evaluation.report import best_by, summarize, to_markdown
from rag.evaluation.runner import ExperimentRow, run_config, run_matrix

__all__ = [
    "MIN_OVERLAP",
    "EvidenceRef",
    "EvidenceSpec",
    "ExperimentRow",
    "GoldenSample",
    "RetrievalScore",
    "aggregate",
    "best_by",
    "load_documents",
    "load_golden_set",
    "overlap_ratio",
    "run_config",
    "run_matrix",
    "score_retrieval",
    "summarize",
    "to_markdown",
]
