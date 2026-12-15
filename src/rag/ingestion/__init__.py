"""文档处理子包：装载 → 清洗 → 切分。"""

from __future__ import annotations

from rag.ingestion.loaders import SUPPORTED_SUFFIXES, load_document
from rag.ingestion.pipeline import (
    PreparedDocument,
    chunk_document,
    ingest_directory,
    iter_supported_files,
    prepare_document,
    summarize,
)
from rag.ingestion.splitter import STRATEGIES, create_splitter

__all__ = [
    "STRATEGIES",
    "SUPPORTED_SUFFIXES",
    "PreparedDocument",
    "chunk_document",
    "create_splitter",
    "ingest_directory",
    "iter_supported_files",
    "load_document",
    "prepare_document",
    "summarize",
]
