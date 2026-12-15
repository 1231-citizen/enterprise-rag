"""文档处理管道：解析 → 清洗 → 切分 → 统计。

这一层是"用例编排"，不含算法细节，也不碰数据库。
Phase 2 的向量化会接在 :func:`prepare_document` 的返回值后面，
所以它的返回结构要稳定：``LoadedDocument`` + ``list[Chunk]``。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rag.config import ChunkingConfig
from rag.exceptions import EmptyDocumentError, RagError
from rag.ingestion.loaders import SUPPORTED_SUFFIXES, load_document
from rag.ingestion.splitter import create_splitter
from rag.logging import get_logger
from rag.schemas import Chunk, IngestResult, LoadedDocument

logger = get_logger(__name__)


@dataclass
class PreparedDocument:
    """一份文档的完整处理产物。"""

    document: LoadedDocument
    chunks: list[Chunk]
    result: IngestResult


def chunk_document(
    document: LoadedDocument, config: ChunkingConfig
) -> tuple[list[Chunk], int]:
    """切分文档，返回 ``(chunks, 被丢弃的过短片段数)``。"""
    splitter = create_splitter(config)
    chunks = splitter.split(document)
    return chunks, splitter.last_dropped


def prepare_document(path: str | Path, config: ChunkingConfig) -> PreparedDocument:
    """处理单个文件。失败时抛 ``IngestError`` 子类。"""
    resolved = Path(path)
    started = time.perf_counter()

    document = load_document(resolved)
    chunks, dropped = chunk_document(document, config)
    if not chunks:
        raise EmptyDocumentError(f"{resolved.name}：切分后没有产生任何 chunk")

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    lengths = [len(chunk.text) for chunk in chunks]
    result = IngestResult(
        filename=document.filename,
        doc_id=document.doc_id,
        doc_type=document.doc_type,
        n_chars=document.n_chars,
        n_pages=document.n_pages,
        n_chunks=len(chunks),
        n_dropped=dropped,
        avg_chunk_chars=round(sum(lengths) / len(lengths), 1),
        min_chunk_chars=min(lengths),
        max_chunk_chars=max(lengths),
        strategy=config.strategy,
        elapsed_ms=elapsed_ms,
    )

    logger.info(
        "解析完成 %s | %s 字符 | %s 页 | %s chunk | 平均 %.0f 字符 | 丢弃 %s | %s ms",
        result.filename,
        result.n_chars,
        result.n_pages,
        result.n_chunks,
        result.avg_chunk_chars,
        result.n_dropped,
        result.elapsed_ms,
    )
    return PreparedDocument(document=document, chunks=chunks, result=result)


def iter_supported_files(directory: str | Path, *, recursive: bool = True) -> list[Path]:
    """列出目录下受支持的文档，按路径排序保证可复现。"""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"不是目录：{root}")
    pattern = "**/*" if recursive else "*"
    files = [
        path
        for path in root.glob(pattern)
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return sorted(files)


def ingest_directory(
    directory: str | Path,
    config: ChunkingConfig,
    *,
    recursive: bool = True,
) -> list[IngestResult]:
    """批量处理目录，**单文件失败不影响其他文件**（企业语料里脏文件是常态）。"""
    files = iter_supported_files(directory, recursive=recursive)
    if not files:
        logger.warning("目录中没有受支持的文档：%s", directory)
        return []

    results: list[IngestResult] = []
    for path in files:
        try:
            prepared = prepare_document(path, config)
            results.append(prepared.result)
        except RagError as exc:
            logger.error("处理失败 %s：%s", path.name, exc)
            results.append(
                IngestResult(
                    filename=path.name,
                    doc_id="",
                    doc_type=_guess_doc_type_safe(path.suffix),
                    n_chars=0,
                    n_pages=0,
                    n_chunks=0,
                    n_dropped=0,
                    avg_chunk_chars=0.0,
                    min_chunk_chars=0,
                    max_chunk_chars=0,
                    strategy=config.strategy,
                    elapsed_ms=0,
                    error=f"{exc.code}: {exc.message}",
                )
            )
    return results


def summarize(results: Sequence[IngestResult]) -> dict[str, float | int]:
    """给 CLI / API 的一句话统计。"""
    ok = [item for item in results if item.ok]
    return {
        "files": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "chunks": sum(item.n_chunks for item in ok),
        "chars": sum(item.n_chars for item in ok),
        "avg_chunks_per_file": round(sum(item.n_chunks for item in ok) / len(ok), 1) if ok else 0,
    }


def _guess_doc_type_safe(suffix: str):
    from rag.schemas import DocType

    try:
        return DocType.from_suffix(suffix)
    except RagError:
        return DocType.TXT
