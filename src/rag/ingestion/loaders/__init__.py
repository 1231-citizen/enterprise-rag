"""装载器注册表：按扩展名分发。"""

from __future__ import annotations

from pathlib import Path

from rag.exceptions import DocumentNotFoundError
from rag.schemas import DocType, LoadedDocument

from .base import (
    SUPPORTED_SUFFIXES,
    BaseLoader,
    RawPage,
    assemble_document,
    decode_bytes,
    read_sha256,
)
from .markdown import MarkdownLoader, convert_markdown, extract_sections
from .pdf import PdfLoader
from .txt import TextLoader

_LOADERS: dict[DocType, BaseLoader] = {
    DocType.TXT: TextLoader(),
    DocType.MARKDOWN: MarkdownLoader(),
    DocType.PDF: PdfLoader(),
}


def get_loader(path: Path) -> BaseLoader:
    """按扩展名取装载器；不支持的扩展名抛 ``UnsupportedFileTypeError``。"""
    return _LOADERS[DocType.from_suffix(Path(path).suffix)]


def load_document(path: str | Path) -> LoadedDocument:
    """解析单个文件为 ``LoadedDocument``。"""
    resolved = Path(path)
    if not resolved.is_file():
        raise DocumentNotFoundError(f"文件不存在：{resolved}")
    return get_loader(resolved).load(resolved)


__all__ = [
    "SUPPORTED_SUFFIXES",
    "BaseLoader",
    "MarkdownLoader",
    "PdfLoader",
    "RawPage",
    "TextLoader",
    "assemble_document",
    "convert_markdown",
    "decode_bytes",
    "extract_sections",
    "get_loader",
    "load_document",
    "read_sha256",
]
