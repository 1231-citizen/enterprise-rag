"""装载器基类，以及"多页文本 → LoadedDocument"的统一装配流程。

所有格式共用一条装配路径，好处是偏移计算只有一处实现：
解析器只需老老实实交出 ``[(page_no, text), ...]``，不必关心偏移、去重、校验。
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from rag.exceptions import DocumentParseError, EmptyDocumentError
from rag.ingestion.cleaner import normalize_page_text, strip_repeated_lines
from rag.schemas import DocType, LoadedDocument, Page, SectionRef

#: 页与页之间插入的分隔符。它不是任何一页的内容，但会让跨页 chunk 有换行。
PAGE_JOINER = "\n"

SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".pdf", ".txt", ".md", ".markdown"})


@dataclass(frozen=True)
class RawPage:
    """解析器交出的原始页文本（尚未清洗）。"""

    page_no: int
    text: str


def read_sha256(path: Path) -> str:
    """对文件字节做 sha256，作为文档去重与 doc_id 的依据。"""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise DocumentParseError(f"无法读取文件 {path.name}：{exc}") from exc
    return digest.hexdigest()


def decode_bytes(data: bytes) -> str:
    """按常见编码依次尝试解码。

    顺序有意义：UTF-8 是首选；失败则按中文 Windows 环境的现实情况试 GB18030
    （它能覆盖 GBK/GB2312，且几乎不会解码失败）；最后兜底替换非法字节，
    保证不因为一两个坏字节整篇文档报废。
    """
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def assemble_document(
    *,
    filename: str,
    doc_type: DocType,
    raw_pages: Sequence[RawPage],
    sha256: str,
    sections: Sequence[SectionRef] = (),
    annotate: Callable[[str], Sequence[SectionRef]] | None = None,
    meta: Mapping[str, Any] | None = None,
    clean: bool = True,
) -> LoadedDocument:
    """清洗各页文本并拼接成规范化全文，同时计算每页的全局偏移。

    :param annotate: 需要结构化元数据（如 Markdown 标题）的格式传入的回调，
                     它拿到的是**最终文本**，因此可以安全地返回精确偏移
    :param clean: True 时执行跨页的页眉页脚剔除；已自行处理的格式可置 False
    :raises EmptyDocumentError: 清洗后没有任何文本（典型是扫描版 PDF）
    """
    if not raw_pages:
        raise EmptyDocumentError(f"{filename}：没有解析出任何页")

    cleaned = [normalize_page_text(page.text) for page in raw_pages]
    if clean:
        cleaned = strip_repeated_lines(cleaned)

    parts: list[str] = []
    pages: list[Page] = []
    cursor = 0
    for raw_page, text in zip(raw_pages, cleaned, strict=True):
        if not text:
            # 空页直接跳过：保留它只会让 page_at() 返回一个没有文本的页
            continue
        start = cursor
        parts.append(text)
        cursor += len(text)
        pages.append(Page(page_no=raw_page.page_no, char_start=start, char_end=cursor))
        parts.append(PAGE_JOINER)
        cursor += len(PAGE_JOINER)

    if not pages:
        raise EmptyDocumentError(
            f"{filename}：清洗后没有可用文本。若为扫描版 PDF，需先做 OCR（本项目暂不支持）"
        )

    if parts and parts[-1] == PAGE_JOINER:
        parts.pop()

    text = "".join(parts)
    resolved_sections = list(sections)
    if annotate is not None and not resolved_sections:
        resolved_sections = list(annotate(text))

    document = LoadedDocument(
        doc_id=f"doc_{sha256[:12]}",
        filename=filename,
        doc_type=doc_type,
        sha256=sha256,
        text=text,
        pages=pages,
        sections=resolved_sections,
        meta=dict(meta or {}),
    )
    return document


class BaseLoader(ABC):
    """格式解析器：把文件变成 ``LoadedDocument``。"""

    doc_type: ClassVar[DocType]

    @abstractmethod
    def load(self, path: Path) -> LoadedDocument:
        """解析文件。失败时抛 :class:`DocumentParseError` 或 :class:`EmptyDocumentError`。"""

    def _read_text(self, path: Path) -> str:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise DocumentParseError(f"无法读取文件 {path.name}：{exc}") from exc
        return decode_bytes(data)
