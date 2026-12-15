"""PDF 装载器。

范围声明（写进 README，避免面试时被问倒）：
- **只支持文字型 PDF**。扫描件没有文本层，``extract_text()`` 返回空，需要 OCR，本项目不做。
- 不做版面还原（双栏、表格）。pypdf 按内容流顺序取字，双栏 PDF 可能串行，
  这是已知局限，靠"文本顺序 + 递归切分"部分缓解。
- 逐页容错：某一页解析失败只丢这一页，不让整篇文档报废。
"""

from __future__ import annotations

from pathlib import Path

from rag.exceptions import DocumentParseError
from rag.ingestion.loaders.base import BaseLoader, RawPage, assemble_document, read_sha256
from rag.logging import get_logger
from rag.schemas import DocType, LoadedDocument

logger = get_logger(__name__)

#: 平均每页字符数低于该阈值，极可能是扫描件
_SCANNED_HINT_CHARS_PER_PAGE = 20


class PdfLoader(BaseLoader):
    doc_type = DocType.PDF

    def load(self, path: Path) -> LoadedDocument:
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - 依赖缺失时的提示
            raise DocumentParseError("缺少依赖 pypdf，请执行 pip install pypdf") from exc

        sha256 = read_sha256(path)
        try:
            reader = PdfReader(str(path))
        except Exception as exc:  # pypdf 对损坏文件抛的异常类型不统一
            raise DocumentParseError(f"PDF 打开失败：{path.name}：{exc}") from exc

        if getattr(reader, "is_encrypted", False):
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:
                raise DocumentParseError(f"PDF 已加密，无法解析：{path.name}") from exc
            if not unlocked:
                raise DocumentParseError(f"PDF 已加密且需要密码：{path.name}")

        raw_pages: list[RawPage] = []
        failed_pages = 0
        for index, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # 单页失败不影响整篇
                logger.warning("PDF 第 %s 页解析失败：%s（%s）", index + 1, path.name, exc)
                text = ""
                failed_pages += 1
            raw_pages.append(RawPage(page_no=index + 1, text=text))

        total_chars = sum(len(page.text.strip()) for page in raw_pages)
        avg_chars = total_chars / max(len(raw_pages), 1)
        if raw_pages and avg_chars < _SCANNED_HINT_CHARS_PER_PAGE:
            logger.warning(
                "PDF 平均每页仅 %.1f 字符，可能是扫描件（无文本层）：%s", avg_chars, path.name
            )

        metadata = self._safe_metadata(reader)
        return assemble_document(
            filename=path.name,
            doc_type=self.doc_type,
            raw_pages=raw_pages,
            sha256=sha256,
            meta={
                "source": str(path),
                "n_pdf_pages": len(raw_pages),
                "failed_pages": failed_pages,
                "avg_chars_per_page": round(avg_chars, 1),
                "pdf_metadata": metadata,
            },
        )

    @staticmethod
    def _safe_metadata(reader: object) -> dict[str, str]:
        """PDF 元数据经常是乱码或 None，这里只做尽力提取，失败就返回空。"""
        try:
            raw = getattr(reader, "metadata", None)
            if not raw:
                return {}
            result: dict[str, str] = {}
            for key in ("title", "author", "subject", "creator"):
                value = getattr(raw, key, None)
                if value:
                    result[key] = str(value)
            return result
        except Exception:  # pragma: no cover - 元数据不影响主流程
            return {}
