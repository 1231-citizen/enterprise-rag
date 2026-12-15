"""纯文本装载器：最简单，也是检验装配流程的基准。"""

from __future__ import annotations

from pathlib import Path

from rag.ingestion.loaders.base import BaseLoader, RawPage, assemble_document, read_sha256
from rag.schemas import DocType, LoadedDocument


class TextLoader(BaseLoader):
    doc_type = DocType.TXT

    def load(self, path: Path) -> LoadedDocument:
        text = self._read_text(path)
        sha256 = read_sha256(path)
        return assemble_document(
            filename=path.name,
            doc_type=self.doc_type,
            # 纯文本没有页的概念，整篇记为第 1 页
            raw_pages=[RawPage(page_no=1, text=text)],
            sha256=sha256,
            meta={"source": str(path), "encoding": "auto"},
        )
