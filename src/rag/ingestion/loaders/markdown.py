"""Markdown 装载器。

只做"降噪"，不做 HTML 渲染：去掉代码围栏标记、图片、链接地址、行内代码、
强调符号和裸 HTML 标签，保留标题、正文、列表结构和代码内容本身。

**标题行保留 ``##`` 前缀**，这是刻意的：
1. 它让 LLM 在 context 里能看出层级结构；
2. 章节元数据可以在最终文本上用正则精确定位，不受清洗造成的长度变化影响。
"""

from __future__ import annotations

import re
from pathlib import Path

from rag.ingestion.loaders.base import BaseLoader, RawPage, assemble_document, read_sha256
from rag.schemas import DocType, LoadedDocument, SectionRef

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_EMPHASIS_RE = re.compile(r"\*\*|__|`{1,3}|~~")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")


def extract_sections(text: str) -> list[SectionRef]:
    """在最终文本上定位所有标题行，返回 ``(char_start, level, title)``。

    对最终文本计算而不是在转换过程中记录偏移，是因为清洗可能改变文本长度，
    两套坐标系很容易错位——错位后引用页码会指向错误的位置，极难排查。
    """
    sections: list[SectionRef] = []
    offset = 0
    for line in text.split("\n"):
        match = _HEADING_RE.match(line)
        if match:
            title = match.group(2).strip()
            if title:
                sections.append(
                    SectionRef(char_start=offset, level=len(match.group(1)), title=title)
                )
        offset += len(line) + 1
    return sections


def convert_markdown(raw: str) -> str:
    """把 Markdown 文本降噪为纯文本，保留标题行与代码块内容。"""
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    output: list[str] = []
    in_fence = False

    for line in raw.split("\n"):
        if _FENCE_RE.match(line):
            # 围栏行本身丢弃，围栏内的内容原样保留（技术文档里代码往往是答案）
            in_fence = not in_fence
            continue
        if not in_fence:
            line = _IMAGE_RE.sub(r"\1", line)
            line = _LINK_RE.sub(r"\1", line)
            line = _EMPHASIS_RE.sub("", line)
            line = _HTML_TAG_RE.sub("", line)
        if not output and not line.strip():
            continue  # 丢掉开头空行，避免全文以空白开头
        output.append(line.rstrip())

    while output and not output[-1].strip():
        output.pop()
    return "\n".join(output)


class MarkdownLoader(BaseLoader):
    doc_type = DocType.MARKDOWN

    def load(self, path: Path) -> LoadedDocument:
        raw = self._read_text(path)
        text = convert_markdown(raw)
        sha256 = read_sha256(path)
        return assemble_document(
            filename=path.name,
            doc_type=self.doc_type,
            raw_pages=[RawPage(page_no=1, text=text)],
            sha256=sha256,
            annotate=extract_sections,
            meta={"source": str(path)},
        )
