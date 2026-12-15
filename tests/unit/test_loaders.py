"""装载器测试：偏移、页码、元数据、异常路径。"""

from __future__ import annotations

import pytest

from pdf_factory import build_pdf
from rag.exceptions import EmptyDocumentError, UnsupportedFileTypeError
from rag.ingestion.loaders import load_document
from rag.schemas import DocType


def test_txt_loader_single_page(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("第一段。\n\n第二段。", encoding="utf-8")

    document = load_document(path)

    assert document.doc_type is DocType.TXT
    assert document.n_pages == 1
    assert document.text == "第一段。\n\n第二段。"
    assert document.doc_id.startswith("doc_")
    assert document.n_chars == len(document.text)


def test_doc_id_is_content_addressed(tmp_path):
    """相同内容不同文件名 → 同一个 doc_id，上传去重才有意义。"""
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("相同的内容", encoding="utf-8")
    second.write_text("相同的内容", encoding="utf-8")

    assert load_document(first).doc_id == load_document(second).doc_id


def test_gbk_file_is_decoded(tmp_path):
    path = tmp_path / "gbk.txt"
    path.write_bytes("中文内容测试".encode("gb18030"))

    assert "中文内容测试" in load_document(path).text


def test_markdown_sections_have_precise_offsets(tmp_path):
    path = tmp_path / "handbook.md"
    path.write_text("# 总则\n\n正文A。\n\n## 细则\n\n正文B。\n", encoding="utf-8")

    document = load_document(path)

    assert [section.title for section in document.sections] == ["总则", "细则"]
    for section in document.sections:
        # 标题行的偏移必须精确指向标题本身
        assert document.text[section.char_start:].startswith("#" * section.level)


def test_markdown_markup_removed(tmp_path):
    path = tmp_path / "note.md"
    path.write_text(
        "## 标题\n**重点**文字 [链接](https://example.com) ![图](a.png) `code`\n",
        encoding="utf-8",
    )

    text = load_document(path).text

    assert "**" not in text
    assert "https://" not in text
    assert "a.png" not in text
    assert "重点文字" in text
    assert text.startswith("## 标题")


def test_unsupported_suffix_rejected(tmp_path):
    path = tmp_path / "report.docx"
    path.write_bytes(b"not supported")

    with pytest.raises(UnsupportedFileTypeError):
        load_document(path)


def test_whitespace_only_document_raises(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n\t  ", encoding="utf-8")

    with pytest.raises(EmptyDocumentError):
        load_document(path)


def test_pdf_pages_offsets_and_header_removal(tmp_path):
    pdf_bytes = build_pdf(
        [
            "ACME CONFIDENTIAL\nPage 1 of 3\nAlpha policy text.",
            "ACME CONFIDENTIAL\nPage 2 of 3\nBeta policy text.",
            "ACME CONFIDENTIAL\nPage 3 of 3\nGamma policy text.",
        ]
    )
    path = tmp_path / "doc.pdf"
    path.write_bytes(pdf_bytes)

    document = load_document(path)

    assert document.doc_type is DocType.PDF
    assert document.n_pages == 3
    assert document.meta["n_pdf_pages"] == 3

    # 页眉与页码在多页重复 → 被剔除
    assert "CONFIDENTIAL" not in document.text
    for marker in ("Alpha", "Beta", "Gamma"):
        assert marker in document.text

    # 全文偏移能正确映射回页码
    assert document.page_at(document.text.index("Alpha")).page_no == 1
    assert document.page_at(document.text.index("Beta")).page_no == 2
    assert document.page_at(document.text.index("Gamma")).page_no == 3
