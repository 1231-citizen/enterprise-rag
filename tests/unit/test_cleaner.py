"""清洗层测试：每一条清洗规则都要有对应的反例，否则规则会被越加越多。"""

from __future__ import annotations

from rag.ingestion.cleaner import line_signature, normalize_page_text, strip_repeated_lines


def test_newlines_normalized():
    assert normalize_page_text("a\r\nb\rc") == "a\nb\nc"


def test_invisible_characters_removed():
    raw = "第一\u200b段\ufeff文字\u3000空格"
    cleaned = normalize_page_text(raw)

    assert "\u200b" not in cleaned
    assert "\ufeff" not in cleaned
    assert cleaned == "第一段文字 空格"


def test_english_line_break_hyphen_repaired():
    assert normalize_page_text("well-\nknown issue") == "wellknown issue"


def test_blank_lines_collapsed_to_one_blank():
    assert normalize_page_text("a\n\n\n\n\nb") == "a\n\nb"


def test_leading_trailing_whitespace_stripped():
    assert normalize_page_text("\n\n  内容  \n\n") == "内容"


def test_line_signature_normalizes_digits_and_spaces():
    assert line_signature("第 3 页") == line_signature("第 12 页")
    assert line_signature("  ") == ""
    assert line_signature("ACME   内部资料") == "ACME 内部资料"


def test_repeated_header_and_page_number_removed():
    bodies = ["正文内容甲", "正文内容乙", "正文内容丙", "正文内容丁"]
    pages = [
        f"ACME 内部资料\n第 {index} 页\n{body}"
        for index, body in enumerate(bodies, start=1)
    ]

    cleaned = strip_repeated_lines(pages)

    assert len(cleaned) == 4
    for page in cleaned:
        assert "ACME" not in page
        assert "页" not in page
    assert cleaned == bodies


def test_two_page_document_is_left_untouched():
    """2 页文档里的"重复行"很可能是正文重复，不能删。"""
    pages = ["标题\n正文", "标题\n正文"]
    assert strip_repeated_lines(pages) == pages


def test_repeated_content_below_ratio_is_kept():
    pages = [
        "重要提示\n正文甲",
        "重要提示\n正文乙",
        "正文丙",
        "正文丁",
    ]
    # 4 页 × 0.75 → 阈值 3；只出现在 2 页的行必须保留
    cleaned = strip_repeated_lines(pages, ratio=0.75)

    assert cleaned == pages


def test_long_repeated_paragraph_is_never_treated_as_header():
    """长段落即使多页重复也不能删——那是正文，不是版式噪音。"""
    paragraph = "这是一段很长的正文内容，长度超过页眉页脚判定阈值，不应该被当作页眉删除。" * 4
    pages = [f"{paragraph}\n正文{name}" for name in ("甲", "乙", "丙", "丁")]

    cleaned = strip_repeated_lines(pages)

    assert all(paragraph in page for page in cleaned)


def test_repeated_line_in_page_middle_is_kept():
    """页首尾以外的重复行不删：正文里的小标题在每页出现是正常的。"""
    pages = [
        f"页眉\n正文{name}一\n正文{name}二\n一、适用范围\n正文{name}三\n正文{name}四\n页脚"
        for name in ("甲", "乙", "丙", "丁")
    ]

    cleaned = strip_repeated_lines(pages)

    assert all("一、适用范围" in page for page in cleaned)
    assert all("页眉" not in page and "页脚" not in page for page in cleaned)
