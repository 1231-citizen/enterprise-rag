"""切分器测试。

核心是**不变量测试**：三种策略、多组参数，都必须满足
``chunk.text == doc.text[start:end]``、块长 ≤ size、区间单调、页码正确。
把这些钉死之后，切分逻辑怎么改都不会悄悄破坏引用与评估。
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from rag.config import ChunkingConfig
from rag.exceptions import SplitterError
from rag.ingestion.loaders.base import RawPage, assemble_document
from rag.ingestion.splitter import (
    STRATEGIES,
    FixedSizeSplitter,
    RecursiveSplitter,
    SlidingWindowSplitter,
    create_splitter,
)
from rag.schemas import DocType, LoadedDocument

SAMPLE = (
    "第一段内容。这里讲试用期的约定方式。试用期最长不得超过六个月。\n\n"
    "第二段内容！年假天数按工作年限计算。满一年不满十年的，年假五天。\n\n"
    "第三段内容？报销需要在十个工作日内提交。超过期限不再受理。\n\n"
    "第四段内容；包含英文 ABC 与数字 12345。这是一段相对较长的说明文字，用于测试切分边界。\n\n"
)


def make_doc(text: str = SAMPLE) -> LoadedDocument:
    return assemble_document(
        filename="sample.txt",
        doc_type=DocType.TXT,
        raw_pages=[RawPage(page_no=1, text=text)],
        sha256="a" * 64,
    )


# --------------------------------------------------------------------------- #
# 不变量
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(("size", "overlap"), [(64, 0), (64, 16), (120, 40), (512, 64)])
def test_invariants_hold_for_every_strategy(strategy, size, overlap):
    document = make_doc()
    splitter = create_splitter(
        ChunkingConfig(strategy=strategy, size=size, overlap=overlap)
    )

    chunks = splitter.split(document)

    assert chunks, "文档非空时必须至少产出一个 chunk"
    for chunk in chunks:
        # 1. 偏移与文本严格对应（引用页码、金标准字符区间都依赖它）
        assert chunk.text == document.text[chunk.char_start:chunk.char_end]
        # 2. 块长不超过配置
        assert len(chunk.text) <= size
        # 3. 起止页正确
        assert chunk.page_no == document.page_at(chunk.char_start).page_no
        assert chunk.page_end == document.page_at(chunk.char_end - 1).page_no
        # 4. 元数据齐全
        assert chunk.doc_id == document.doc_id
        assert chunk.strategy == strategy
        assert chunk.token_count > 0
        assert chunk.citation()

    starts = [chunk.char_start for chunk in chunks]
    assert starts == sorted(starts), "区间必须单调"
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids)), "chunk_id 必须唯一"


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zero_overlap_chunks_do_not_overlap(strategy):
    document = make_doc()
    chunks = create_splitter(
        ChunkingConfig(strategy=strategy, size=80, overlap=0)
    ).split(document)

    for previous, current in pairwise(chunks):
        assert current.char_start >= previous.char_end


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_short_document_yields_single_chunk(strategy):
    document = make_doc("很短的一句话。")
    chunks = create_splitter(ChunkingConfig(strategy=strategy, size=512, overlap=64)).split(
        document
    )
    assert len(chunks) == 1
    assert chunks[0].text == "很短的一句话。"


# --------------------------------------------------------------------------- #
# 各自的行为特征
# --------------------------------------------------------------------------- #
def test_fixed_size_uses_constant_stride():
    document = make_doc("a" * 250)  # 无标点，强制硬切

    chunks = FixedSizeSplitter(100, 20).split(document)

    assert [chunk.char_start for chunk in chunks] == [0, 80, 160]
    assert [len(chunk.text) for chunk in chunks] == [100, 100, 90]


def test_recursive_prefers_sentence_boundaries():
    document = make_doc("甲乙丙丁戊。己庚辛壬癸。" * 8)  # 每句 6 字

    chunks = RecursiveSplitter(40, 8).split(document)

    assert len(chunks) > 2
    for chunk in chunks:
        assert chunk.text.endswith("。"), f"块尾应在句号后：{chunk.text!r}"


def test_recursive_overlap_is_present():
    document = make_doc("甲乙丙丁戊。己庚辛壬癸。" * 8)

    chunks = RecursiveSplitter(40, 10).split(document)

    overlaps = [
        len(set(range(previous.char_start, previous.char_end))
            & set(range(current.char_start, current.char_end)))
        for previous, current in pairwise(chunks)
    ]
    assert max(overlaps) > 0, "配置了 overlap 却没产生任何重叠，说明回退逻辑失效"


def test_sliding_chunks_are_sentence_complete():
    document = make_doc()

    chunks = SlidingWindowSplitter(60, 20).split(document)

    assert len(chunks) > 2
    for chunk in chunks:
        assert chunk.text.rstrip()[-1] in "。！？；", f"块尾不是句末标点：{chunk.text!r}"


def test_sliding_and_recursive_differ_in_chunk_count():
    """两种策略必须真的不同，否则实验对比毫无意义。"""
    document = make_doc(SAMPLE * 3)
    recursive = RecursiveSplitter(80, 16).split(document)
    sliding = SlidingWindowSplitter(80, 16).split(document)

    assert [c.char_start for c in recursive] != [c.char_start for c in sliding]


# --------------------------------------------------------------------------- #
# 参数校验与稳定性
# --------------------------------------------------------------------------- #
def test_overlap_must_be_smaller_than_size():
    with pytest.raises(SplitterError):
        FixedSizeSplitter(100, 100)
    with pytest.raises(SplitterError):
        FixedSizeSplitter(100, -1)
    with pytest.raises(SplitterError):
        FixedSizeSplitter(0, 0)


def test_chunk_ids_are_deterministic():
    document = make_doc()
    first = RecursiveSplitter(120, 30).split(document)
    second = RecursiveSplitter(120, 30).split(document)

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_chunk_ids_change_with_parameters():
    document = make_doc()
    first = RecursiveSplitter(120, 30).split(document)
    second = RecursiveSplitter(120, 10).split(document)

    assert first[0].chunk_id != second[0].chunk_id


def test_min_chunk_chars_drops_slivers():
    document = make_doc("甲。\n\n" + "乙" * 200)
    splitter = RecursiveSplitter(100, 0, min_chunk_chars=20)

    chunks = splitter.split(document)

    assert all(len(chunk.text) >= 20 for chunk in chunks)
    assert splitter.last_dropped >= 1
