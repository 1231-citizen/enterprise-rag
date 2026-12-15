"""生成层测试：上下文预算、引用解析、拒答闸门（全部离线）。"""

from __future__ import annotations

import pytest

from rag.config import load_config
from rag.exceptions import ConfigError, GenerationError
from rag.generation import (
    Answerer,
    FakeLLM,
    build_context,
    create_llm,
    extract_markers,
)
from rag.generation.context import TRUNCATION_SUFFIX
from rag.schemas import Chunk, DocType, Hit


def make_hit(chunk_id: str, text: str, *, page: int = 1, score: float = 0.9) -> Hit:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id="doc_1",
        filename="员工手册.md",
        doc_type=DocType.MARKDOWN,
        chunk_index=int(chunk_id.lstrip("c") or 0),
        text=text,
        char_start=0,
        char_end=len(text),
        page_no=page,
        page_end=page,
        token_count=10,
        strategy="recursive",
        size=512,
        overlap=64,
    )
    return Hit.from_chunk(chunk, score=score, rank=1, source="dense")


HITS = [
    make_hit("c1", "试用期最长不得超过六个月。", page=1),
    make_hit("c2", "年假天数按工作年限计算。", page=2),
]


# --------------------------------------------------------------------------- #
# 引用标记解析
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("结论。[1]", [1]),
        ("结论。[1][2]", [1, 2]),
        ("结论。[1,3]", [1, 3]),
        ("重复引用 [2] 再 [2]", [2]),
        ("没有任何引用", []),
        ("乱码 [x] 不算", []),
    ],
)
def test_extract_markers(text, expected):
    assert extract_markers(text) == expected


# --------------------------------------------------------------------------- #
# 上下文预算
# --------------------------------------------------------------------------- #
def test_context_numbers_blocks_in_order():
    context = build_context(HITS, max_tokens=1000)

    assert [block.marker for block in context.blocks] == [1, 2]
    assert context.blocks[0].hit.chunk_id == "c1"
    assert context.dropped == 0


def test_context_respects_budget():
    context = build_context(HITS, max_tokens=12)  # 只够第一块

    assert len(context.blocks) == 1
    assert context.dropped == 1
    assert context.total_tokens <= 12


def test_context_always_keeps_first_block_by_truncating():
    long_hit = make_hit("c9", "很长的内容。" * 200)

    context = build_context([long_hit], max_tokens=20)

    assert len(context.blocks) == 1
    assert context.blocks[0].text.endswith(TRUNCATION_SUFFIX)
    assert context.total_tokens <= 20 + 10  # 截断后缀自身会占几个 token


def test_context_dedupes_same_chunk():
    duplicated = [HITS[0], HITS[0].model_copy(update={"score": 0.5, "rank": 2})]

    context = build_context(duplicated, max_tokens=1000)

    assert len(context.blocks) == 1


def test_context_skips_blank_text():
    blank = make_hit("c3", "   ")

    context = build_context([blank], max_tokens=1000)

    assert context.is_empty
    assert context.dropped == 1


# --------------------------------------------------------------------------- #
# Answerer
# --------------------------------------------------------------------------- #
def test_no_hits_refuses_without_calling_llm():
    llm = FakeLLM()
    answer = Answerer(llm).answer("试用期多久", [])

    assert answer.refused is True
    assert answer.text == "未找到依据"
    assert llm.calls == [], "没有证据时不应该花钱调模型"


def test_answer_maps_citations_to_blocks():
    llm = FakeLLM(fixed_text="试用期最长六个月。[1]")
    answer = Answerer(llm).answer("试用期多久", HITS)

    assert answer.refused is False
    assert answer.text.startswith("试用期最长六个月")
    assert [citation.marker for citation in answer.citations] == [1]
    assert answer.citations[0].chunk_id == "c1"
    assert answer.citations[0].filename == "员工手册.md"
    assert answer.used_chunk_ids == ["c1"]
    assert answer.usage.total_tokens == 15
    assert answer.context_tokens > 0


def test_multiple_citations():
    llm = FakeLLM(fixed_text="试用期六个月 [1]，年假按年限计算 [2]。")
    answer = Answerer(llm).answer("制度", HITS)

    assert [citation.marker for citation in answer.citations] == [1, 2]
    assert answer.used_chunk_ids == ["c1", "c2"]


def test_refusal_marker_from_model():
    llm = FakeLLM(fixed_text="未找到依据")
    answer = Answerer(llm).answer("火星移民政策", HITS)

    assert answer.refused is True
    assert answer.citations == []


def test_invalid_marker_is_recorded_not_silently_dropped():
    llm = FakeLLM(fixed_text="结论 [9]。")
    answer = Answerer(llm).answer("问题", HITS)

    assert answer.refused is False
    assert answer.invalid_markers == [9]
    assert answer.citations == []


def test_empty_question_raises():
    with pytest.raises(GenerationError):
        Answerer(FakeLLM()).answer("   ", HITS)


def test_history_is_trimmed_to_limit():
    llm = FakeLLM(fixed_text="好的。[1]")
    history: list[tuple[str, str]] = []
    for index in range(10):
        history.append(("user", f"历史问题{index}"))
        history.append(("assistant", f"历史回答{index}"))

    Answerer(llm, max_history_turns=2).answer("问题", HITS, history=history)

    sent = llm.calls[0]
    # system + 2 轮 × 2 条 + 当前 user
    assert len(sent) == 1 + 4 + 1
    assert sent[1]["content"] == "历史问题8"


def test_prompt_contains_references_with_pages():
    llm = FakeLLM(fixed_text="好。[1]")
    Answerer(llm).answer("问题", HITS)

    user_prompt = llm.calls[0][-1]["content"]
    assert "[1] 来源：员工手册.md 第 1 页" in user_prompt
    assert "【参考资料】" in user_prompt


# --------------------------------------------------------------------------- #
# 客户端构造
# --------------------------------------------------------------------------- #
def test_create_llm_without_key_fails_fast(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = load_config(environ={})

    with pytest.raises(ConfigError):
        create_llm(config.generation)
