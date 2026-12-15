"""评测层测试：评测集解析、检索指标、实验执行、生成指标（离线）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import ChunkingConfig, load_config
from rag.embeddings import FakeEmbedder
from rag.evaluation import (
    aggregate,
    load_golden_set,
    run_config,
    score_retrieval,
)
from rag.evaluation.metrics_generation import (
    answer_relevance,
    build_judge,
    context_relevance,
    faithfulness,
)
from rag.exceptions import ConfigError
from rag.schemas import Chunk, DocType

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus"
GOLDEN = ROOT / "data" / "golden" / "qa.jsonl"


def make_chunk(
    chunk_id: str, text: str, *, start: int, end: int, doc_id: str = "doc_1"
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        filename="员工手册.md",
        doc_type=DocType.MARKDOWN,
        chunk_index=0,
        text=text,
        char_start=start,
        char_end=end,
        page_no=1,
        page_end=1,
        token_count=10,
        strategy="recursive",
        size=512,
        overlap=64,
    )


# --------------------------------------------------------------------------- #
# 评测集
# --------------------------------------------------------------------------- #
def test_golden_set_loads_and_resolves_evidence():
    samples, warnings = load_golden_set(GOLDEN, CORPUS)

    assert len(samples) == 12
    answerable = [sample for sample in samples if sample.answerable]
    assert len(answerable) == 10
    for sample in answerable:
        for ref in sample.evidence:
            assert ref.char_end > ref.char_start
            assert ref.length >= 4
    assert warnings == []


def test_missing_evidence_raises(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"qid": "x", "question": "问题", "evidence": [{"filename": "sample_handbook.md", '
        '"text": "这段文字在语料里根本不存在"}]}',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as excinfo:
        load_golden_set(bad, CORPUS)

    assert "找不到" in str(excinfo.value)


def test_unknown_document_raises(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"qid": "x", "question": "问题", "evidence": '
        '[{"filename": "nope.md", "text": "随便一段"}]}',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_golden_set(bad, CORPUS)


# --------------------------------------------------------------------------- #
# 检索指标
# --------------------------------------------------------------------------- #
def _evidence(start: int, end: int):
    from rag.evaluation.dataset import EvidenceRef

    return EvidenceRef(doc_id="doc_1", filename="员工手册.md", char_start=start, char_end=end)


def test_overlap_and_perfect_hit():
    chunks = [make_chunk("c1", "x" * 100, start=0, end=100)]
    score = score_retrieval(chunks, [_evidence(10, 40)], k=5)

    assert score.recall == 1.0
    assert score.mrr == 1.0
    assert score.coverage == 1.0
    assert score.precision == pytest.approx(1 / 5)


def test_hit_at_second_rank_gives_half_mrr():
    chunks = [
        make_chunk("c0", "无关", start=0, end=50),
        make_chunk("c1", "相关", start=100, end=200),
    ]
    score = score_retrieval(chunks, [_evidence(110, 160)], k=5)

    assert score.mrr == pytest.approx(0.5)
    assert score.precision == pytest.approx(1 / 5)


def test_k_cutoff_excludes_late_hits():
    chunks = [make_chunk(f"c{i}", "无关", start=i * 100, end=i * 100 + 50) for i in range(3)]
    chunks.append(make_chunk("late", "相关", start=1000, end=1100))

    score = score_retrieval(chunks, [_evidence(1010, 1090)], k=3)

    assert score.hit_rate == 0.0
    assert score.mrr == 0.0


def test_partial_overlap_below_threshold_is_miss():
    chunks = [make_chunk("c1", "x", start=0, end=100)]
    # 只覆盖 10%，低于 50% 判据
    score = score_retrieval(chunks, [_evidence(0, 1000)], k=5)

    assert score.hit_rate == 0.0


def test_aggregate_average():
    scores = [score_retrieval([], [_evidence(0, 10)], k=5) for _ in range(2)]

    assert aggregate(scores)["recall"] == 0.0


# --------------------------------------------------------------------------- #
# 实验执行（假模型，验证编排而不是效果）
# --------------------------------------------------------------------------- #
def test_run_config_produces_row(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = load_config(
        environ={},
        overrides={"embedding": {"provider": "fake", "dim": 64}},
    )
    questions, _ = load_golden_set(GOLDEN, CORPUS)
    embedder = FakeEmbedder(dim=64)

    row = run_config(
        config,
        chunking=ChunkingConfig(strategy="recursive", size=256, overlap=50),
        mode="sparse",
        questions=questions,
        embedder=embedder,
        workdir=tmp_path,
        k=5,
    )

    assert row.mode == "sparse"
    assert row.chunk_count > 0
    assert 0.0 <= row.recall <= 1.0
    assert row.build_ms >= 0
    assert row.name.endswith("+sparse")


# --------------------------------------------------------------------------- #
# 生成指标（假 judge）
# --------------------------------------------------------------------------- #
def test_faithfulness_counts_supported_claims():
    def judge(prompt: str) -> dict:
        return {
            "claims": [
                {"claim": "a", "verdict": "supported"},
                {"claim": "b", "verdict": "supported"},
                {"claim": "c", "verdict": "not_mentioned"},
            ]
        }

    assert faithfulness("答案", ["资料"], judge) == pytest.approx(2 / 3, rel=1e-3)


def test_context_relevance_ratio():
    def judge(prompt: str) -> dict:
        return {"items": [{"index": 1, "relevant": True}, {"index": 2, "relevant": False}]}

    assert context_relevance("问题", ["甲", "乙"], judge) == pytest.approx(0.5)


def test_answer_relevance_normalized():
    assert answer_relevance("q", "a", lambda prompt: {"score": 4}) == pytest.approx(0.8)


def test_answer_relevance_handles_garbage():
    assert answer_relevance("q", "a", lambda prompt: {"score": "高"}) == 0.0


def test_build_judge_parses_json_inside_text():
    judge = build_judge(lambda prompt: '好的，结果如下：{"score": 3} 完毕')

    assert judge("x") == {"score": 3}


def test_build_judge_returns_empty_on_invalid_json():
    assert build_judge(lambda prompt: "不是 JSON")("x") == {}
