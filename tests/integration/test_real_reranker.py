"""真实 BGE 重排模型的集成测试（默认跳过）。

启用::

    RAG_RUN_SLOW=1 python -m pytest tests/integration/test_real_reranker.py -q

首次运行要下载约 1.1GB 权重。它的价值是证明：
``BgeReranker`` 的分数映射与排序语义，对**真实 cross-encoder** 也成立。
"""

from __future__ import annotations

import os

import pytest

from rag.config import load_config
from rag.rerank import create_reranker
from rag.schemas import Chunk, DocType, Hit

pytestmark = [
    pytest.mark.slow,
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RAG_RUN_SLOW") != "1",
        reason="真实模型测试默认跳过；设置 RAG_RUN_SLOW=1 启用",
    ),
]


def make_hit(chunk_id: str, text: str, rank: int) -> Hit:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id="doc_1",
        filename="员工手册.md",
        doc_type=DocType.MARKDOWN,
        chunk_index=rank,
        text=text,
        char_start=0,
        char_end=len(text),
        page_no=1,
        page_end=1,
        token_count=10,
        strategy="recursive",
        size=512,
        overlap=64,
    )
    return Hit.from_chunk(chunk, score=1.0 / rank, rank=rank, source="stub")


def test_real_reranker_puts_relevant_passage_first() -> None:
    config = load_config(environ={})
    reranker = create_reranker(config)

    # 故意把无关段落放在 rank 1，看重排能否纠正
    hits = [
        make_hit("c1", "出差住宿标准为每晚六百元，二线城市为每晚四百元。", 1),
        make_hit("c2", "年假天数按累计工作年限计算，满一年不满十年为五天。", 2),
        make_hit("c3", "试用期最长不得超过六个月，且同一单位只能约定一次。", 3),
    ]

    reranked = reranker.rerank("试用期最长多久", hits)

    assert reranked[0].chunk_id == "c3", "重排必须把真正相关的段落提到第一"
    assert all(hit.source == "rerank" for hit in reranked)
    assert [hit.rank for hit in reranked] == [1, 2, 3]
    assert all(0.0 <= hit.score <= 1.0 for hit in reranked), "sigmoid 后应落在 0–1"
    assert reranked[0].score > reranked[-1].score
