"""真实 BGE 模型的集成测试（默认跳过）。

启用方式::

    RAG_RUN_SLOW=1 python -m pytest tests/integration/test_real_bge.py -q

为什么默认跳过：
1. 首次运行要下载约 95MB 权重，CI 和单元测试不该依赖网络；
2. 加载模型约 18 秒，会把默认测试从 1 秒拖到 20 秒，破坏"改一行就跑一次"的节奏。

这个测试的价值不在覆盖率，而在**证明抽象没有骗人**：
真实模型的输出维度、归一化、语义排序，都必须符合 `Embedder` 契约里写的东西。
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from rag.config import load_config
from rag.embeddings import create_embedder

pytestmark = [
    pytest.mark.slow,
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RAG_RUN_SLOW") != "1",
        reason="真实模型测试默认跳过；设置 RAG_RUN_SLOW=1 启用",
    ),
]


def test_real_bge_encodes_and_ranks_semantically() -> None:
    # 显式传空 environ：不受 shell 里的 RAG_* 变量影响，保证可复现
    config = load_config(environ={})
    embedder = create_embedder(config.embedding)

    documents = [
        "试用期最长不得超过六个月。同一用人单位与同一劳动者只能约定一次试用期。",
        "年假天数按累计工作年限计算，满一年不满十年为五天。",
        "报销应在出差结束后十个工作日内提交。",
    ]

    vectors = embedder.encode_documents(documents)

    assert vectors.shape == (3, embedder.dim)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)

    query = embedder.encode_query("试用期最长多久")
    assert query.shape == (embedder.dim,)
    assert float(np.linalg.norm(query)) == pytest.approx(1.0, abs=1e-4)

    scores = vectors @ query
    # 语义排序必须成立：讲试用期的那条排第一，且明显高于无关条目
    assert int(np.argmax(scores)) == 0
    assert scores[0] > scores[1] > 0
    assert scores[0] - scores[-1] > 0.15
