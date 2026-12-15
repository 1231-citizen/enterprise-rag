"""管道测试：真实语料端到端跑一遍，并验证"单个坏文件不拖垮整批"。"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import load_config
from rag.ingestion import ingest_directory, prepare_document, summarize
from rag.schemas import DocType

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"


@pytest.fixture()
def chunking_config():
    return load_config(environ={}).chunking


def test_prepare_sample_handbook(chunking_config):
    prepared = prepare_document(CORPUS_DIR / "sample_handbook.md", chunking_config)

    result = prepared.result
    assert result.ok
    assert result.doc_type is DocType.MARKDOWN
    assert result.n_chars > 500
    assert result.n_chunks >= 3
    assert result.n_pages == 1

    # 每个 chunk 都能追溯到文档，且带上章节标签（Markdown 的结构化收益）
    for chunk in prepared.chunks:
        assert chunk.doc_id == prepared.document.doc_id
        assert chunk.section, "Markdown 文档的 chunk 应带上所属章节"
        assert chunk.text in prepared.document.text


def test_prepare_sample_txt(chunking_config):
    prepared = prepare_document(CORPUS_DIR / "sample_travel_policy.txt", chunking_config)

    assert prepared.result.doc_type is DocType.TXT
    assert prepared.result.n_chunks >= 1
    assert all(chunk.page_no == 1 for chunk in prepared.chunks)


def test_ingest_directory_isolates_broken_file(chunking_config, tmp_path):
    (tmp_path / "good.txt").write_text("有效内容。" * 60, encoding="utf-8")
    (tmp_path / "bad.txt").write_text("   \n\n  ", encoding="utf-8")
    (tmp_path / "ignored.docx").write_bytes(b"not supported")

    results = ingest_directory(tmp_path, chunking_config)

    assert len(results) == 2, "不支持的扩展名应被跳过而不是报错"
    ok = [item for item in results if item.ok]
    failed = [item for item in results if not item.ok]
    assert len(ok) == 1
    assert len(failed) == 1
    assert failed[0].filename == "bad.txt"
    assert failed[0].error and "empty_document" in failed[0].error


def test_summarize_counts(chunking_config, tmp_path):
    (tmp_path / "a.txt").write_text("内容甲。" * 40, encoding="utf-8")
    (tmp_path / "b.md").write_text("# 标题\n\n内容乙。" * 40, encoding="utf-8")

    results = ingest_directory(tmp_path, chunking_config)
    stats = summarize(results)

    assert stats["files"] == 2
    assert stats["ok"] == 2
    assert stats["failed"] == 0
    assert stats["chunks"] > 0
