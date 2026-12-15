"""API 端到端测试（FakeEmbedder + FakeLLM，不联网、不加载真模型）。"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.api.deps import build_state
from rag.config import load_config
from rag.embeddings import FakeEmbedder
from rag.generation import FakeLLM
from rag.index import IndexBuilder

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus"
DIM = 64


@pytest.fixture()
def config(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for source in CORPUS.iterdir():
        if source.is_file():
            shutil.copy(source, corpus / source.name)
    return load_config(
        environ={},
        overrides={
            "embedding": {"provider": "fake", "dim": DIM},
            "retrieval": {"rerank_provider": "fake"},
            "paths": {
                "corpus_dir": str(corpus),
                "index_dir": str(tmp_path / "index"),
                "db_path": str(tmp_path / "rag.db"),
            },
        },
    )


@pytest.fixture()
def state(config, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    embedder = FakeEmbedder(dim=DIM)
    IndexBuilder(config, embedder).build(config.paths.corpus_root)
    built = build_state(
        config=config,
        embedder=embedder,
        llm=FakeLLM(fixed_text="试用期最长不超过六个月。[1]"),
        mode="hybrid",
    )
    yield built
    built.close()


@pytest.fixture()
def client(state):
    with TestClient(create_app(state)) as test_client:
        yield test_client


# --------------------------------------------------------------------------- #
# 基础
# --------------------------------------------------------------------------- #
def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["vectors"] > 0
    assert payload["generation_enabled"] is True


def test_documents_listed(client):
    response = client.get("/documents")

    assert response.status_code == 200
    assert len(response.json()) == 2


# --------------------------------------------------------------------------- #
# 检索
# --------------------------------------------------------------------------- #
def test_retrieve_returns_hits(client):
    response = client.post("/retrieve", json={"query": "年假有几天", "mode": "hybrid"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["hits"], "示例语料应能召回"
    assert payload["mode"] == "hybrid"


def test_retrieve_rejects_unknown_mode(client):
    response = client.post("/retrieve", json={"query": "年假", "mode": "graph"})

    assert response.status_code == 400


def test_retrieve_validation_error(client):
    assert client.post("/retrieve", json={"query": ""}).status_code == 422


# --------------------------------------------------------------------------- #
# 会话 + 问答
# --------------------------------------------------------------------------- #
def test_chat_flow_persists_messages(client):
    session = client.post("/sessions", json={"title": "试用期"}).json()

    response = client.post(
        "/chat", json={"session_id": session["session_id"], "question": "试用期多久"}
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"]["refused"] is False
    assert payload["answer"]["citations"][0]["filename"] == "sample_handbook.md"

    messages = client.get(f"/sessions/{session['session_id']}/messages").json()
    assert [item["role"] for item in messages] == ["user", "assistant"]


def test_chat_unknown_session_returns_404(client):
    response = client.post("/chat", json={"session_id": "s_missing", "question": "你好"})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "session_not_found"


def test_chat_without_generation_returns_503(config, monkeypatch):
    """没有 API Key 时，检索可用但问答要明确报 503 而不是 500。"""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    embedder = FakeEmbedder(dim=DIM)
    IndexBuilder(config, embedder).build(config.paths.corpus_root)
    degraded = build_state(config=config, embedder=embedder, llm=None, mode="hybrid")
    try:
        with TestClient(create_app(degraded)) as degraded_client:
            health = degraded_client.get("/health").json()
            assert health["generation_enabled"] is False

            session = degraded_client.post("/sessions", json={}).json()
            response = degraded_client.post(
                "/chat", json={"session_id": session["session_id"], "question": "问题"}
            )
            assert response.status_code == 503
    finally:
        degraded.close()


# --------------------------------------------------------------------------- #
# 会话管理
# --------------------------------------------------------------------------- #
def test_session_crud(client):
    created = client.post("/sessions", json={"title": "a"}).json()
    session_id = created["session_id"]

    assert client.get("/sessions").json()
    assert client.get(f"/sessions/{session_id}").json()["title"] == "a"

    cleared = client.post(f"/sessions/{session_id}/clear").json()
    assert cleared["removed"] == 0

    assert client.delete(f"/sessions/{session_id}").json() == {"deleted": True}
    assert client.get(f"/sessions/{session_id}").status_code == 404


# --------------------------------------------------------------------------- #
# 上传 / 删除（会触发重建）
# --------------------------------------------------------------------------- #
def test_upload_and_delete_document(client, config):
    before = client.get("/documents").json()

    content = "新增制度：每月最后一个周五下午为技术分享时间。".encode()
    response = client.post(
        "/documents",
        files={"file": ("new_policy.txt", content, "text/plain")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["chunk_count"] >= 1
    after = client.get("/documents").json()
    assert len(after) == len(before) + 1

    deleted = client.delete(f"/documents/{after[0]['doc_id']}")
    assert deleted.status_code in {200, 409}
    if deleted.status_code == 200:
        assert len(client.get("/documents").json()) == len(before)


def test_upload_rejects_unsupported_type(client):
    response = client.post(
        "/documents", files={"file": ("x.docx", b"binary", "application/octet-stream")}
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_file_type"
