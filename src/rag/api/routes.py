"""HTTP 路由。

设计约定：

- 每个端点只做"校验 → 调 service → 序列化"，业务逻辑留在 retrieval / generation / index 里；
- 能力缺失返回 **503 + 具体原因**，而不是 500；
- 上传/删除文档会触发重建索引（同步），本项目语料规模下是可接受的取舍，
  生产中应换成后台任务队列。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from rag.api.deps import AppState
from rag.exceptions import DocumentNotFoundError, UnsupportedFileTypeError
from rag.index import IndexBuilder, active_dir
from rag.ingestion.loaders.base import SUPPORTED_SUFFIXES
from rag.logging import get_logger
from rag.retrieval.pipeline import MODES, build_retriever
from rag.schemas import Answer, Hit, RetrievalTimings
from rag.storage.vector_store import FAISSVectorStore

logger = get_logger(__name__)
router = APIRouter()


def get_state(request: Request) -> AppState:
    state = getattr(request.app.state, "rag", None)
    if state is None:  # pragma: no cover - 只在装配错误时发生
        raise HTTPException(status_code=503, detail="服务未初始化")
    return state


# --------------------------------------------------------------------------- #
# 请求 / 响应模型
# --------------------------------------------------------------------------- #
class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)
    threshold: float | None = None
    mode: str | None = None


class RetrieveResponse(BaseModel):
    query: str
    mode: str
    hits: list[Hit]
    timings: RetrievalTimings
    total_scanned: int


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    question: str = Field(min_length=1)


class ChatResponse(BaseModel):
    session_id: str
    answer: Answer
    standalone_query: str
    rewritten: bool


class SessionCreateRequest(BaseModel):
    title: str = ""


class SessionResponse(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


# --------------------------------------------------------------------------- #
# 健康检查
# --------------------------------------------------------------------------- #
@router.get("/health")
def health(request: Request) -> dict[str, object]:
    state = get_state(request)
    return {
        "status": "ok" if state.store is not None else "degraded",
        "index_version": state.meta.index_version if state.meta else None,
        "vectors": state.store.n_vectors if state.store else 0,
        "mode": state.mode,
        "embedding_model": state.embedder.model_id,
        "generation_enabled": state.chat is not None,
        "index_error": state.index_error,
        "generation_error": state.generation_error,
    }


# --------------------------------------------------------------------------- #
# 检索
# --------------------------------------------------------------------------- #
def _retriever_for(state: AppState, mode: str | None):
    key = (mode or state.mode).strip().lower()
    if key not in MODES:
        raise HTTPException(status_code=400, detail=f"未知模式 {key}，可选：{', '.join(MODES)}")
    if state.store is None or state.meta is None:
        raise HTTPException(status_code=503, detail=state.index_error or "索引不可用")
    cached = state.retrievers.get(key)
    if cached is not None:
        return cached
    retriever = build_retriever(
        state.config,
        key,
        embedder=state.embedder,
        store=state.store,
        chunk_store=state.chunks,
        version=state.meta.index_version,
    )
    state.retrievers[key] = retriever
    return retriever


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(payload: RetrieveRequest, request: Request) -> RetrieveResponse:
    state = get_state(request)
    retriever = _retriever_for(state, payload.mode)
    result = retriever.retrieve(
        payload.query, top_k=payload.top_k, threshold=payload.threshold
    )
    return RetrieveResponse(
        query=payload.query,
        mode=(payload.mode or state.mode).lower(),
        hits=result.hits,
        timings=result.timings,
        total_scanned=result.total_scanned,
    )


# --------------------------------------------------------------------------- #
# 问答
# --------------------------------------------------------------------------- #
@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    state = get_state(request)
    if state.chat is None:
        raise HTTPException(
            status_code=503,
            detail=f"生成能力不可用：{state.generation_error or '未配置 LLM'}",
        )
    outcome = state.chat.ask(payload.session_id, payload.question)
    return ChatResponse(
        session_id=outcome.session_id,
        answer=outcome.answer,
        standalone_query=outcome.standalone_query,
        rewritten=outcome.rewritten,
    )


# --------------------------------------------------------------------------- #
# 会话
# --------------------------------------------------------------------------- #
@router.post("/sessions", response_model=SessionResponse)
def create_session(payload: SessionCreateRequest, request: Request) -> SessionResponse:
    session = get_state(request).sessions.create_session(payload.title)
    return SessionResponse(**session.model_dump())


@router.get("/sessions", response_model=list[SessionResponse])
def list_sessions(request: Request, limit: int = 50) -> list[SessionResponse]:
    sessions = get_state(request).sessions.list_sessions(limit=limit)
    return [SessionResponse(**item.model_dump()) for item in sessions]


@router.get("/sessions/{session_id}", response_model=SessionResponse)
def get_session(session_id: str, request: Request) -> SessionResponse:
    session = get_state(request).sessions.get_session(session_id)
    return SessionResponse(**session.model_dump())


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str, request: Request) -> dict[str, bool]:
    get_state(request).sessions.delete_session(session_id)
    return {"deleted": True}


@router.post("/sessions/{session_id}/clear")
def clear_session(session_id: str, request: Request) -> dict[str, int]:
    removed = get_state(request).sessions.clear_messages(session_id)
    return {"removed": removed}


@router.get("/sessions/{session_id}/messages")
def session_messages(session_id: str, request: Request, limit: int = 100) -> list[dict]:
    messages = get_state(request).sessions.messages(session_id, limit=limit)
    return [message.model_dump() for message in messages]


# --------------------------------------------------------------------------- #
# 文档
# --------------------------------------------------------------------------- #
@router.get("/documents")
def list_documents(request: Request) -> list[dict]:
    documents = get_state(request).chunks.list_documents()
    return [document.model_dump() for document in documents]


@router.post("/documents")
def upload_document(request: Request, file: UploadFile = File(...)) -> dict[str, object]:
    state = get_state(request)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UnsupportedFileTypeError(f"不支持的文件类型：{suffix}")

    uploads = state.config.paths.corpus_root / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    payload = file.file.read()
    digest = hashlib.sha256(payload).hexdigest()
    target = uploads / f"{digest[:8]}_{Path(file.filename or 'upload').name}"
    target.write_bytes(payload)

    report = _rebuild(state)
    return {
        "saved": str(target),
        "sha256": digest,
        "index_version": report["version"],
        "chunk_count": report["chunk_count"],
    }


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, request: Request) -> dict[str, object]:
    state = get_state(request)
    documents = {item.doc_id: item for item in state.chunks.list_documents()}
    document = documents.get(doc_id)
    if document is None:
        raise DocumentNotFoundError(f"文档不存在：{doc_id}")

    uploads = state.config.paths.corpus_root / "uploads"
    removed: list[str] = []
    if uploads.is_dir():
        # 上传时文件名前 8 位是内容哈希，据此定位源文件
        for path in uploads.glob(f"{document.sha256[:8]}_*"):
            path.unlink()
            removed.append(path.name)
    if not removed:
        raise HTTPException(
            status_code=409,
            detail="该文档不在 uploads 目录（可能是手工放入语料的），请删除源文件后重建索引",
        )

    report = _rebuild(state)
    return {"deleted": doc_id, "files": removed, "index_version": report["version"]}


def _rebuild(state: AppState) -> dict[str, object]:
    """重建索引并刷新内存中的检索器。"""
    builder = IndexBuilder(state.config, state.embedder)
    report = builder.build(state.config.paths.corpus_root, force=True, keep_last=2)
    store, meta = FAISSVectorStore.load(active_dir(state.config.paths.index_root))
    state.store = store
    state.meta = meta
    state.index_error = None
    state.retrievers.clear()
    state.retriever = _retriever_for(state, state.mode)
    logger.info("重建完成：版本 %s，%s 个 chunk", report.version, report.chunk_count)
    return {"version": report.version, "chunk_count": report.chunk_count}
