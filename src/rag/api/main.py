"""FastAPI 应用装配。

``create_app(state)`` 允许注入状态，测试因此不需要真的加载 BGE 模型；
生产路径由 ``create_app()`` 在 lifespan 里构建。
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from rag.api.deps import AppState, build_state
from rag.api.routes import router
from rag.exceptions import RagError
from rag.logging import get_logger, setup_logging

logger = get_logger(__name__)

API_VERSION = "0.1.0"


def create_app(state: AppState | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        app.state.rag = state if state is not None else build_state(require_index=False)
        try:
            yield
        finally:
            # 外部注入的状态由调用方负责关闭（测试里会复用同一个 store）
            if state is None:
                app.state.rag.close()

    app = FastAPI(
        title="Enterprise Knowledge Base RAG",
        version=API_VERSION,
        description="上传文档、检索、带引用的问答",
        lifespan=lifespan,
    )

    @app.exception_handler(RagError)
    async def _handle_rag_error(request: Request, exc: RagError) -> JSONResponse:
        # 领域异常自带 http_status 与稳定 code，这里只做一次映射
        logger.warning("API 错误 %s：%s", exc.code, exc.message)
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    app.include_router(router)
    return app


app = create_app()
