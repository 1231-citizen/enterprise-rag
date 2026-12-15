"""API 的依赖装配：启动时构建一次，挂在 ``app.state`` 上。

三条原则：

1. **启动必须快**：embedding 模型延迟加载（``load=False``），
   索引缺失也只记录错误、不阻塞进程——否则容器起不来时连 ``/health`` 都看不到。
2. **能力可降级**：没有 API Key 时，检索接口照常工作，``/chat`` 返回 503 并给出原因。
   这比"整个服务起不来"可诊断得多。
3. **状态只建一次**：模型与索引都是重对象，绝不能每个请求重建。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rag.config import AppConfig, load_config
from rag.conversation.chat import ChatService
from rag.conversation.rewrite import QueryRewriter
from rag.embeddings import create_embedder
from rag.embeddings.base import Embedder
from rag.exceptions import ConfigError, RagError
from rag.generation import create_llm
from rag.generation.answerer import Answerer, build_answerer
from rag.generation.llm import LLMClient
from rag.index import active_dir
from rag.logging import get_logger
from rag.retrieval.pipeline import build_retriever
from rag.storage.chunk_store import SqliteChunkStore
from rag.storage.session_store import SqliteSessionStore
from rag.storage.vector_store import FAISSVectorStore
from rag.storage.vector_store.base import IndexMeta, VectorStore

logger = get_logger(__name__)

DEFAULT_MODE = "hybrid"


@dataclass
class AppState:
    config: AppConfig
    chunks: SqliteChunkStore
    sessions: SqliteSessionStore
    embedder: Embedder
    store: VectorStore | None = None
    meta: IndexMeta | None = None
    retriever: object | None = None
    answerer: Answerer | None = None
    chat: ChatService | None = None
    index_error: str | None = None
    generation_error: str | None = None
    mode: str = DEFAULT_MODE
    #: 按模式缓存的检索器（不同模式的构建成本差很多，不能每请求重建）
    retrievers: dict[str, object] = field(default_factory=dict)
    _owned: bool = True

    def close(self) -> None:
        if not self._owned:
            return
        self.chunks.close()
        self.sessions.close()


def build_state(
    config: AppConfig | None = None,
    *,
    config_path: str | Path | None = None,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
    mode: str = DEFAULT_MODE,
    require_index: bool = False,
) -> AppState:
    """构建应用状态。

    :param config: 直接传入已加载的配置（测试/多实例场景）；
                   不传则按 ``config_path`` 或环境变量从磁盘加载。
    """
    app_config = config or load_config(config_path)
    app_config.paths.ensure_dirs()

    chunks = SqliteChunkStore(app_config.paths.db_file)
    sessions = SqliteSessionStore(app_config.paths.db_file)
    state = AppState(
        config=app_config,
        chunks=chunks,
        sessions=sessions,
        embedder=embedder
        or create_embedder(app_config.embedding, load=False, with_cache=True),
        mode=mode,
    )

    try:
        target = active_dir(app_config.paths.index_root)
        store, meta = FAISSVectorStore.load(target)
        # 用**实际将使用的 embedder** 身份校验，而不是配置里的名字：
        # 测试与离线场景下 provider 可能是 fake，配置里的 model 名对不上是正常的
        meta.ensure_compatible(
            model_id=state.embedder.model_id,
            dim=state.embedder.dim,
            normalize=state.embedder.normalize,
        )
        state.store = store
        state.meta = meta
    except RagError as exc:
        state.index_error = f"{exc.code}: {exc.message}"
        logger.warning("索引不可用，检索接口将返回 503：%s", state.index_error)
        if require_index:
            raise

    if state.store is not None:
        state.retriever = build_retriever(
            app_config,
            mode,
            embedder=state.embedder,
            store=state.store,
            chunk_store=chunks,
            version=state.meta.index_version,  # type: ignore[union-attr]
        )
        state.retrievers[mode] = state.retriever

    client = llm
    if client is None:
        try:
            client = create_llm(app_config.generation)
        except ConfigError as exc:
            state.generation_error = exc.message
            logger.warning("生成能力不可用（%s），/chat 将返回 503", exc.message)

    if client is not None:
        state.answerer = build_answerer(app_config.generation, client)
        rewriter = (
            QueryRewriter(client, max_chars=app_config.conversation.max_rewrite_chars)
            if app_config.conversation.rewrite_enabled
            else None
        )
        state.chat = ChatService(
            state.retriever,
            state.answerer,
            sessions,
            rewriter=rewriter,
            history_limit=app_config.generation.max_history_turns * 2,
        )
    return state
