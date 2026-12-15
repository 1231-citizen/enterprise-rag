"""多轮问答编排：会话 → 改写 → 检索 → 生成 → 落库。

一句话概括职责：**把"无状态的检索器 + 有状态的对话"接起来**。

三个刻意的设计：

1. 改写后的独立问题**只用于检索**；生成时仍传原始问题 + 历史，
   这样模型知道用户在追问什么，但检索不会被上一轮的实体带偏。
2. 每轮结束都落库（用户问 + 助手答 + 引用），进程重启后历史还在。
3. 检索为空也照常落库——"拒答"同样是一次对话，审计时需要看到。
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.conversation.rewrite import QueryRewriter
from rag.exceptions import GenerationError
from rag.generation.answerer import Answerer
from rag.logging import get_logger
from rag.schemas import Answer
from rag.storage.session_store import SessionStore

logger = get_logger(__name__)


@dataclass
class ChatOutcome:
    """一次问答的完整结果（含检索用的独立问题，便于排查）。"""

    answer: Answer
    standalone_query: str
    rewritten: bool
    session_id: str


class ChatService:
    def __init__(
        self,
        retriever,
        answerer: Answerer,
        sessions: SessionStore,
        *,
        rewriter: QueryRewriter | None = None,
        history_limit: int = 8,
    ) -> None:
        self._retriever = retriever
        self._answerer = answerer
        self._sessions = sessions
        self._rewriter = rewriter
        self.history_limit = int(history_limit)

    def ask(self, session_id: str, question: str) -> ChatOutcome:
        cleaned = (question or "").strip()
        if not cleaned:
            raise GenerationError("问题不能为空")

        # 会话不存在会在这一步抛 SessionNotFoundError
        self._sessions.get_session(session_id)
        history = self._sessions.history(session_id, limit=self.history_limit)

        standalone = cleaned
        rewritten = False
        if self._rewriter is not None:
            standalone = self._rewriter.rewrite(cleaned, history)
            rewritten = self._rewriter.last_rewritten

        result = self._retriever.retrieve(standalone)
        answer = self._answerer.answer(cleaned, result.hits, history=history)

        self._sessions.append_message(session_id, "user", cleaned)
        self._sessions.append_message(
            session_id, "assistant", answer.text, citations=answer.citations
        )

        logger.info(
            "会话 %s | 改写=%s | 召回 %s | 拒答=%s | %sms",
            session_id,
            rewritten,
            len(result.hits),
            answer.refused,
            answer.timings.get("total_ms", 0),
        )
        return ChatOutcome(
            answer=answer,
            standalone_query=standalone,
            rewritten=rewritten,
            session_id=session_id,
        )

    def clear(self, session_id: str) -> int:
        return self._sessions.clear_messages(session_id)

    def history(self, session_id: str, limit: int = 20) -> list[tuple[str, str]]:
        return self._sessions.history(session_id, limit=limit)
