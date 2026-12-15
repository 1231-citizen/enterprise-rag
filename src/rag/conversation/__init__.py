"""对话子包：问题改写、多轮编排。"""

from __future__ import annotations

from rag.conversation.chat import ChatOutcome, ChatService
from rag.conversation.rewrite import REWRITE_SYSTEM, QueryRewriter

__all__ = ["REWRITE_SYSTEM", "ChatOutcome", "ChatService", "QueryRewriter"]
