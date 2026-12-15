"""RAG 生成：上下文 → Prompt → LLM → 引用解析 → 拒答判定。

**拒答有两道闸门**，缺一不可：

1. **检索为空**（或证据门控没过）→ 根本不调 LLM，直接拒答。
   这一步省钱、省时，也避免了"给模型一堆无关资料让它硬答"。
2. **模型自己输出拒答标记** → 判定 ``refused=True``，清空引用。

引用解析是纯代码：只接受 1..N 范围内的编号，越界编号会被记进
``invalid_markers`` 而不是静默丢弃——生成违规必须可观测。
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from rag.config import GenerationConfig
from rag.exceptions import GenerationError
from rag.generation.context import build_context
from rag.generation.llm import LLMClient
from rag.generation.prompts import (
    REFUSAL_MARKER,
    build_messages,
    format_references,
)
from rag.logging import get_logger
from rag.schemas import Answer, Citation, Hit, Usage

logger = get_logger(__name__)

#: 引用标记，支持 [1]、[1][3]、[1,3] 三种常见写法
_MARKER_RE = re.compile(r"\[(\d+(?:\s*[,，]\s*\d+)*)\]")

SNIPPET_CHARS = 60


def extract_markers(text: str) -> list[int]:
    """按出现顺序提取引用编号，去重。"""
    markers: list[int] = []
    for match in _MARKER_RE.finditer(text):
        for piece in re.split(r"[,，]", match.group(1)):
            piece = piece.strip()
            if not piece.isdigit():
                continue
            value = int(piece)
            if value not in markers:
                markers.append(value)
    return markers


class Answerer:
    """把检索结果变成带引用的答案。"""

    def __init__(
        self,
        llm: LLMClient,
        *,
        max_context_tokens: int = 3000,
        refusal_marker: str = REFUSAL_MARKER,
        max_history_turns: int = 4,
    ) -> None:
        self._llm = llm
        self.max_context_tokens = max_context_tokens
        self.refusal_marker = refusal_marker
        self.max_history_turns = max_history_turns

    # ------------------------------------------------------------------ #
    # 主流程
    # ------------------------------------------------------------------ #
    def answer(
        self,
        question: str,
        hits: Sequence[Hit],
        *,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Answer:
        cleaned = (question or "").strip()
        if not cleaned:
            raise GenerationError("问题不能为空")

        started = time.perf_counter()
        if not hits:
            return self._refuse(cleaned, reason="no_evidence", started=started)

        context = build_context(hits, max_tokens=self.max_context_tokens)
        if context.is_empty:
            return self._refuse(cleaned, reason="empty_context", started=started)

        messages = build_messages(
            cleaned,
            format_references(context.blocks),
            history=self._trim_history(history),
        )
        response = self._llm.complete(messages)
        generated_at = time.perf_counter()

        text = (response.text or "").strip()
        refused = text.startswith(self.refusal_marker)

        markers = extract_markers(text)
        valid = [marker for marker in markers if 1 <= marker <= len(context.blocks)]
        invalid = [marker for marker in markers if marker not in valid]

        if invalid:
            logger.warning(
                "答案引用了不存在的编号 %s（共 %s 条资料）",
                invalid,
                len(context.blocks),
            )

        citations: list[Citation] = []
        used: list[str] = []
        if not refused:
            for marker in valid:
                block = context.blocks[marker - 1]
                citations.append(
                    Citation(
                        marker=marker,
                        chunk_id=block.hit.chunk_id,
                        filename=block.hit.filename,
                        page_no=block.hit.page_no,
                        page_end=block.hit.page_end,
                        snippet=block.text[:SNIPPET_CHARS],
                    )
                )
                used.append(block.hit.chunk_id)
            if not citations:
                logger.warning("答案没有引用任何资料，可能缺乏依据：%s", text[:80])

        return Answer(
            question=cleaned,
            text=text,
            citations=citations,
            used_chunk_ids=used,
            refused=refused,
            invalid_markers=invalid,
            usage=Usage(
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
            ),
            model=response.model or getattr(self._llm, "model", ""),
            context_tokens=context.total_tokens,
            timings={
                "context_ms": context.build_ms,
                "llm_ms": int((generated_at - started) * 1000) - context.build_ms,
                "total_ms": int((time.perf_counter() - started) * 1000),
            },
        )

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _trim_history(
        self, history: Sequence[tuple[str, str]] | None
    ) -> list[tuple[str, str]]:
        if not history:
            return []
        limit = max(0, self.max_history_turns) * 2
        return list(history)[-limit:] if limit else []

    def _refuse(self, question: str, *, reason: str, started: float) -> Answer:
        logger.info("拒答（%s）：%s", reason, question[:60])
        return Answer(
            question=question,
            text=self.refusal_marker,
            refused=True,
            timings={"total_ms": int((time.perf_counter() - started) * 1000)},
        )

    # ------------------------------------------------------------------ #
    def describe(self) -> dict[str, object]:
        return {
            "model": getattr(self._llm, "model", "unknown"),
            "max_context_tokens": self.max_context_tokens,
            "refusal_marker": self.refusal_marker,
            "max_history_turns": self.max_history_turns,
        }


def build_answerer(config: GenerationConfig, llm: LLMClient) -> Answerer:
    return Answerer(
        llm,
        max_context_tokens=config.max_context_tokens,
        max_history_turns=config.max_history_turns,
    )
