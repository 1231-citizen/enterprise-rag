"""多轮问题改写：把"那它的例外呢"变成可独立检索的问句。

为什么必须改写：检索是**无状态**的，而对话是有状态的。
直接拿"那它呢"去检索，召回的是无关内容；而如果把整段历史拼进 query，
又会被上一轮的实体带偏（历史污染）。

所以做法是：让 LLM 把追问改写成**独立问题**，只用它去检索；
生成阶段仍然使用原始问题 + 历史——两件事分开。

失败策略：改写不出结果（空、太长、模型胡言）就**回退到原问题**。
改写是优化，不是依赖，绝不能因为它失败就让整个问答不可用。
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.generation.llm import LLMClient
from rag.logging import get_logger

logger = get_logger(__name__)

REWRITE_SYSTEM = """你是一个检索查询改写器。把用户的追问改写成不依赖对话历史的独立问题。
要求：
1. 补全代词和省略的主语/宾语；
2. 保留原问题的意图和关键词；
3. 只输出改写后的问句，不要解释、不要加引号。"""


class QueryRewriter:
    def __init__(self, llm: LLMClient, *, max_chars: int = 200) -> None:
        self._llm = llm
        self.max_chars = max_chars
        self.last_rewritten: bool = False

    def rewrite(self, question: str, history: Sequence[tuple[str, str]] | None) -> str:
        """返回用于检索的独立问题。无历史时不调用 LLM。"""
        cleaned = (question or "").strip()
        self.last_rewritten = False
        if not cleaned or not history:
            return cleaned

        transcript = "\n".join(
            f"{'用户' if role == 'user' else '助手'}：{content}"
            for role, content in list(history)[-6:]
        )
        messages = [
            {"role": "system", "content": REWRITE_SYSTEM},
            {
                "role": "user",
                "content": f"对话历史：\n{transcript}\n\n追问：{cleaned}\n\n改写为：",
            },
        ]
        try:
            response = self._llm.complete(messages, temperature=0.0, max_tokens=64)
        except Exception as exc:  # 改写失败不影响主流程
            logger.warning("查询改写失败，回退到原问题：%s", exc)
            return cleaned

        raw = response.text.strip()
        if not raw:
            logger.warning("改写结果为空，回退到原问题")
            return cleaned

        candidate = raw.splitlines()[0].strip("\"'“”")
        if not candidate or len(candidate) > self.max_chars:
            logger.warning("改写结果不可用（长度 %s），回退到原问题", len(candidate))
            return cleaned

        self.last_rewritten = candidate != cleaned
        return candidate
