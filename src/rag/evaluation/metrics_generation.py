"""生成质量指标：Faithfulness / Answer Relevance / Context Relevance。

三个指标都依赖 **LLM-as-judge**，所以这里只定义"怎么问、怎么算"，
不绑定具体模型——judge 是一个 ``(prompt) -> dict`` 的可调用对象。

必须强调的两点（写进 README，也写进面试回答）：

1. **judge 的绝对值不可跨项目比较**，只有同一 judge、同一 prompt 下的相对排序可信；
2. **必须做校准**：人工标 30 条，算与 judge 的一致率，低于 0.7 就改 prompt 或换模型。
   本项目之所以没有把生成指标写进结果表，就是因为当前环境没有可用的 judge 模型，
   **不能拿假数据填表**。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

#: judge 接口：输入 prompt，返回解析后的 JSON dict
Judge = Callable[[str], dict]


@runtime_checkable
class SupportsJudge(Protocol):
    def __call__(self, prompt: str) -> dict: ...


FAITHFULNESS_PROMPT = """逐条判断【答案】中的事实陈述能否被【资料】支持。
输出 JSON：{{"claims": [{{"claim": "...", "verdict": "supported|contradicted|not_mentioned"}}]}}
只输出 JSON，不要解释。

【资料】
{context}

【答案】
{answer}"""

CONTEXT_RELEVANCE_PROMPT = """判断每条【资料】是否有助于回答【问题】。
输出 JSON：{{"items": [{{"index": 1, "relevant": true}}, ...]}}
只输出 JSON，不要解释。

【问题】
{question}

【资料】
{context}"""

ANSWER_RELEVANCE_PROMPT = """给【答案】与【问题】的相关性打 1-5 分（5 最好）。
只输出 JSON：{{"score": 1-5, "reason": "..."}}

【问题】
{question}

【答案】
{answer}"""


def _format_contexts(contexts: Sequence[str]) -> str:
    return "\n\n".join(
        f"[{index}] {text}" for index, text in enumerate(contexts, start=1)
    )


def faithfulness(answer: str, contexts: Sequence[str], judge: Judge) -> float:
    """被资料支持的事实陈述占比。"""
    if not answer.strip() or not contexts:
        return 0.0
    payload = judge(
        FAITHFULNESS_PROMPT.format(context=_format_contexts(contexts), answer=answer)
    )
    claims = payload.get("claims") or []
    if not claims:
        return 0.0
    supported = sum(1 for item in claims if item.get("verdict") == "supported")
    return round(supported / len(claims), 4)


def context_relevance(question: str, contexts: Sequence[str], judge: Judge) -> float:
    """相关资料数占比（按条数，不按 token；后者可在调用方加权）。"""
    if not contexts:
        return 0.0
    payload = judge(
        CONTEXT_RELEVANCE_PROMPT.format(
            question=question, context=_format_contexts(contexts)
        )
    )
    items = payload.get("items") or []
    if not items:
        return 0.0
    relevant = sum(1 for item in items if item.get("relevant"))
    return round(relevant / len(contexts), 4)


def answer_relevance(question: str, answer: str, judge: Judge) -> float:
    """1-5 分归一化到 0-1，便于和另外两个指标放在一张表里。"""
    if not answer.strip():
        return 0.0
    payload = judge(
        ANSWER_RELEVANCE_PROMPT.format(question=question, answer=answer)
    )
    try:
        score = float(payload.get("score", 0))
    except (TypeError, ValueError):
        return 0.0
    return round(min(max(score, 0.0), 5.0) / 5.0, 4)


def build_judge(complete: Callable[[str], str]) -> Judge:
    """把任意 ``prompt -> text`` 的调用包装成 judge（解析 JSON，失败返回空 dict）。"""

    def _judge(prompt: str) -> dict:
        raw = complete(prompt)
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            return json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return {}

    return _judge
