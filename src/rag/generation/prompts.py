"""Prompt 模板：集中管理，避免散落在业务代码里。

三条硬约束写进 system prompt，并在测试里各有一条对应用例：

1. **只依据参考资料**——没有依据就说没有；
2. **每个事实后标编号**——引用必须可追溯；
3. **资料不足时输出固定标记**——让"拒答"变成可程序判定的字符串，
   而不是靠语义猜测模型是不是在敷衍。
"""

from __future__ import annotations

from collections.abc import Sequence

#: 拒答标记：模型只输出这一行，程序据此判定 refused
REFUSAL_MARKER = "未找到依据"

SYSTEM_PROMPT = f"""你是一个企业知识库问答助手。请严格遵守以下规则：

1. 只依据【参考资料】中的内容回答，不得使用参考资料之外的知识。
2. 每条事实性结论后面必须标注来源编号，格式如 [1]；可以引用多条，如 [1][3]。
3. 如果参考资料不足以回答问题，只输出：{REFUSAL_MARKER}
4. 不要编造参考资料中不存在的数字、日期、条款。
5. 用简洁的中文回答；先给结论，再给必要的说明。"""


def format_references(blocks: Sequence[object]) -> str:
    """把上下文块拼成带编号的参考资料区。块对象需有 marker/hit。"""
    parts: list[str] = []
    for block in blocks:
        hit = block.hit  # type: ignore[attr-defined]
        marker = block.marker  # type: ignore[attr-defined]
        parts.append(
            f"[{marker}] 来源：{hit.filename} 第 {hit.page_no} 页\n{block.text}"  # type: ignore[attr-defined]
        )
    return "\n\n".join(parts)


def build_messages(
    question: str,
    references: str,
    *,
    history: Sequence[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """拼装对话消息。

    历史放在**参考资料之前**，并且只在生成阶段使用——
    检索用的 query 由 conversation 层改写成独立问题，不直接拼历史。
    这样历史里的实体不会污染召回，但生成时又能理解"它/这个"指代什么。
    """
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for role, content in history or ():
        if role not in {"user", "assistant"} or not content:
            continue
        messages.append({"role": role, "content": content})

    messages.append(
        {
            "role": "user",
            "content": f"【参考资料】\n{references}\n\n【问题】\n{question}",
        }
    )
    return messages
