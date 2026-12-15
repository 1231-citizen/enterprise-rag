"""生成子包：LLM 客户端、Prompt、上下文组装、答案编排。"""

from __future__ import annotations

from rag.config import GenerationConfig
from rag.generation.answerer import Answerer, build_answerer, extract_markers
from rag.generation.context import BuiltContext, ContextBlock, build_context
from rag.generation.llm import FakeLLM, LLMClient, LLMResponse, OpenAICompatibleLLM
from rag.generation.prompts import REFUSAL_MARKER, SYSTEM_PROMPT, build_messages


def create_llm(config: GenerationConfig) -> LLMClient:
    """按配置构造 LLM 客户端。

    Key 缺失时 ``config.api_key`` 会抛 ``ConfigError``——只在真的要调用时才检查，
    所以解析、切分、检索这些不需要 Key 的路径不会被它拖住。
    """
    return OpenAICompatibleLLM(
        model=config.resolved_model,
        api_key=config.api_key,
        base_url=config.resolved_base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout_s=config.timeout_s,
        max_retries=config.max_retries,
    )


__all__ = [
    "REFUSAL_MARKER",
    "SYSTEM_PROMPT",
    "Answerer",
    "BuiltContext",
    "ContextBlock",
    "FakeLLM",
    "LLMClient",
    "LLMResponse",
    "OpenAICompatibleLLM",
    "build_answerer",
    "build_context",
    "build_messages",
    "create_llm",
    "extract_markers",
]
