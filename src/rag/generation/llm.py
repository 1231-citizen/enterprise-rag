"""LLM 客户端：OpenAI 兼容接口 + 可替换的 Fake 实现。

为什么自己做协议而不是直接用 LangChain 的 ChatModel：
1. 本项目只需要一个能力——``messages -> text``，多一层抽象只会多一层要理解的代码；
2. 测试要能完全离线，``LLMClient`` 协议让 ``FakeLLM`` 直接顶替；
3. 重试/超时/用量统计这些"工程细节"必须在自己的控制下，
   不能被框架的版本升级悄悄改掉。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from rag.exceptions import LLMError, LLMRateLimitError, LLMTimeoutError
from rag.logging import get_logger

logger = get_logger(__name__)


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


class OpenAICompatibleLLM:
    """任何提供 ``/chat/completions`` 的服务都能用（DeepSeek / 通义 / vLLM / Ollama）。"""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "",
        temperature: float = 0.2,
        max_tokens: int = 800,
        timeout_s: int = 60,
        max_retries: int = 2,
    ) -> None:
        if not model:
            raise LLMError("未配置 LLM 模型名（generation.model 或 OPENAI_MODEL）")
        if not api_key:
            raise LLMError("缺少 API Key（generation.api_key_env）")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.base_url = base_url

        from openai import OpenAI

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url or None,
            timeout=timeout_s,
            max_retries=0,  # 重试由我们自己控制，便于记录每次尝试
        )

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

        started = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=list(messages),
                    temperature=self.temperature if temperature is None else temperature,
                    max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                )
                usage = response.usage
                return LLMResponse(
                    text=response.choices[0].message.content or "",
                    model=response.model or self.model,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )
            except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError) as exc:
                last_error = exc
                # 只有"可重试"的错误才退避；4xx 参数错误重试也没用
                retryable = isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError))
                if not retryable and getattr(exc, "status_code", 500) < 500:
                    raise LLMError(f"LLM 请求失败：{exc}") from exc
                if attempt >= self.max_retries:
                    break
                delay = 2**attempt
                logger.warning("LLM 第 %s 次调用失败（%s），%ss 后重试", attempt + 1, exc, delay)
                time.sleep(delay)

        if isinstance(last_error, (RateLimitError,)):
            raise LLMRateLimitError(f"LLM 限流：{last_error}") from last_error
        if isinstance(last_error, APITimeoutError):
            raise LLMTimeoutError(f"LLM 超时：{last_error}") from last_error
        raise LLMError(f"LLM 调用失败：{last_error}") from last_error


class FakeLLM:
    """离线替身：按规则返回给定答案，用来测编排而不是测模型。

    规则（都可由测试构造触发）：
    - 若 ``fixed_text`` 给定，直接返回它；
    - 否则若 messages 里包含 ``未找到依据`` 之外的上下文块，返回"引用第 1 块"的答案；
    - 否则返回拒绝标记。
    """

    model = "fake/llm"

    def __init__(
        self,
        *,
        fixed_text: str | None = None,
        prompt_tokens: int = 10,
        completion_tokens: int = 5,
        fail_times: int = 0,
    ) -> None:
        self.fixed_text = fixed_text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.fail_times = fail_times
        self.calls: list[list[dict[str, str]]] = []

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise LLMError("fake failure")

        if self.fixed_text is not None:
            text = self.fixed_text
        else:
            joined = "\n".join(message.get("content", "") for message in messages)
            text = (
                "根据员工手册，试用期最长不得超过六个月。[1]"
                if "[1]" in joined
                else "未找到依据"
            )

        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
        )
