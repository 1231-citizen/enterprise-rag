"""结构化日志。

目标不是"好看"，而是**一次问答的所有日志能被一个 request_id 串起来**，
方便事后回答"这条答案当时检到了哪些 chunk、耗时多少"。

实现要点：用 ``contextvars`` 而不是传参，避免每个函数签名都多一个 logger 参数。
"""

from __future__ import annotations

import contextvars
import logging
import sys
import uuid

# 协程 / 线程安全的"当前请求 ID"，默认 "-" 表示不在请求上下文中
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(request_id)s | %(name)-28s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"

# 这些库在 INFO 级别非常吵，且对我们的排障没有帮助
_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "sentence_transformers",
    "transformers",
    "faiss",
    "matplotlib",
)

_configured = False


class RequestIdFilter(logging.Filter):
    """把 contextvar 里的 request_id 注入到 LogRecord。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def setup_logging(level: str = "INFO", stream=None, force: bool = False) -> None:
    """幂等地初始化根日志器。

    :param level: 日志级别字符串，例如 ``INFO`` / ``DEBUG``
    :param stream: 输出流，默认 stdout（容器里 stdout 才是正确选择）
    :param force: 为 True 时即使已初始化也重新配置（测试用）
    """
    global _configured
    if _configured and not force:
        return

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    handler.addFilter(RequestIdFilter())

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def new_request_id() -> str:
    """12 位十六进制，够短能肉眼比对，也够长不会撞。"""
    return uuid.uuid4().hex[:12]


def bind_request_id(request_id: str | None = None) -> str:
    """设置当前上下文的 request_id，返回最终使用的值。"""
    rid = request_id or new_request_id()
    request_id_var.set(rid)
    return rid
