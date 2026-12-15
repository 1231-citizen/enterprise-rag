"""领域异常与 HTTP 状态映射。

约定：
1. 业务代码只抛 :class:`RagError` 的子类，不抛裸 ``ValueError``；
2. 每个异常自带稳定的 ``code``（给前端 / 文档 / 日志用）和 ``http_status``；
3. HTTP 细节只出现在 API 层，业务层不知道 HTTP 的存在。

这样做的收益：同样的错误在 CLI、Streamlit 和 FastAPI 里能得到一致的编码，
测试可以断言 ``code`` 而不是断言中文文案。
"""

from __future__ import annotations

from typing import Any


class RagError(Exception):
    """所有可预期错误的基类。"""

    code = "internal_error"
    http_status = 500
    message = "服务内部错误"

    def __init__(self, message: str | None = None, *, detail: Any = None) -> None:
        self.message = message or self.message
        self.detail = detail
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.detail is not None:
            payload["detail"] = self.detail
        return {"error": payload}

    def __repr__(self) -> str:  # 日志里可读，且不泄露堆栈
        return f"{type(self).__name__}(code={self.code!r}, message={self.message!r})"


# --------------------------------------------------------------------------- #
# 配置与启动
# --------------------------------------------------------------------------- #
class ConfigError(RagError):
    code = "config_error"
    http_status = 500
    message = "配置不合法"


class IndexNotReadyError(RagError):
    code = "index_not_ready"
    http_status = 503
    message = "索引尚未就绪，请先构建索引"


# --------------------------------------------------------------------------- #
# 文档处理
# --------------------------------------------------------------------------- #
class IngestError(RagError):
    code = "ingest_error"
    http_status = 422
    message = "文档处理失败"


class UnsupportedFileTypeError(IngestError):
    code = "unsupported_file_type"
    http_status = 400
    message = "不支持的文件类型"


class DocumentParseError(IngestError):
    code = "document_parse_error"
    http_status = 422
    message = "文档解析失败"


class EmptyDocumentError(IngestError):
    code = "empty_document"
    http_status = 422
    message = "文档清洗后没有可用文本"


class DuplicateDocumentError(IngestError):
    code = "duplicate_document"
    http_status = 409
    message = "文档已存在"


class DocumentNotFoundError(RagError):
    code = "document_not_found"
    http_status = 404
    message = "文档不存在"


class SplitterError(RagError):
    code = "splitter_error"
    http_status = 400
    message = "切分参数不合法"


# --------------------------------------------------------------------------- #
# 检索与生成
# --------------------------------------------------------------------------- #
class RetrievalError(RagError):
    code = "retrieval_error"
    http_status = 500
    message = "检索失败"


class LLMError(RagError):
    code = "llm_error"
    http_status = 502
    message = "大模型调用失败"


class LLMTimeoutError(LLMError):
    code = "llm_timeout"
    http_status = 504
    message = "大模型调用超时"


class LLMRateLimitError(LLMError):
    code = "llm_rate_limited"
    http_status = 429
    message = "大模型限流，请稍后重试"


class SessionNotFoundError(RagError):
    code = "session_not_found"
    http_status = 404
    message = "会话不存在"


# --------------------------------------------------------------------------- #
# 向量化与索引
# --------------------------------------------------------------------------- #
class EmbeddingError(RagError):
    code = "embedding_error"
    http_status = 500
    message = "文本向量化失败"


class ModelLoadError(EmbeddingError):
    code = "model_load_error"
    http_status = 500
    message = "Embedding 模型加载失败"


# --------------------------------------------------------------------------- #
# 存储与索引
# --------------------------------------------------------------------------- #
class ChunkStoreError(RagError):
    code = "chunk_store_error"
    http_status = 500
    message = "Chunk 元数据存储失败"


class VectorStoreError(RagError):
    code = "vector_store_error"
    http_status = 500
    message = "向量索引操作失败"


class IndexMismatchError(VectorStoreError):
    """索引与当前配置/模型不匹配——宁可不启动，也不能静默返回错误排序。"""

    code = "index_mismatch"
    http_status = 500
    message = "索引与当前配置不匹配"


class IndexCorruptError(VectorStoreError):
    code = "index_corrupt"
    http_status = 500
    message = "索引文件损坏或不完整"


class DuplicateVectorIdError(VectorStoreError):
    code = "duplicate_vector_id"
    http_status = 409
    message = "向量 ID 重复"


# --------------------------------------------------------------------------- #
# 生成
# --------------------------------------------------------------------------- #
class GenerationError(RagError):
    code = "generation_error"
    http_status = 500
    message = "答案生成失败"
