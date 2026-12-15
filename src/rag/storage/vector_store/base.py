"""向量库契约与索引元数据。

这里定义三样东西：

1. ``VectorStore``：向量库的最小接口（加、查、存、读）；
2. ``IndexMeta``：索引的"身份证"，加载时必须校验；
3. ``ScoredId`` / ``AddReport``：跨模块的返回结构。

``IndexMeta`` 存在的唯一理由是**防止静默错误**：
用 512 维的模型建的索引，拿 768 维的模型去查，FAISS 会直接崩；
但用另一个 512 维模型去查，FAISS 不会报错，只会安静地返回垃圾排序。
后者是最难排查的线上问题，所以模型标识必须写进索引并强校验。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from rag.exceptions import IndexMismatchError

#: 元数据 schema 版本，与代码里的解析逻辑绑定
META_VERSION = 1

#: 距离度量：归一化向量的内积 == 余弦
DISTANCE_METRIC = "cosine_via_inner_product"


class ScoredId(BaseModel):
    """向量库的检索返回单元：只有 id 与分数，不带文本。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    score: float
    row: int


class AddReport(BaseModel):
    """一次批量写入的结果统计。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    added: int = 0
    skipped_duplicate: int = 0

    @property
    def total(self) -> int:
        return self.added + self.skipped_duplicate


class IndexMeta(BaseModel):
    """索引元数据（落盘为 ``index_meta.json``）。"""

    model_config = ConfigDict(extra="forbid")

    meta_version: int = META_VERSION
    index_version: str

    # 模型身份：决定向量空间是否可比
    embedding_model: str
    model_revision: str = "default"
    embedding_dimension: int = Field(ge=1)
    normalize_embeddings: bool = True

    # 索引形态
    distance_metric: str = DISTANCE_METRIC
    index_type: str = "IndexFlatIP"

    # 语料与切分
    chunk_count: int = Field(ge=0)
    corpus_hash: str = ""
    chunking_strategy: str
    chunk_size: int = Field(ge=1)
    chunk_overlap: int = Field(ge=0)

    # 构建信息
    created_at: str = ""
    build_elapsed_ms: int = 0

    # 完整性校验
    faiss_index_sha256: str = ""
    id_map_sha256: str = ""

    def ensure_compatible(
        self,
        *,
        model_id: str,
        dim: int,
        normalize: bool,
        chunking_strategy: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        """校验索引与当前查询配置是否匹配；不匹配抛 :class:`IndexMismatchError`。

        ``model_revision`` 只做记录、不做强校验：HF 的 revision 可能是
        ``main``，也可能是解析后的 commit sha，直接比较会误报。
        """
        problems: list[str] = []
        if self.meta_version != META_VERSION:
            problems.append(f"meta_version={self.meta_version}（期望 {META_VERSION}）")
        if model_id != self.embedding_model:
            problems.append(f"模型不同：索引用 {self.embedding_model}，当前用 {model_id}")
        if dim != self.embedding_dimension:
            problems.append(f"维度不同：索引 {self.embedding_dimension}，当前 {dim}")
        if normalize != self.normalize_embeddings:
            problems.append(
                f"归一化设置不同：索引 {self.normalize_embeddings}，当前 {normalize}"
            )
        if chunking_strategy is not None and chunking_strategy != self.chunking_strategy:
            problems.append(
                f"切分策略不同：索引 {self.chunking_strategy}，当前 {chunking_strategy}"
            )
        if chunk_size is not None and chunk_size != self.chunk_size:
            problems.append(f"chunk_size 不同：索引 {self.chunk_size}，当前 {chunk_size}")
        if chunk_overlap is not None and chunk_overlap != self.chunk_overlap:
            problems.append(f"chunk_overlap 不同：索引 {self.chunk_overlap}，当前 {chunk_overlap}")

        if problems:
            raise IndexMismatchError(
                "索引与当前配置不匹配，拒绝加载（请重建索引或改回原配置）：\n  - "
                + "\n  - ".join(problems)
            )

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_file(cls, path: str | Path) -> IndexMeta:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


@runtime_checkable
class VectorStore(Protocol):
    """向量库接口。"""

    dim: int

    @property
    def n_vectors(self) -> int: ...

    def add(
        self,
        vectors: np.ndarray,
        ids: Sequence[str],
        *,
        on_duplicate: str = "skip",
    ) -> AddReport: ...

    def search(self, vectors: np.ndarray, top_k: int) -> list[list[ScoredId]]: ...

    def save(self, directory: str | Path, meta: IndexMeta) -> None: ...

    def stats(self) -> dict[str, object]: ...


def compute_corpus_hash(doc_sha256: Sequence[str], chunking: object) -> str:
    """语料 + 切分参数的稳定摘要。

    只包含**决定 chunk 集合**的字段：文档内容哈希与切分参数。
    换模型不会改变 chunk，所以不进来；换 chunk_size 必须变，所以进来。
    """
    payload = {
        "docs": sorted(doc_sha256),
        "chunking": {
            "strategy": getattr(chunking, "strategy", ""),
            "size": getattr(chunking, "size", 0),
            "overlap": getattr(chunking, "overlap", 0),
        },
    }
    import hashlib

    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
