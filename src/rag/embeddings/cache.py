"""Embedding 缓存：装饰器 + 可插拔后端。

为什么必须是"装饰器"而不是在 ``BGEEmbedder`` 里加一层 if：

1. 缓存属于"怎么用模型"，不属于"模型是什么"。混进实现里，BGE 类会同时承担两件事；
2. ``FakeEmbedder`` 也要能缓存，装饰器天然复用；
3. 关掉缓存只需不装饰，不需要改任何实现代码。

缓存键的设计是这个模块最重要的一行：**模型标识 + revision + 维度 + 归一化开关 +
doc/query 模式 + 查询前缀**全部进键。少任何一个都可能静默复用错误向量——
比如同一句话作为文档和作为查询，在配置了前缀时向量并不相同。
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from rag.config import PROJECT_ROOT, EmbeddingConfig
from rag.embeddings.base import Embedder, EncodeStats
from rag.logging import get_logger

logger = get_logger(__name__)

#: SQLite 单条语句的参数上限保守取值（老版本默认 999）
_IN_CLAUSE_LIMIT = 500

#: 缓存模式：文档与查询分开算键
MODE_DOC = "doc"
MODE_QUERY = "query"


@dataclass(frozen=True)
class CacheStats:
    """一次编码的缓存命中情况。"""

    hits: int = 0
    misses: int = 0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        if self.total <= 0:
            return 0.0
        return round(self.hits / self.total, 4)


@runtime_checkable
class CacheBackend(Protocol):
    """键 → 向量的最小存储接口。"""

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]: ...

    def set_many(self, items: Mapping[str, np.ndarray]) -> None: ...

    def __len__(self) -> int: ...

    def close(self) -> None: ...


class MemoryCache:
    """进程内 LRU。适合单次会话与测试；进程退出即消失。"""

    def __init__(self, max_entries: int = 50000) -> None:
        self._data: OrderedDict[str, np.ndarray] = OrderedDict()
        self._max_entries = max(1, int(max_entries))

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for key in keys:
            vector = self._data.get(key)
            if vector is not None:
                self._data.move_to_end(key)
                found[key] = vector
        return found

    def set_many(self, items: Mapping[str, np.ndarray]) -> None:
        for key, vector in items.items():
            self._data[key] = np.ascontiguousarray(vector, dtype=np.float32)
            self._data.move_to_end(key)
        while len(self._data) > self._max_entries:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)

    def close(self) -> None:
        self._data.clear()


class SqliteCache:
    """SQLite 持久化缓存：跨进程、跨实验复用。

    单文件、零额外依赖、事务写入；向量按 float32 原始字节存 BLOB，
    读回来零拷贝转 ndarray（再 copy 一次保证内存连续）。
    """

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS embeddings (
        key    TEXT PRIMARY KEY,
        dim    INTEGER NOT NULL,
        vector BLOB    NOT NULL
    )
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_absolute():
            self.path = PROJECT_ROOT / self.path
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(self._SCHEMA)
        self._conn.commit()
        self._lock = threading.Lock()

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        if not keys:
            return {}
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for offset in range(0, len(keys), _IN_CLAUSE_LIMIT):
                window = list(keys[offset : offset + _IN_CLAUSE_LIMIT])
                placeholders = ",".join("?" * len(window))
                rows = self._conn.execute(
                    f"SELECT key, dim, vector FROM embeddings WHERE key IN ({placeholders})",
                    window,
                ).fetchall()
                for key, dim, blob in rows:
                    found[key] = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
        return found

    def set_many(self, items: Mapping[str, np.ndarray]) -> None:
        if not items:
            return
        payload = []
        for key, vector in items.items():
            array = np.ascontiguousarray(vector, dtype=np.float32)
            payload.append((key, int(array.shape[0]), array.tobytes()))
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embeddings(key, dim, vector) VALUES (?, ?, ?)",
                payload,
            )

    def __len__(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class CachedEmbedder:
    """给任意 ``Embedder`` 套一层缓存，自身仍满足 ``Embedder`` 协议。"""

    def __init__(
        self,
        inner: Embedder,
        backend: CacheBackend,
        *,
        fingerprint: str,
    ) -> None:
        self._inner = inner
        self._backend = backend
        self._fingerprint = fingerprint

        # 协议字段直接透传：调用方不应该感知到"外面包了一层"
        self.model_id = inner.model_id
        self.revision = inner.revision
        self.dim = inner.dim
        self.normalize = inner.normalize
        self.max_seq_length = inner.max_seq_length

        self.last_stats: EncodeStats | None = None
        self.cache_stats = CacheStats()

    # ------------------------------------------------------------------ #
    # 键
    # ------------------------------------------------------------------ #
    def key_for(self, text: str, mode: str = MODE_DOC) -> str:
        """公开的键计算：调试时能定位"这条文本在缓存里对应哪个键"。"""
        raw = f"{self._fingerprint}|{mode}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _valid(self, vector: np.ndarray | None) -> bool:
        """维度不符的缓存条目视为未命中——旧模型/旧配置的残留不能污染结果。"""
        return vector is not None and vector.shape == (self.dim,)

    # ------------------------------------------------------------------ #
    # Embedder 接口
    # ------------------------------------------------------------------ #
    def encode_documents(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        items = list(texts)
        if not items:
            self._inner.encode_documents([], batch_size=batch_size)
            self.last_stats = self._inner.last_stats
            self.cache_stats = CacheStats()
            return np.zeros((0, self.dim), dtype=np.float32)

        keys = [self.key_for(text if isinstance(text, str) else "", MODE_DOC) for text in items]
        cached = self._backend.get_many(keys)

        vectors = np.zeros((len(items), self.dim), dtype=np.float32)
        served = 0
        for index, key in enumerate(keys):
            vector = cached.get(key)
            if self._valid(vector):
                vectors[index] = vector
                served += 1

        # 同一批次里可能有多条相同文本：只编码一次
        pending: dict[str, str] = {}
        for index, key in enumerate(keys):
            if not self._valid(cached.get(key)) and key not in pending:
                pending[key] = items[index]

        if pending:
            fresh = self._inner.encode_documents(
                list(pending.values()), batch_size=batch_size
            )
            fresh_map = {
                key: fresh[position] for position, key in enumerate(pending)
            }
            self._backend.set_many(fresh_map)
            for index, key in enumerate(keys):
                vector = fresh_map.get(key)
                if vector is not None:
                    vectors[index] = vector
            self.last_stats = self._inner.last_stats

        self.cache_stats = CacheStats(hits=served, misses=len(items) - served)
        return vectors

    def encode_query(self, text: str) -> np.ndarray:
        key = self.key_for(text or "", MODE_QUERY)
        cached = self._backend.get_many([key])
        vector = cached.get(key)

        if self._valid(vector):
            self.cache_stats = CacheStats(hits=1, misses=0)
            return vector

        vector = self._inner.encode_query(text)
        self._backend.set_many({key: vector})
        self.last_stats = self._inner.last_stats
        self.cache_stats = CacheStats(hits=0, misses=1)
        return vector

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    @property
    def backend_entries(self) -> int:
        return len(self._backend)

    @property
    def load_ms(self) -> int | None:
        """透传底层模型的加载耗时（假实现没有这个属性）。"""
        return getattr(self._inner, "load_ms", None)

    def close(self) -> None:
        self._backend.close()


def embedding_fingerprint(config: EmbeddingConfig) -> str:
    """影响向量结果的配置摘要，缓存键的前缀。

    刻意**不包含** device / batch_size / cache 相关配置：
    它们不影响向量数值（实测 CPU 与 CUDA 输出一致），包含进来只会造成无谓的缓存失效。
    """
    return (
        f"{config.model}@{config.resolved_revision or 'default'}"
        f"|dim{config.dim}"
        f"|norm{int(config.normalize)}"
        f"|seq{config.max_seq_length}"
        f"|prefix{config.query_prefix}"
    )


def create_cache_backend(config: EmbeddingConfig) -> CacheBackend:
    """按配置构造缓存后端。"""
    if config.cache_backend == "memory":
        return MemoryCache(max_entries=config.cache_max_entries)
    return SqliteCache(config.cache_path)
