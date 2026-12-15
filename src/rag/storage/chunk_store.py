"""Chunk 元数据存储（SQLite 实现）。

为什么元数据必须单独存，而不是塞进 FAISS 或 sidecar JSON：

1. 检索只需要"向量 + chunk_id"，但**回答用户**需要文本、文件名、页码；
2. 按 id 批量取回是主键查询，比每次读整个 JSON 快、也省内存；
3. 与向量库解耦——将来换 HNSW / Milvus，元数据层一行都不用改；
4. 版本化：同一份文本在不同索引版本里可以共存，支持回滚。

``version`` 是索引版本号。复合主键 ``(version, chunk_id)`` 而不是只用 ``chunk_id``：
同一文本在不同切分参数下 chunk_id 会变，但跨版本可能有交集，
只用 chunk_id 会互相覆盖，导致"回滚到旧版本时元数据已经是新的"。
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from rag.exceptions import ChunkStoreError
from rag.schemas import Chunk, DocType, LoadedDocument
from rag.storage.db import open_database

#: SQLite 单条语句的参数上限保守取值（老版本默认 999）
_IN_CLAUSE_LIMIT = 500

_COLUMNS = (
    "version",
    "chunk_id",
    "doc_id",
    "filename",
    "doc_type",
    "chunk_index",
    "text",
    "char_start",
    "char_end",
    "page_no",
    "page_end",
    "token_count",
    "strategy",
    "size",
    "overlap",
    "section",
)


def _now() -> str:
    # 不用 datetime.UTC：它是 3.11+ 的 API，本项目要兼容 3.10
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DocumentRecord(BaseModel):
    """文档级元数据（不含全文）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    filename: str
    doc_type: DocType
    sha256: str
    n_chars: int
    n_pages: int
    created_at: str

    @classmethod
    def from_document(cls, document: LoadedDocument) -> DocumentRecord:
        return cls(
            doc_id=document.doc_id,
            filename=document.filename,
            doc_type=document.doc_type,
            sha256=document.sha256,
            n_chars=document.n_chars,
            n_pages=document.n_pages,
            created_at=_now(),
        )


@runtime_checkable
class ChunkStore(Protocol):
    """chunk_id → Chunk 的存储接口。"""

    def upsert_documents(self, documents: Sequence[DocumentRecord]) -> int: ...

    def replace_chunks(self, version: str, chunks: Sequence[Chunk]) -> int: ...

    def get_chunks(self, version: str, chunk_ids: Sequence[str]) -> dict[str, Chunk]: ...

    def count_chunks(self, version: str) -> int: ...

    def get_version_chunks(self, version: str) -> list[Chunk]: ...

    def list_documents(self) -> list[DocumentRecord]: ...

    def prune_documents(self, keep_doc_ids: Sequence[str]) -> int: ...

    def register_version(
        self, version: str, *, corpus_hash: str, chunk_count: int, path: str
    ) -> None: ...

    def set_active_version(self, version: str) -> None: ...

    def active_version(self) -> str | None: ...

    def delete_version(self, version: str) -> int: ...

    def close(self) -> None: ...


class SqliteChunkStore:
    """基于 SQLite 的 ChunkStore 实现。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn = open_database(self.path)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # 文档
    # ------------------------------------------------------------------ #
    def upsert_documents(self, documents: Sequence[DocumentRecord]) -> int:
        if not documents:
            return 0
        rows = [
            (
                item.doc_id,
                item.filename,
                item.doc_type.value,
                item.sha256,
                item.n_chars,
                item.n_pages,
                item.created_at,
            )
            for item in documents
        ]
        with self._lock, self._conn:
            # 用 ON CONFLICT DO UPDATE 而不是 INSERT OR REPLACE：
            # REPLACE 会先 DELETE 再 INSERT，触发 chunks 的级联删除
            self._conn.executemany(
                """
                INSERT INTO documents(
                    doc_id, filename, doc_type, sha256, n_chars, n_pages, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    doc_type = excluded.doc_type,
                    sha256   = excluded.sha256,
                    n_chars  = excluded.n_chars,
                    n_pages  = excluded.n_pages
                """,
                rows,
            )
        return len(rows)

    # ------------------------------------------------------------------ #
    # Chunk
    # ------------------------------------------------------------------ #
    def replace_chunks(self, version: str, chunks: Sequence[Chunk]) -> int:
        """整体替换某个版本的 chunk 集合（重建索引时的语义）。"""
        rows = [
            (
                version,
                chunk.chunk_id,
                chunk.doc_id,
                chunk.filename,
                chunk.doc_type.value,
                chunk.chunk_index,
                chunk.text,
                chunk.char_start,
                chunk.char_end,
                chunk.page_no,
                chunk.page_end,
                chunk.token_count,
                chunk.strategy,
                chunk.size,
                chunk.overlap,
                chunk.section,
            )
            for chunk in chunks
        ]
        placeholders = ", ".join("?" * len(_COLUMNS))
        try:
            with self._lock, self._conn:
                self._conn.execute("DELETE FROM chunks WHERE version = ?", (version,))
                if rows:
                    self._conn.executemany(
                        f"INSERT INTO chunks({', '.join(_COLUMNS)}) VALUES ({placeholders})",
                        rows,
                    )
        except sqlite3.IntegrityError as exc:
            # 典型原因：chunk 的 doc_id 不在 documents 表里（忘了先 upsert 文档）
            raise ChunkStoreError(f"写入 chunk 失败（外键/主键冲突）：{exc}") from exc
        return len(rows)

    def get_chunks(self, version: str, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """按 id 批量取回；不存在的 id 直接缺席（由调用方决定如何处理）。"""
        if not chunk_ids:
            return {}

        found: dict[str, Chunk] = {}
        with self._lock:
            for offset in range(0, len(chunk_ids), _IN_CLAUSE_LIMIT):
                window = list(chunk_ids[offset : offset + _IN_CLAUSE_LIMIT])
                marks = ", ".join("?" * len(window))
                rows = self._conn.execute(
                    f"SELECT * FROM chunks WHERE version = ? AND chunk_id IN ({marks})",
                    [version, *window],
                ).fetchall()
                for row in rows:
                    found[row["chunk_id"]] = _row_to_chunk(row)
        return found

    def count_chunks(self, version: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE version = ?", (version,)
            ).fetchone()
        return int(row[0]) if row else 0

    def get_version_chunks(self, version: str) -> list[Chunk]:
        """一次性取出该版本的全部 chunk（BM25 建索引用）。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks WHERE version = ? ORDER BY doc_id, chunk_index",
                (version,),
            ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [
            DocumentRecord(
                doc_id=row["doc_id"],
                filename=row["filename"],
                doc_type=DocType(row["doc_type"]),
                sha256=row["sha256"],
                n_chars=int(row["n_chars"]),
                n_pages=int(row["n_pages"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def prune_documents(self, keep_doc_ids: Sequence[str]) -> int:
        """删除不再属于当前语料的文档（其 chunk 会随外键级联删除）。"""
        keep = set(keep_doc_ids)
        with self._lock, self._conn:
            existing = {
                row["doc_id"] for row in self._conn.execute("SELECT doc_id FROM documents")
            }
            stale = list(existing - keep)
            removed = 0
            for offset in range(0, len(stale), _IN_CLAUSE_LIMIT):
                window = stale[offset : offset + _IN_CLAUSE_LIMIT]
                marks = ", ".join("?" * len(window))
                cursor = self._conn.execute(
                    f"DELETE FROM documents WHERE doc_id IN ({marks})", window
                )
                removed += int(cursor.rowcount)
        return removed

    # ------------------------------------------------------------------ #
    # 版本
    # ------------------------------------------------------------------ #
    def register_version(
        self, version: str, *, corpus_hash: str, chunk_count: int, path: str
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO index_versions(
                    version, created_at, chunk_count, corpus_hash, path, active
                )
                VALUES (?, ?, ?, ?, ?, 0)
                ON CONFLICT(version) DO UPDATE SET
                    chunk_count = excluded.chunk_count,
                    corpus_hash = excluded.corpus_hash,
                    path        = excluded.path
                """,
                (version, _now(), chunk_count, corpus_hash, path),
            )

    def set_active_version(self, version: str) -> None:
        with self._lock, self._conn:
            exists = self._conn.execute(
                "SELECT 1 FROM index_versions WHERE version = ?", (version,)
            ).fetchone()
            if not exists:
                raise ChunkStoreError(f"版本 {version} 未注册，拒绝设为活动版本")
            self._conn.execute("UPDATE index_versions SET active = 0")
            self._conn.execute(
                "UPDATE index_versions SET active = 1 WHERE version = ?", (version,)
            )

    def active_version(self) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT version FROM index_versions WHERE active = 1 LIMIT 1"
            ).fetchone()
        return str(row["version"]) if row else None

    def list_versions(self) -> list[dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT version, created_at, chunk_count, corpus_hash, path, active "
                "FROM index_versions ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_version(self, version: str) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM chunks WHERE version = ?", (version,))
            deleted = cursor.rowcount
            self._conn.execute("DELETE FROM index_versions WHERE version = ?", (version,))
        return int(deleted)

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, int]:
        with self._lock:
            documents = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            versions = self._conn.execute("SELECT COUNT(*) FROM index_versions").fetchone()[0]
        return {
            "documents": int(documents),
            "chunks": int(chunks),
            "versions": int(versions),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        filename=row["filename"],
        doc_type=DocType(row["doc_type"]),
        chunk_index=int(row["chunk_index"]),
        text=row["text"],
        char_start=int(row["char_start"]),
        char_end=int(row["char_end"]),
        page_no=int(row["page_no"]),
        page_end=int(row["page_end"]),
        token_count=int(row["token_count"]),
        strategy=row["strategy"],
        size=int(row["size"]),
        overlap=int(row["overlap"]),
        section=row["section"],
    )
