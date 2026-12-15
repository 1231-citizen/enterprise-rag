"""存储子包：SQLite 连接与 Chunk 元数据。"""

from __future__ import annotations

from rag.storage.chunk_store import ChunkStore, DocumentRecord, SqliteChunkStore
from rag.storage.db import SCHEMA_VERSION, connect, init_db, open_database

__all__ = [
    "SCHEMA_VERSION",
    "ChunkStore",
    "DocumentRecord",
    "SqliteChunkStore",
    "connect",
    "init_db",
    "open_database",
]
