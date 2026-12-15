"""SQLite 连接、schema 与迁移。

为什么先用 SQLite 而不是直接上 PostgreSQL：
本项目的瓶颈在检索延迟和模型推理，不在数据库；SQLite 零部署、单文件、
事务完整，配合 WAL 足以支撑"单机 + 每秒几十次查询"的演示与评测。

schema 用 ``PRAGMA user_version`` 做版本号。当前 v2：
v1 是文档/索引元数据，v2 增加了会话与消息。迁移只做"加表"这种可逆操作，
不自动改已有表结构——那样在用户机器上无法回滚。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from rag.exceptions import ChunkStoreError

SCHEMA_VERSION = 2

#: v1：文档、chunk、索引版本
_SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    doc_type    TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    n_chars     INTEGER NOT NULL,
    n_pages     INTEGER NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    version      TEXT NOT NULL,
    chunk_id     TEXT NOT NULL,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    -- filename / doc_type 冗余存储：检索热路径上避免每次 join documents
    filename     TEXT NOT NULL,
    doc_type     TEXT NOT NULL,
    chunk_index  INTEGER NOT NULL,
    text         TEXT NOT NULL,
    char_start   INTEGER NOT NULL,
    char_end     INTEGER NOT NULL,
    page_no      INTEGER NOT NULL,
    page_end     INTEGER NOT NULL,
    token_count  INTEGER NOT NULL,
    strategy     TEXT NOT NULL,
    size         INTEGER NOT NULL,
    overlap      INTEGER NOT NULL,
    section      TEXT,
    PRIMARY KEY (version, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_chunks_version ON chunks(version);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS index_versions (
    version      TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    chunk_count  INTEGER NOT NULL,
    corpus_hash  TEXT NOT NULL,
    path         TEXT NOT NULL,
    active       INTEGER NOT NULL DEFAULT 0
);
"""

#: v2：多轮会话
_SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    message_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role           TEXT NOT NULL,
    content        TEXT NOT NULL,
    citations_json TEXT,
    created_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, message_id);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """建立连接并设置 PRAGMA。

    - WAL：读写不互相阻塞（build 与 search 可能同时开库）
    - busy_timeout：并发写入时等一会儿而不是立刻报 database is locked
    - foreign_keys：SQLite 默认不开启，必须显式打开
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(target), check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=5000")
    return connection


def init_db(connection: sqlite3.Connection) -> None:
    """建表或迁移。版本高于代码时**拒绝启动**，不尝试降级。"""
    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if version == SCHEMA_VERSION:
        return
    if version in (0, 1):
        if version == 0:
            connection.executescript(_SCHEMA_V1)
        connection.executescript(_SCHEMA_V2)
        connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        connection.commit()
        return
    raise ChunkStoreError(
        f"数据库 schema 版本不兼容：文件为 v{version}，代码期望 v{SCHEMA_VERSION}。"
        "请重建数据库，或使用对应版本的代码。"
    )


def open_database(path: str | Path) -> sqlite3.Connection:
    """连接 + 建表，一步到位。"""
    connection = connect(path)
    init_db(connection)
    return connection
