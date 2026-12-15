"""会话与消息存储。

为什么要落库而不是放内存字典：
"多轮对话"的验收标准之一是**服务重启后历史还在**；内存方案在演示时很容易翻车，
而且无法回答"上一轮问了什么"这类排查问题。

消息与 session 是级联删除关系（``ON DELETE CASCADE``），删会话不会留下孤儿消息。
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from rag.exceptions import SessionNotFoundError
from rag.schemas import Citation
from rag.storage.db import open_database


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Session(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    title: str = ""
    created_at: str
    updated_at: str
    message_count: int = 0


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: int
    session_id: str
    role: str
    content: str
    citations: list[Citation] = Field(default_factory=list)
    created_at: str


@runtime_checkable
class SessionStore(Protocol):
    def create_session(self, title: str = "") -> Session: ...

    def get_session(self, session_id: str) -> Session: ...

    def list_sessions(self, limit: int = 50) -> list[Session]: ...

    def delete_session(self, session_id: str) -> None: ...

    def clear_messages(self, session_id: str) -> int: ...

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        citations: Sequence[Citation] | None = None,
    ) -> ChatMessage: ...

    def history(self, session_id: str, limit: int = 20) -> list[tuple[str, str]]: ...


class SqliteSessionStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn = open_database(self.path)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # 会话
    # ------------------------------------------------------------------ #
    def create_session(self, title: str = "") -> Session:
        session_id = f"s_{uuid.uuid4().hex[:12]}"
        stamp = _now()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions(session_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, title.strip(), stamp, stamp),
            )
        return Session(
            session_id=session_id, title=title.strip(), created_at=stamp, updated_at=stamp
        )

    def get_session(self, session_id: str) -> Session:
        with self._lock:
            row = self._conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM messages m "
                "WHERE m.session_id = s.session_id) AS n "
                "FROM sessions s WHERE s.session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            raise SessionNotFoundError(f"会话不存在：{session_id}")
        return Session(
            session_id=row["session_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=int(row["n"]),
        )

    def list_sessions(self, limit: int = 50) -> list[Session]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM messages m "
                "WHERE m.session_id = s.session_id) AS n "
                "FROM sessions s ORDER BY s.updated_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [
            Session(
                session_id=row["session_id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                message_count=int(row["n"]),
            )
            for row in rows
        ]

    def delete_session(self, session_id: str) -> None:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            if cursor.rowcount == 0:
                raise SessionNotFoundError(f"会话不存在：{session_id}")

    def clear_messages(self, session_id: str) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (_now(), session_id),
            )
        return int(cursor.rowcount)

    # ------------------------------------------------------------------ #
    # 消息
    # ------------------------------------------------------------------ #
    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        citations: Sequence[Citation] | None = None,
    ) -> ChatMessage:
        payload = json.dumps(
            [citation.model_dump() for citation in citations or []], ensure_ascii=False
        )
        stamp = _now()
        with self._lock, self._conn:
            exists = self._conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not exists:
                raise SessionNotFoundError(f"会话不存在：{session_id}")
            cursor = self._conn.execute(
                "INSERT INTO messages(session_id, role, content, citations_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, payload, stamp),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (stamp, session_id),
            )
        return ChatMessage(
            message_id=int(cursor.lastrowid or 0),
            session_id=session_id,
            role=role,
            content=content,
            citations=list(citations or []),
            created_at=stamp,
        )

    def history(self, session_id: str, limit: int = 20) -> list[tuple[str, str]]:
        """最近 ``limit`` 条消息，按时间正序返回 ``[(role, content), ...]``。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? "
                "ORDER BY message_id DESC LIMIT ?",
                (session_id, max(1, int(limit))),
            ).fetchall()
        return [(row["role"], row["content"]) for row in reversed(rows)]

    def messages(self, session_id: str, limit: int = 100) -> list[ChatMessage]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY message_id ASC LIMIT ?",
                (session_id, max(1, int(limit))),
            ).fetchall()
        result: list[ChatMessage] = []
        for row in rows:
            raw = row["citations_json"] or "[]"
            try:
                citations = [Citation(**item) for item in json.loads(raw)]
            except Exception:  # 历史数据损坏不应让整个接口 500
                citations = []
            result.append(
                ChatMessage(
                    message_id=int(row["message_id"]),
                    session_id=row["session_id"],
                    role=row["role"],
                    content=row["content"],
                    citations=citations,
                    created_at=row["created_at"],
                )
            )
        return result

    def close(self) -> None:
        with self._lock:
            self._conn.close()
