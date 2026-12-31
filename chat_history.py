"""SQLite-backed persistent storage for chat sessions and study messages."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

BASE_DIR = Path(__file__).resolve().parent


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_db_path() -> Path:
    configured = os.getenv("CHAT_HISTORY_DB", "").strip()
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else BASE_DIR / path
    data_dir = os.getenv("DATA_DIR", "data").strip() or "data"
    base = Path(data_dir)
    if not base.is_absolute():
        base = BASE_DIR / base
    return base / "chat_history.db"


def _make_title(first_question: str, max_len: int = 48) -> str:
    cleaned = " ".join(first_question.strip().split())
    if not cleaned:
        return "New Study Chat"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


class ChatHistoryStore:
    """Persist multiple chat sessions and full AI messages (with sources) in SQLite."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'pdf_only',
                    provider TEXT NOT NULL DEFAULT '',
                    retrieval TEXT NOT NULL DEFAULT '',
                    disclaimer TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    target_docs_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                    ON chat_messages(session_id, created_at);
                """
            )

    def create_session(self, title: str = "New Study Chat") -> dict[str, object]:
        now = _utc_now()
        session_id = str(uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, title, now, now),
            )
        return {
            "id": session_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "pdf_names": [],
        }

    def ensure_session(self, session_id: str | None = None) -> dict[str, object]:
        if session_id:
            existing = self.get_session(session_id)
            if existing is not None:
                return existing
        return self.create_session()

    def get_session(self, session_id: str) -> dict[str, object] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.session_id = s.id
                WHERE s.id = ?
                GROUP BY s.id
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            pdf_rows = conn.execute(
                "SELECT target_docs_json FROM chat_messages WHERE session_id = ? AND target_docs_json != '[]'",
                (session_id,),
            ).fetchall()

        pdf_names: list[str] = []
        for prow in pdf_rows:
            try:
                for name in json.loads(prow["target_docs_json"] or "[]"):
                    if name and name not in pdf_names:
                        pdf_names.append(str(name))
            except Exception:
                continue

        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "message_count": int(row["message_count"]),
            "pdf_names": pdf_names,
        }

    def list_sessions(self, include_empty: bool = False) -> list[dict[str, object]]:
        having = "" if include_empty else "HAVING COUNT(m.id) > 0"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.session_id = s.id
                GROUP BY s.id
                {having}
                ORDER BY s.updated_at DESC
                """
            ).fetchall()

            results: list[dict[str, object]] = []
            for row in rows:
                pdf_rows = conn.execute(
                    "SELECT target_docs_json FROM chat_messages WHERE session_id = ? AND target_docs_json != '[]'",
                    (row["id"],),
                ).fetchall()
                pdf_names: list[str] = []
                for prow in pdf_rows:
                    try:
                        for name in json.loads(prow["target_docs_json"] or "[]"):
                            if name and name not in pdf_names:
                                pdf_names.append(str(name))
                    except Exception:
                        continue
                results.append(
                    {
                        "id": row["id"],
                        "title": row["title"],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                        "message_count": int(row["message_count"]),
                        "pdf_names": pdf_names,
                    }
                )
        return results

    def add_message(self, session_id: str, message: dict[str, object]) -> dict[str, object]:
        now = _utc_now()
        msg_id = str(message.get("id") or uuid4())
        role = str(message.get("role", "user"))
        content = str(message.get("content", ""))
        mode = str(message.get("mode", "pdf_only"))
        provider = str(message.get("provider", ""))
        retrieval = str(message.get("retrieval", ""))
        disclaimer = message.get("disclaimer")
        sources = list(message.get("sources") or [])  # type: ignore[arg-type]
        target_docs = list(message.get("target_docs") or [])  # type: ignore[arg-type]

        with self._connect() as conn:
            # Auto-title the session from the first user message.
            if role == "user":
                current = conn.execute(
                    "SELECT title FROM chat_sessions WHERE id = ?",
                    (session_id,),
                ).fetchone()
                if current and current["title"] == "New Study Chat":
                    conn.execute(
                        "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
                        (_make_title(content), now, session_id),
                    )
                else:
                    conn.execute(
                        "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
                        (now, session_id),
                    )
            else:
                conn.execute(
                    "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
                    (now, session_id),
                )

            conn.execute(
                """
                INSERT INTO chat_messages (
                    id, session_id, role, content, mode, provider, retrieval,
                    disclaimer, sources_json, target_docs_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    session_id,
                    role,
                    content,
                    mode,
                    provider,
                    retrieval,
                    str(disclaimer) if disclaimer else None,
                    json.dumps(sources),
                    json.dumps(target_docs),
                    now,
                ),
            )

        saved = dict(message)
        saved["id"] = msg_id
        saved["session_id"] = session_id
        saved["created_at"] = now
        return saved

    def get_messages(self, session_id: str) -> list[dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE session_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()

        results: list[dict[str, object]] = []
        for row in rows:
            try:
                sources = json.loads(row["sources_json"] or "[]")
            except Exception:
                sources = []
            try:
                target_docs = json.loads(row["target_docs_json"] or "[]")
            except Exception:
                target_docs = []
            msg: dict[str, object] = {
                "id": row["id"],
                "session_id": row["session_id"],
                "role": row["role"],
                "content": row["content"],
                "mode": row["mode"],
                "target_docs": target_docs,
                "created_at": row["created_at"],
            }
            if row["role"] == "assistant":
                msg["provider"] = row["provider"]
                msg["retrieval"] = row["retrieval"]
                msg["disclaimer"] = row["disclaimer"]
                msg["sources"] = sources
            results.append(msg)
        return results

    def clear_session_messages(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
                ("New Study Chat", _utc_now(), session_id),
            )

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
            return cursor.rowcount > 0
