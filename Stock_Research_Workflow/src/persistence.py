"""SQLite-backed LangGraph checkpoints and research session metadata."""

from __future__ import annotations

import os
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver

DEFAULT_DATABASE_PATH = (
    Path(__file__).resolve().parents[1] / ".stock_research" / "sessions.sqlite"
)


@dataclass(frozen=True)
class ResearchSession:
    session_id: str
    title: str
    updated_at: str


@dataclass(frozen=True)
class ResearchUser:
    username_key: str
    username: str


class SessionStore:
    """Owns the session registry and the SQLite connection used by LangGraph."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        configured_path = database_path or os.getenv("STOCK_RESEARCH_DB_PATH")
        self.database_path = Path(configured_path or DEFAULT_DATABASE_PATH).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            self.database_path, check_same_thread=False, timeout=30
        )
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.checkpointer = SqliteSaver(self.connection)
        self.checkpointer.setup()
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS research_users (
                username_key TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS research_sessions (
                session_id TEXT PRIMARY KEY,
                username_key TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        columns = {
            row[1]
            for row in self.connection.execute(
                "PRAGMA table_info(research_sessions)"
            )
        }
        if "username_key" not in columns:
            self.connection.execute(
                "ALTER TABLE research_sessions ADD COLUMN username_key TEXT"
            )
        self.connection.commit()

    def get_or_create_user(self, username: str) -> ResearchUser:
        normalized = username.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", normalized):
            raise ValueError(
                "Use 1-64 letters, numbers, periods, underscores, or hyphens."
            )
        username_key = normalized.casefold()
        self.connection.execute(
            """
            INSERT OR IGNORE INTO research_users (username_key, username, created_at)
            VALUES (?, ?, ?)
            """,
            (username_key, normalized, _utc_now()),
        )
        self.connection.commit()
        row = self.connection.execute(
            "SELECT username_key, username FROM research_users WHERE username_key = ?",
            (username_key,),
        ).fetchone()
        if row is None:
            raise RuntimeError("Could not load the saved username.")
        return ResearchUser(*row)

    def create_session(self, username_key: str) -> ResearchSession:
        session_id = uuid.uuid4().hex
        now = _utc_now()
        self.connection.execute(
            """
            INSERT INTO research_sessions
                (session_id, username_key, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, username_key, "New session", now, now),
        )
        self.connection.commit()
        return ResearchSession(session_id, "New session", now)

    def list_sessions(self, username_key: str) -> list[ResearchSession]:
        rows = self.connection.execute(
            """
            SELECT session_id, title, updated_at
            FROM research_sessions
            WHERE username_key = ?
            ORDER BY updated_at DESC, created_at DESC
            """,
            (username_key,),
        ).fetchall()
        return [ResearchSession(*row) for row in rows]

    def update_session(self, username_key: str, session_id: str, query: str) -> None:
        now = _utc_now()
        title = " ".join(query.split())[:80] or "New session"
        cursor = self.connection.execute(
            """
            UPDATE research_sessions
            SET title = CASE WHEN title = 'New session' THEN ? ELSE title END,
                updated_at = ?
            WHERE session_id = ? AND username_key = ?
            """,
            (title, now, session_id, username_key),
        )
        if cursor.rowcount == 0:
            raise KeyError(f"Unknown research session for user: {session_id}")
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


@st.cache_resource(show_spinner=False)
def get_session_store() -> SessionStore:
    """Reuse the SQLite connection across Streamlit script reruns."""
    return SessionStore()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
