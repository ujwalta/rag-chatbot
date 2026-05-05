# memory/history.py
# Stores per-user conversation history in SQLite.
# SQLite = zero config, zero cost, runs as a local file.
# We keep only the last N turns to stay within LLM token limits.

import os
import sqlite3
from datetime import datetime
from typing import List, Dict

DB_PATH = os.getenv("SQLITE_PATH", "./data/memory.db")


def init_db() -> None:
    """Create tables if they don't exist. Called once at startup."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   TEXT    NOT NULL,
            role      TEXT    NOT NULL,
            content   TEXT    NOT NULL,
            timestamp TEXT    NOT NULL
        )
    """)
    # Index for fast per-user queries
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_user_id ON chat_history (user_id)
    """)
    conn.commit()
    conn.close()
    print("[ok] SQLite memory DB ready.")


def save_message(user_id: str, role: str, content: str) -> None:
    """Persist a single message turn."""
    conn = _connect()
    conn.execute(
        "INSERT INTO chat_history (user_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (str(user_id), str(role), str(content), datetime.utcnow().isoformat())
    )
    conn.commit()
    conn.close()


def get_history(user_id: str, last_n: int = 8) -> List[Dict[str, str]]:
    """
    Fetch the last N messages for a user.
    Returns in chronological order (oldest first) so LLM gets correct flow.
    last_n=8 means 4 user + 4 assistant turns — enough context, low token cost.
    """
    conn = _connect()
    rows = conn.execute(
        """
        SELECT role, content
        FROM chat_history
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (str(user_id), last_n)
    ).fetchall()
    conn.close()

    # Reverse: DB gives newest-first, LLM needs oldest-first
    return [{"role": row[0], "content": row[1]} for row in reversed(rows)]


def clear_history(user_id: str) -> None:
    """Wipe conversation history for a user (e.g., on session reset)."""
    conn = _connect()
    conn.execute("DELETE FROM chat_history WHERE user_id = ?", (str(user_id),))
    conn.commit()
    conn.close()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn