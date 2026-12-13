"""
SQLite Database Wrapper
=======================
Thread-safe connection with WAL mode. Uses a lock for writes.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.path,
            check_same_thread=False,
            isolation_level=None,       # autocommit; we manage txns ourselves
        )
        self._conn.row_factory = sqlite3.Row

        self._init_schema()

    # ------------------------------------------------------------------
    def _init_schema(self) -> None:
        schema_file = Path(__file__).parent / "schema.sql"
        if not schema_file.exists():
            raise FileNotFoundError(f"schema.sql not found at {schema_file}")
        sql = schema_file.read_text(encoding="utf-8")
        with self._lock:
            self._conn.executescript(sql)
        logger.info(f"[DB] Initialized schema at {self.path}")

    # ------------------------------------------------------------------
    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def executemany(self, sql: str, seq_of_params) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.executemany(sql, seq_of_params)

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            rows = cur.fetchall()
        return [dict(r) for r in rows]

    def query_one(self, sql: str, params: tuple | list = ()) -> dict | None:
        with self._lock:
            cur = self._conn.execute(sql, params)
            row = cur.fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    def transaction(self):
        """Context manager for a transaction block."""
        return _Transaction(self)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class _Transaction:
    def __init__(self, db: Database):
        self.db = db

    def __enter__(self):
        self.db._conn.execute("BEGIN")
        return self.db

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.db._conn.execute("COMMIT")
        else:
            self.db._conn.execute("ROLLBACK")