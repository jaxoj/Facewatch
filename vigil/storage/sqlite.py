"""SQLite watchlist persistence."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from vigil.domain import (
    EMBEDDING_DIM,
    SCHEMA_VERSION,
    VOICE_EMBEDDING_DIM,
    VoiceWatchlistEntry,
    WatchlistEntry,
)

log = logging.getLogger(__name__)


class SQLiteWatchlistRepository:
    def __init__(self, path: str):
        self._path = path
        self._memory_conn: sqlite3.Connection | None = None
        self._memory_lock = threading.RLock()
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_conn = sqlite3.connect(path, check_same_thread=False)
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS watchlist (
                       id TEXT PRIMARY KEY, name TEXT NOT NULL,
                       embedding BLOB NOT NULL, meta TEXT NOT NULL DEFAULT '{}',
                       created_at REAL NOT NULL)""")
            cols = {row[1] for row in c.execute("PRAGMA table_info(watchlist)")}
            if "model" not in cols:
                c.execute(
                    "ALTER TABLE watchlist ADD COLUMN model TEXT NOT NULL DEFAULT ''"
                )
            if "schema_version" not in cols:
                c.execute(
                    "ALTER TABLE watchlist ADD COLUMN schema_version INTEGER NOT NULL DEFAULT 0"
                )
            if self._memory_conn is None:
                c.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def _conn(self):
        if self._memory_conn is not None:
            with self._memory_lock:
                with self._memory_conn:
                    yield self._memory_conn
            return

        conn = sqlite3.connect(self._path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _validate(self, entry: WatchlistEntry) -> bytes:
        emb = np.asarray(entry.embedding, np.float32)
        if emb.shape != (EMBEDDING_DIM,):
            raise ValueError(
                f"Embedding must have shape ({EMBEDDING_DIM},); got {emb.shape}"
            )
        if not np.all(np.isfinite(emb)):
            raise ValueError("Embedding contains non-finite values")
        norm = float(np.linalg.norm(emb))
        if norm < 1e-6:
            raise ValueError("Embedding has zero norm")
        if not (0.99 <= norm <= 1.01):
            log.warning("Embedding norm %.3f is not close to 1", norm)
        return emb.tobytes()

    def add(self, entry: WatchlistEntry, force: bool = False) -> None:
        emb_bytes = self._validate(entry)
        sql = (
            "INSERT OR REPLACE INTO watchlist "
            "(id, name, embedding, meta, created_at, model, schema_version) "
            "VALUES (?,?,?,?,?,?,?)"
            if force
            else "INSERT INTO watchlist "
            "(id, name, embedding, meta, created_at, model, schema_version) "
            "VALUES (?,?,?,?,?,?,?)"
        )
        with self._conn() as c:
            c.execute(
                sql,
                (
                    entry.id,
                    entry.name,
                    emb_bytes,
                    json.dumps(entry.meta),
                    time.time(),
                    entry.model,
                    entry.schema_version or SCHEMA_VERSION,
                ),
            )

    def has(self, entry_id: str) -> bool:
        with self._conn() as c:
            return (
                c.execute("SELECT 1 FROM watchlist WHERE id=?", (entry_id,)).fetchone()
                is not None
            )

    def remove(self, entry_id: str) -> bool:
        with self._conn() as c:
            return (
                c.execute("DELETE FROM watchlist WHERE id=?", (entry_id,)).rowcount > 0
            )

    def list_all(self) -> list[WatchlistEntry]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, name, embedding, meta, model, schema_version FROM watchlist ORDER BY id"
            ).fetchall()
        entries: list[WatchlistEntry] = []
        for row in rows:
            i, n, e, m, model, sv = row
            try:
                emb = np.frombuffer(e, dtype=np.float32).copy()
                if emb.shape != (EMBEDDING_DIM,):
                    log.error("Skipping %s: bad embedding shape %s", i, emb.shape)
                    continue
                entries.append(
                    WatchlistEntry(i, n, emb, json.loads(m), model or "", int(sv or 0))
                )
            except Exception:
                log.exception("Skipping unreadable watchlist row %r", i)
        return entries


class SQLiteVoiceRepository:
    """SQLite persistence for 192-dimensional voice embeddings."""

    def __init__(self, path: str):
        self._path = path
        self._memory_conn: sqlite3.Connection | None = None
        self._memory_lock = threading.RLock()
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_conn = sqlite3.connect(path, check_same_thread=False)
        with self._conn() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS voice_watchlist (
                id TEXT PRIMARY KEY, name TEXT NOT NULL,
                embedding BLOB NOT NULL, meta TEXT NOT NULL DEFAULT '{}',
                model TEXT NOT NULL DEFAULT '',
                schema_version INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL)"""
            )

    @contextmanager
    def _conn(self):
        if self._memory_conn is not None:
            with self._memory_lock, self._memory_conn:
                yield self._memory_conn
            return
        conn = sqlite3.connect(self._path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _validate(self, entry: VoiceWatchlistEntry) -> bytes:
        embedding = np.asarray(entry.embedding, np.float32)
        if embedding.shape != (VOICE_EMBEDDING_DIM,):
            raise ValueError(
                f"Voice embedding shape must be ({VOICE_EMBEDDING_DIM},)"
            )
        if not np.all(np.isfinite(embedding)):
            raise ValueError("Voice embedding contains non-finite values")
        norm = float(np.linalg.norm(embedding))
        if norm < 1e-6:
            raise ValueError("Voice embedding has zero norm")
        return embedding.tobytes()

    def add(self, entry: VoiceWatchlistEntry, force: bool = False) -> None:
        embedding = self._validate(entry)
        verb = "INSERT OR REPLACE" if force else "INSERT"
        with self._conn() as conn:
            conn.execute(
                f"""{verb} INTO voice_watchlist
                (id, name, embedding, meta, model, schema_version, created_at)
                VALUES (?,?,?,?,?,?,?)""",
                (
                    entry.id,
                    entry.name,
                    embedding,
                    json.dumps(entry.meta),
                    entry.model,
                    entry.schema_version or SCHEMA_VERSION,
                    time.time(),
                ),
            )

    def has(self, entry_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM voice_watchlist WHERE id=?", (entry_id,)
            ).fetchone()
        return row is not None

    def remove(self, entry_id: str) -> bool:
        with self._conn() as conn:
            return (
                conn.execute(
                    "DELETE FROM voice_watchlist WHERE id=?", (entry_id,)
                ).rowcount
                > 0
            )

    def list_all(self) -> list[VoiceWatchlistEntry]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT id, name, embedding, meta, model, schema_version
                FROM voice_watchlist ORDER BY id"""
            ).fetchall()
        entries: list[VoiceWatchlistEntry] = []
        for entry_id, name, blob, meta, model, schema_version in rows:
            try:
                embedding = np.frombuffer(blob, dtype=np.float32).copy()
                if embedding.shape != (VOICE_EMBEDDING_DIM,):
                    log.warning("Skipping corrupt voice row %s", entry_id)
                    continue
                if not np.all(np.isfinite(embedding)):
                    log.warning("Skipping corrupt voice row %s", entry_id)
                    continue
                entries.append(
                    VoiceWatchlistEntry(
                        entry_id,
                        name,
                        embedding,
                        json.loads(meta),
                        model or "",
                        int(schema_version or 0),
                    )
                )
            except Exception:
                log.exception("Skipping unreadable voice row %r", entry_id)
        return entries
