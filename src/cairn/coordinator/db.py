"""SQLite persistence (stdlib sqlite3). One connection per store, guarded by a lock.

Wei amounts exceed SQLite's 64-bit integers, so they are stored as decimal text.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

MAIN_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY, sponsor TEXT NOT NULL, spec TEXT NOT NULL, status TEXT NOT NULL,
  rounds_completed INTEGER NOT NULL DEFAULT 0, model_version INTEGER NOT NULL DEFAULT 0,
  paid_total TEXT NOT NULL DEFAULT '0', val_loss REAL, val_acc REAL, created_at REAL NOT NULL,
  round_seq INTEGER NOT NULL DEFAULT 0, consecutive_failures INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS nodes(
  address TEXT PRIMARY KEY, device TEXT NOT NULL, agent_version TEXT NOT NULL DEFAULT '',
  registered_at REAL NOT NULL, last_seen REAL NOT NULL, reputation REAL NOT NULL DEFAULT 0.5,
  accepted INTEGER NOT NULL DEFAULT 0, rejected INTEGER NOT NULL DEFAULT 0,
  dropped INTEGER NOT NULL DEFAULT 0, earned_total TEXT NOT NULL DEFAULT '0',
  pledge TEXT NOT NULL DEFAULT '', clean INTEGER NOT NULL DEFAULT 0, banned INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS earnings(
  job_id INTEGER NOT NULL, account TEXT NOT NULL, amount TEXT NOT NULL,
  PRIMARY KEY(job_id, account));
CREATE TABLE IF NOT EXISTS roots(
  job_id INTEGER NOT NULL, root TEXT NOT NULL, cumulative_total TEXT NOT NULL,
  rounds_completed INTEGER NOT NULL, earnings TEXT NOT NULL, status TEXT NOT NULL,
  created_at REAL NOT NULL, tx TEXT, history_len INTEGER NOT NULL DEFAULT 0,
  finished INTEGER NOT NULL DEFAULT 0, corrections INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(job_id, root));
CREATE TABLE IF NOT EXISTS corrections(
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL, round_id TEXT NOT NULL,
  node TEXT NOT NULL, complaint TEXT NOT NULL, UNIQUE(round_id, node));
CREATE TABLE IF NOT EXISTS witness_sigs(
  kind TEXT NOT NULL, key TEXT NOT NULL, signer TEXT NOT NULL, signature TEXT NOT NULL,
  PRIMARY KEY(kind, key, signer));
CREATE TABLE IF NOT EXISTS transfer_keys(
  address TEXT PRIMARY KEY, created_at INTEGER NOT NULL, key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS transfers(
  id TEXT PRIMARY KEY, sender TEXT NOT NULL, recipient TEXT NOT NULL, size INTEGER NOT NULL,
  manifest TEXT NOT NULL, ready INTEGER NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS rounds(
  id TEXT PRIMARY KEY, job_id INTEGER NOT NULL, idx INTEGER NOT NULL, phase TEXT NOT NULL,
  participants INTEGER NOT NULL, deadline REAL, groups TEXT NOT NULL DEFAULT '[]',
  val_loss REAL, val_acc REAL, started_at REAL NOT NULL, finished_at REAL,
  deltas INTEGER NOT NULL DEFAULT 0, signal TEXT);
CREATE INDEX IF NOT EXISTS rounds_job ON rounds(job_id, started_at);
CREATE TABLE IF NOT EXISTS slashes(
  evidence TEXT PRIMARY KEY, job_id INTEGER NOT NULL, round_id TEXT NOT NULL, node TEXT NOT NULL,
  amount TEXT NOT NULL, status TEXT NOT NULL, tx TEXT, created_at REAL NOT NULL,
  record TEXT NOT NULL);
"""

NONCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS nonces(
  address TEXT NOT NULL, nonce TEXT NOT NULL, expires INTEGER NOT NULL,
  PRIMARY KEY(address, nonce));
CREATE INDEX IF NOT EXISTS nonces_exp ON nonces(expires);
"""


class Store:
    def __init__(self, path: Path | str, schema: str, synchronous: str = "FULL") -> None:
        self.path = str(path)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute(f"PRAGMA synchronous={synchronous}")
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.executescript(schema)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    def all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, params).fetchall()

    def one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self.lock:
            return self.conn.execute(sql, params).fetchone()

    def run(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self.lock:
            return self.conn.execute(sql, params).rowcount

    def close(self) -> None:
        with self.lock:
            try:
                self.conn.close()
            except sqlite3.Error:  # pragma: no cover
                pass
