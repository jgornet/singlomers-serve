"""SQLite store for samples and runs."""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

END_STATES = ("done", "failed", "cancelled")
SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, conversion TEXT,
  bytes INTEGER NOT NULL, cells INTEGER NOT NULL, genes INTEGER NOT NULL,
  summary TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL REFERENCES samples(id),
  model TEXT NOT NULL, task TEXT NOT NULL, arguments TEXT NOT NULL, input TEXT NOT NULL,
  form TEXT, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, status INTEGER, error TEXT,
  cells INTEGER, request_bytes INTEGER, output_bytes INTEGER, object_prefix TEXT,
  wait_seconds REAL NOT NULL DEFAULT 0, request_seconds REAL, derive_seconds REAL,
  created_at TEXT NOT NULL, finished_at TEXT);
CREATE INDEX IF NOT EXISTS runs_by_model ON runs(model, state, id);
CREATE TABLE IF NOT EXISTS datasets (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, s3_uri TEXT NOT NULL, nfs_path TEXT NOT NULL,
  has_manifest INTEGER NOT NULL DEFAULT 0, has_weights INTEGER NOT NULL DEFAULT 0,
  state TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS classifiers (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, job_id INTEGER,
  base_model TEXT, hidden_size INTEGER NOT NULL, classes TEXT NOT NULL,
  s3_uri TEXT NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS training_jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, recipe TEXT NOT NULL,
  base_model TEXT NOT NULL, base_image TEXT NOT NULL, dataset_id TEXT REFERENCES datasets(id),
  sample_ids TEXT NOT NULL, hyperparams TEXT NOT NULL, state TEXT NOT NULL,
  scavenger_name TEXT, s3_prefix TEXT NOT NULL, model_uri TEXT, model_sha256 TEXT,
  deployed_model TEXT, preemptions INTEGER NOT NULL DEFAULT 0,
  recoveries INTEGER NOT NULL DEFAULT 0, progress TEXT, metrics TEXT, error TEXT,
  created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);
"""


class Store:
    """The rows of the samples and the runs. The event loop and the worker threads share 1 connection."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        os.chmod(path, 0o600)
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(SCHEMA)
            # Columns added after the first release. Each ALTER runs 1 time, on a store that does not have it.
            migrations = [
                ("runs", "classifier_id", "TEXT REFERENCES classifiers(id)"),
                ("samples", "parent_sample_id", "TEXT REFERENCES samples(id)"),
                ("samples", "preprocessing", "TEXT"),
                ("runs", "sanity_report", "TEXT"),
                ("training_jobs", "sanity_report", "TEXT"),
            ]
            for table, column, spec in migrations:
                existing = {row["name"] for row in self.db.execute(f"PRAGMA table_info({table})").fetchall()}
                if column not in existing:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {spec}")

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def one(self, sql: str, *values) -> dict | None:
        with self.lock:
            row = self.db.execute(sql, values).fetchone()
        return dict(row) if row else None

    def all(self, sql: str, *values) -> list[dict]:
        with self.lock:
            return [dict(row) for row in self.db.execute(sql, values).fetchall()]

    def run(self, sql: str, *values) -> int:
        with self.lock:
            return int(self.db.execute(sql, values).lastrowid or 0)

    def next_run(self, model: str) -> dict | None:
        """The oldest queued run of a model."""
        return self.one("SELECT * FROM runs WHERE model = ? AND state = 'queued' ORDER BY id LIMIT 1", model)

    def set_run(self, run_id: int, **fields) -> None:
        """Write fields of a run. An end state also writes finished_at."""
        if fields.get("state") in END_STATES:
            fields["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        names = ", ".join(f"{name} = ?" for name in fields)  # the names come from this package, never from a request
        self.run(f"UPDATE runs SET {names} WHERE id = ?", *fields.values(), run_id)

    def claim(self, run_id: int, attempts: int) -> bool:
        """Atomically move 1 queued run to running. False when a cancel won first."""
        with self.lock:
            cur = self.db.execute(
                "UPDATE runs SET state = 'running', attempts = ? WHERE id = ? AND state = 'queued'",
                (attempts, run_id),
            )
            return cur.rowcount == 1

    def cancel_queued(self, run_id: int) -> bool:
        """Atomically move 1 queued run to cancelled."""
        finished = datetime.now(UTC).isoformat(timespec="seconds")
        with self.lock:
            cur = self.db.execute(
                "UPDATE runs SET state = 'cancelled', finished_at = ? WHERE id = ? AND state = 'queued'",
                (finished, run_id),
            )
            return cur.rowcount == 1

    def set_training_job(self, job_id: int, **fields) -> None:
        if fields.get("state") in END_STATES and "finished_at" not in fields:
            fields["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        names = ", ".join(f"{name} = ?" for name in fields)
        self.run(f"UPDATE training_jobs SET {names} WHERE id = ?", *fields.values(), job_id)

    def get_training_job(self, job_id: int) -> dict | None:
        return self.one("SELECT * FROM training_jobs WHERE id = ?", job_id)

    def list_training_jobs(self) -> list[dict]:
        return self.all("SELECT * FROM training_jobs ORDER BY id DESC")

    def upsert_dataset(self, **fields) -> None:
        cols = ", ".join(fields.keys())
        marks = ", ".join("?" for _ in fields)
        updates = ", ".join(f"{k} = excluded.{k}" for k in fields if k != "id")
        self.run(
            f"INSERT INTO datasets ({cols}) VALUES ({marks}) ON CONFLICT(id) DO UPDATE SET {updates}",
            *fields.values(),
        )

    def get_dataset(self, dataset_id: str) -> dict | None:
        return self.one("SELECT * FROM datasets WHERE id = ?", dataset_id)

    def list_datasets(self) -> list[dict]:
        return self.all("SELECT * FROM datasets ORDER BY created_at DESC")

    def upsert_classifier(self, **fields) -> None:
        cols = ", ".join(fields.keys())
        marks = ", ".join("?" for _ in fields)
        updates = ", ".join(f"{k} = excluded.{k}" for k in fields if k != "id")
        self.run(
            f"INSERT INTO classifiers ({cols}) VALUES ({marks}) ON CONFLICT(id) DO UPDATE SET {updates}",
            *fields.values(),
        )

    def get_classifier(self, classifier_id: str) -> dict | None:
        return self.one("SELECT * FROM classifiers WHERE id = ?", classifier_id)

    def list_classifiers(self) -> list[dict]:
        return self.all("SELECT * FROM classifiers ORDER BY created_at DESC")
