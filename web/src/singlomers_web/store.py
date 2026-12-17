"""SQLite store for samples and runs."""

from __future__ import annotations

import json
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
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT NOT NULL, subject TEXT NOT NULL,
  login TEXT NOT NULL, email TEXT, name TEXT NOT NULL, avatar_url TEXT,
  is_admin INTEGER NOT NULL DEFAULT 0, revoked INTEGER NOT NULL DEFAULT 0,
  revoked_reason TEXT, revoked_at TEXT, created_at TEXT NOT NULL, last_seen_at TEXT NOT NULL,
  UNIQUE(provider, subject));
CREATE INDEX IF NOT EXISTS users_by_email ON users(email);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL, expires_at TEXT NOT NULL, last_seen_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS sessions_by_user ON sessions(user_id);
CREATE TABLE IF NOT EXISTS audit_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
  action TEXT NOT NULL, target TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS audit_events_by_user ON audit_events(user_id, id DESC);
CREATE TABLE IF NOT EXISTS batches (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, model TEXT NOT NULL, task TEXT NOT NULL,
  classifier_id TEXT REFERENCES classifiers(id), arguments TEXT NOT NULL, input_policy TEXT NOT NULL,
  state TEXT NOT NULL, total_runs INTEGER NOT NULL, turn INTEGER NOT NULL, error TEXT, derive_seconds REAL,
  created_by_user_id INTEGER REFERENCES users(id), created_at TEXT NOT NULL, finished_at TEXT);
CREATE TABLE IF NOT EXISTS queue_users (
  user_key INTEGER NOT NULL, model TEXT NOT NULL, turn INTEGER NOT NULL, PRIMARY KEY (user_key, model));
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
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
                ("samples", "created_by_user_id", "INTEGER REFERENCES users(id)"),
                ("runs", "created_by_user_id", "INTEGER REFERENCES users(id)"),
                ("classifiers", "created_by_user_id", "INTEGER REFERENCES users(id)"),
                ("training_jobs", "created_by_user_id", "INTEGER REFERENCES users(id)"),
                ("runs", "batch_id", "INTEGER REFERENCES batches(id)"),
                ("runs", "batch_order", "INTEGER"),
                ("runs", "turn", "INTEGER"),  # NULL reads as id: the runs of before this release keep their order
            ]
            for table, column, spec in migrations:
                existing = {row["name"] for row in self.db.execute(f"PRAGMA table_info({table})").fetchall()}
                if column not in existing:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {spec}")
            self.db.execute("CREATE INDEX IF NOT EXISTS runs_by_batch ON runs(batch_id, batch_order)")
            # The first turn key is above each run id, so a NULL turn (= id) of an old run comes first.
            self.db.execute(
                "INSERT OR IGNORE INTO counters (name, value) SELECT 'turn', COALESCE(MAX(id), 0) FROM runs"
            )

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

    def _turn_locked(self) -> int:
        """The next turn key. The caller holds self.lock."""
        return int(
            self.db.execute("UPDATE counters SET value = value + 1 WHERE name = 'turn' RETURNING value").fetchone()[0]
        )

    def take_turn(self) -> int:
        with self.lock:
            return self._turn_locked()

    def _join_ring_locked(self, user_key: int, model: str) -> None:
        """A user with no row for `model` joins the user ring at its tail."""
        self.db.execute(
            "INSERT OR IGNORE INTO queue_users (user_key, model, turn) VALUES (?, ?, ?)",
            (user_key, model, self._turn_locked()),
        )

    def join_ring(self, user_key: int, model: str) -> None:
        with self.lock:
            self._join_ring_locked(user_key, model)

    def create_batch(self, batch: dict, members: list[dict]) -> int:
        """Insert 1 batch in state `queued` and its member runs in 1 transaction. Return the batch id."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                batch_id = self.db.execute(
                    "INSERT INTO batches (name, model, task, classifier_id, arguments, input_policy, state, "
                    "total_runs, turn, created_by_user_id, created_at) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)",
                    (
                        batch["name"],
                        batch["model"],
                        batch["task"],
                        batch.get("classifier_id"),
                        json.dumps(batch["arguments"]),
                        json.dumps(batch["input_policy"]),
                        len(members),
                        self._turn_locked(),
                        batch.get("created_by_user_id"),
                        now,
                    ),
                ).lastrowid
                for order, member in enumerate(members):
                    self.db.execute(
                        "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at, classifier_id, "
                        "sanity_report, created_by_user_id, batch_id, batch_order) "
                        "VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?)",
                        (
                            member["sample_id"],
                            batch["model"],
                            batch["task"],
                            json.dumps(member["arguments"]),
                            json.dumps(member["input"]),
                            now,
                            batch.get("classifier_id"),
                            json.dumps(member["sanity_report"]),
                            batch.get("created_by_user_id"),
                            batch_id,
                            order,
                        ),
                    )
                self._join_ring_locked(int(batch.get("created_by_user_id") or 0), batch["model"])
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
        return int(batch_id)

    def set_batch(self, batch_id: int, **fields) -> None:
        """Write fields of a batch. An end state also writes finished_at."""
        if fields.get("state") in END_STATES:
            fields["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        names = ", ".join(f"{name} = ?" for name in fields)  # the names come from this package
        self.run(f"UPDATE batches SET {names} WHERE id = ?", *fields.values(), batch_id)

    _CANDIDATES = (
        "SELECT r.*, COALESCE(r.created_by_user_id, 0) AS user_key, COALESCE(q.turn, 0) AS user_turn, "
        "CASE WHEN r.batch_id IS NULL THEN COALESCE(r.turn, r.id) ELSE b.turn END AS submission_turn "
        "FROM runs r LEFT JOIN batches b ON b.id = r.batch_id "
        "LEFT JOIN queue_users q ON q.user_key = COALESCE(r.created_by_user_id, 0) AND q.model = r.model "
        "WHERE r.model = ? AND r.state = 'queued'"
    )

    def next_run(self, model: str) -> dict | None:
        """The queued run that the 2 rings give next. It moves the user and the batch to the tails of their rings.

        It does not claim the run: run_one() claims it with claim(), so a cancel that comes first still wins. A user
        turn of 0 belongs to a user with no queue_users row (a run of before this release): it goes first 1 time.
        """
        with self.lock:
            # r.id breaks a tie: a single run reads its id as its turn, and an id can equal a turn key of a batch.
            row = self.db.execute(
                self._CANDIDATES
                + " ORDER BY user_turn, user_key, submission_turn, COALESCE(r.batch_order, 0), r.id LIMIT 1",
                (model,),
            ).fetchone()
            if row is None:
                return None
            run = dict(row)
            self.db.execute(
                "INSERT INTO queue_users (user_key, model, turn) VALUES (?, ?, ?) "
                "ON CONFLICT (user_key, model) DO UPDATE SET turn = excluded.turn",
                (run["user_key"], model, self._turn_locked()),
            )
            if run["batch_id"] is not None:
                self.db.execute("UPDATE batches SET turn = ? WHERE id = ?", (self._turn_locked(), run["batch_id"]))
        for key in ("user_key", "user_turn", "submission_turn"):
            run.pop(key)
        return run

    def runs_ahead_map(self, model: str) -> dict[int, int]:
        """{run id: queued runs of `model` that next_run() gives before it}. Nothing is written."""
        with self.lock:
            rows = [dict(r) for r in self.db.execute(self._CANDIDATES, (model,)).fetchall()]
            counter = int(self.db.execute("SELECT value FROM counters WHERE name = 'turn'").fetchone()[0])
        users: dict[int, int] = {}
        submissions: dict[tuple[int, int], list[dict]] = {}
        sub_turn: dict[tuple[int, int], int] = {}
        for row in rows:
            users[row["user_key"]] = row["user_turn"]
            key = (row["user_key"], row["batch_id"] if row["batch_id"] is not None else -row["id"])
            submissions.setdefault(key, []).append(row)
            sub_turn[key] = row["submission_turn"]
        for members in submissions.values():
            members.sort(key=lambda r: r["batch_order"] or 0)
        out: dict[int, int] = {}
        for position in range(len(rows)):  # bounded: each pass removes 1 run
            user = min(users, key=lambda u: (users[u], u))
            key = min(
                (k for k in submissions if k[0] == user),
                key=lambda k: (sub_turn[k], submissions[k][0]["batch_order"] or 0, submissions[k][0]["id"]),
            )
            run = submissions[key].pop(0)
            out[run["id"]] = position
            counter += 1
            users[user] = counter
            if not submissions[key]:
                del submissions[key]
            elif key[1] > 0:  # a batch moves to the tail of the ring of its user
                counter += 1
                sub_turn[key] = counter
            if not any(k[0] == user for k in submissions):
                del users[user]
        return out

    def set_run(self, run_id: int, **fields) -> None:
        """Write fields of a run. An end state also writes finished_at."""
        if fields.get("state") in END_STATES:
            fields["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        names = ", ".join(f"{name} = ?" for name in fields)  # the names come from this package, never from a request
        self.run(f"UPDATE runs SET {names} WHERE id = ?", *fields.values(), run_id)

    def claim(self, run_id: int, attempts: int) -> bool:
        """Atomically move 1 queued run to running, and its queued batch to running. False when a cancel won."""
        with self.lock:
            cur = self.db.execute(
                "UPDATE runs SET state = 'running', attempts = ? WHERE id = ? AND state = 'queued'",
                (attempts, run_id),
            )
            if cur.rowcount == 1:
                self.db.execute(
                    "UPDATE batches SET state = 'running' WHERE state = 'queued' "
                    "AND id = (SELECT batch_id FROM runs WHERE id = ?)",
                    (run_id,),
                )
            return cur.rowcount == 1

    def cas_batch(self, batch_id: int, old: str, new: str) -> bool:
        """Move a batch from `old` to `new` in 1 statement. False when the batch is not in `old`."""
        with self.lock:
            return (
                self.db.execute(
                    "UPDATE batches SET state = ? WHERE id = ? AND state = ?", (new, batch_id, old)
                ).rowcount
                == 1
            )

    def end_batch(self, batch_id: int, state: str, error: str | None) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        self.run(
            "UPDATE batches SET state = ?, error = ?, finished_at = ? WHERE id = ? AND state IN ('queued', 'running')",
            state,
            error,
            now,
            batch_id,
        )

    def retry_members(self, batch_id: int) -> None:
        """Queue the failed and cancelled member runs again, and put the batch at the tail of its ring."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute(
                    "UPDATE runs SET state = 'queued', error = NULL, status = NULL, finished_at = NULL, "
                    "attempts = 0 WHERE batch_id = ? AND state IN ('failed', 'cancelled')",
                    (batch_id,),
                )
                self.db.execute(
                    "UPDATE batches SET state = 'running', error = NULL, finished_at = NULL, turn = ? WHERE id = ?",
                    (self._turn_locked(), batch_id),
                )
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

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

    def upsert_user(
        self,
        *,
        provider: str,
        subject: str,
        login: str,
        email: str | None,
        name: str,
        avatar_url: str | None,
        is_admin: bool = False,
    ) -> dict:
        norm_email = email.strip().lower() if email and email.strip() else None
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.lock:
            existing = self.db.execute(
                "SELECT * FROM users WHERE provider = ? AND subject = ?",
                (provider, subject),
            ).fetchone()
            sibling_revoked = None
            if norm_email:
                sibling_revoked = self.db.execute(
                    "SELECT revoked_reason, revoked_at FROM users WHERE LOWER(email) = ? AND revoked = 1 LIMIT 1",
                    (norm_email,),
                ).fetchone()
            if existing is None:
                revoked = 1 if sibling_revoked is not None else 0
                revoked_reason = sibling_revoked["revoked_reason"] if sibling_revoked else None
                revoked_at = sibling_revoked["revoked_at"] if sibling_revoked else None
                self.db.execute(
                    "INSERT INTO users (provider, subject, login, email, name, avatar_url, is_admin, revoked, "
                    "revoked_reason, revoked_at, created_at, last_seen_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        provider,
                        subject,
                        login,
                        norm_email,
                        name,
                        avatar_url,
                        1 if is_admin else 0,
                        revoked,
                        revoked_reason,
                        revoked_at,
                        now,
                        now,
                    ),
                )
            else:
                revoked = int(existing["revoked"])
                revoked_reason = existing["revoked_reason"]
                revoked_at = existing["revoked_at"]
                if not revoked and sibling_revoked is not None:
                    revoked = 1
                    revoked_reason = sibling_revoked["revoked_reason"]
                    revoked_at = sibling_revoked["revoked_at"]
                admin_val = 1 if (existing["is_admin"] or is_admin) else 0
                self.db.execute(
                    "UPDATE users SET login = ?, email = COALESCE(?, email), name = ?, avatar_url = ?, "
                    "is_admin = ?, revoked = ?, revoked_reason = ?, revoked_at = ?, last_seen_at = ? "
                    "WHERE id = ?",
                    (
                        login,
                        norm_email,
                        name,
                        avatar_url,
                        admin_val,
                        revoked,
                        revoked_reason,
                        revoked_at,
                        now,
                        existing["id"],
                    ),
                )
            row = self.db.execute(
                "SELECT * FROM users WHERE provider = ? AND subject = ?",
                (provider, subject),
            ).fetchone()
            assert row is not None
            return dict(row)

    def create_session(self, session_hash: str, user_id: int, ttl_seconds: int = 7 * 86400) -> None:
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat(timespec="seconds")
        expires = datetime.fromtimestamp(now_dt.timestamp() + ttl_seconds, tz=UTC).isoformat(timespec="seconds")
        with self.lock:
            self.db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            self.db.execute(
                "INSERT OR REPLACE INTO sessions (id, user_id, created_at, expires_at, last_seen_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_hash, user_id, now, expires, now),
            )

    def get_session_user(self, session_hash: str) -> dict | None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.lock:
            row = self.db.execute(
                "SELECT u.*, s.last_seen_at AS session_seen_at FROM sessions s "
                "JOIN users u ON u.id = s.user_id WHERE s.id = ? AND s.expires_at > ?",
                (session_hash, now),
            ).fetchone()
            if row is None:
                return None
            out = dict(row)
            seen = out.pop("session_seen_at", "") or ""
            # Update last_seen_at at most once per minute so 2 s active-run polling avoids extra writes.
            if not out["revoked"] and seen[:16] != now[:16]:
                self.db.execute("UPDATE sessions SET last_seen_at = ? WHERE id = ?", (now, session_hash))
                self.db.execute("UPDATE users SET last_seen_at = ? WHERE id = ?", (now, out["id"]))
                out["last_seen_at"] = now
            return out

    def delete_session(self, session_hash: str) -> None:
        self.run("DELETE FROM sessions WHERE id = ?", session_hash)

    def set_user_revoked(self, user_id: int, revoked: bool, reason: str | None = None) -> dict | None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        clean_reason = (reason or "").strip() or None
        with self.lock:
            target = self.db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if target is None:
                return None
            ids = [int(target["id"])]
            if target["email"]:
                siblings = self.db.execute(
                    "SELECT id FROM users WHERE LOWER(email) = LOWER(?)",
                    (target["email"],),
                ).fetchall()
                ids = sorted({int(target["id"]), *(int(r["id"]) for r in siblings)})
            marks = ", ".join("?" for _ in ids)
            if revoked:
                self.db.execute(
                    f"UPDATE users SET revoked = 1, revoked_reason = ?, revoked_at = ? WHERE id IN ({marks})",
                    (clean_reason, now, *ids),
                )
                self.db.execute(f"DELETE FROM sessions WHERE user_id IN ({marks})", tuple(ids))
            else:
                self.db.execute(
                    f"UPDATE users SET revoked = 0, revoked_reason = NULL, revoked_at = NULL WHERE id IN ({marks})",
                    tuple(ids),
                )
            updated = self.db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            assert updated is not None
            return dict(updated)

    def set_user_admin(self, user_id: int, is_admin: bool) -> dict | None:
        with self.lock:
            cur = self.db.execute("UPDATE users SET is_admin = ? WHERE id = ?", (1 if is_admin else 0, user_id))
            if cur.rowcount == 0:
                return None
            row = self.db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def find_user(self, target: str) -> dict | None:
        key = target.strip()
        if not key:
            return None
        if key.isdigit():
            row = self.one("SELECT * FROM users WHERE id = ?", int(key))
            if row is not None:
                return row
        if ":" in key:
            provider, _, rest = key.partition(":")
            row = self.one(
                "SELECT * FROM users WHERE LOWER(provider) = LOWER(?) AND (LOWER(login) = LOWER(?) OR subject = ?)",
                provider,
                rest,
                rest,
            )
            if row is not None:
                return row
        return self.one(
            "SELECT * FROM users WHERE LOWER(email) = LOWER(?) OR LOWER(login) = LOWER(?) ORDER BY id DESC LIMIT 1",
            key,
            key,
        )

    def list_users(self) -> list[dict]:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        return self.all(
            """
            SELECT
              u.*,
              (SELECT COUNT(*) FROM samples s WHERE s.created_by_user_id = u.id) AS samples_count,
              (SELECT COUNT(*) FROM runs r WHERE r.created_by_user_id = u.id) AS runs_count,
              (SELECT COUNT(*) FROM batches b WHERE b.created_by_user_id = u.id) AS batches_count,
              (SELECT COUNT(*) FROM training_jobs t WHERE t.created_by_user_id = u.id) AS training_jobs_count,
              (SELECT COUNT(*) FROM sessions sess WHERE sess.user_id = u.id AND sess.expires_at > ?) AS active_sessions,
              (SELECT a.action || ' ' || a.target FROM audit_events a
               WHERE a.user_id = u.id ORDER BY a.id DESC LIMIT 1) AS last_action
            FROM users u
            ORDER BY u.last_seen_at DESC, u.id DESC
            """,
            now,
        )

    def get_user(self, user_id: int) -> dict | None:
        return self.one("SELECT * FROM users WHERE id = ?", user_id)

    def record_action(self, user_id: int | None, action: str, target: str) -> None:
        if user_id is None:
            return
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.lock:
            self.db.execute(
                "INSERT INTO audit_events (user_id, action, target, created_at) VALUES (?, ?, ?, ?)",
                (user_id, action, target, now),
            )
            self.db.execute(
                "DELETE FROM audit_events WHERE id <= (SELECT COALESCE(MAX(id), 0) - 1000 FROM audit_events)"
            )
