"""Tests for Store, permissions, deduplication, and data-dir limits (T26)."""

from __future__ import annotations

from pathlib import Path

import httpx

from singlomers_web.app import create_app
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from tests.conftest import make_h5ad


def test_store_permissions_and_run_helpers(tmp_path: Path) -> None:
    db_path = tmp_path / "web.db"
    store = Store(db_path)
    try:
        assert (db_path.stat().st_mode & 0o777) == 0o600
        store.run(
            "INSERT INTO samples (id, name, source, conversion, bytes, cells, genes, summary, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            "abc123",
            "a.h5ad",
            "h5ad",
            None,
            100,
            10,
            5,
            "{}",
            "2026-12-09T00:00:00+00:00",
        )
        run_id = store.run(
            "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            "abc123",
            "m1",
            "embedding",
            "{}",
            "{}",
            "queued",
            "2026-12-09T00:00:00+00:00",
        )
        assert store.next_run("m1")["id"] == run_id
        store.set_run(run_id, state="done", cells=10)
        row = store.one("SELECT * FROM runs WHERE id = ?", run_id)
        assert row is not None
        assert row["state"] == "done"
        assert row["finished_at"] is not None
        assert store.next_run("m1") is None
    finally:
        store.close()


async def test_dedup_modes_and_507_limit(tmp_path: Path) -> None:
    h5ad_path = make_h5ad(tmp_path / "a.h5ad")
    payload = h5ad_path.read_bytes()
    data = tmp_path / "data"
    app = create_app(Settings(data_dir=data, max_data_bytes=10 * 1024 * 1024))
    async with app.router.lifespan_context(app):
        assert (data.stat().st_mode & 0o777) == 0o700
        assert ((data / "web.db").stat().st_mode & 0o777) == 0o600
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            r1 = await client.put(
                "/api/samples?name=a.h5ad",
                content=payload,
                headers={"Content-Type": "application/x-hdf5"},
            )
            assert r1.status_code == 200
            r2 = await client.put(
                "/api/samples?name=b.h5ad",
                content=payload,
                headers={"Content-Type": "application/x-hdf5"},
            )
            assert r2.status_code == 200
            assert r1.json()["id"] == r2.json()["id"]
            stored = data / "samples" / r1.json()["id"] / "sample.h5ad"
            assert (stored.stat().st_mode & 0o777) == 0o600
            listed = await client.get("/api/samples")
            assert len(listed.json()) == 1

    # Limit exceeded -> 507
    full_app = create_app(Settings(data_dir=data, max_data_bytes=1))
    async with full_app.router.lifespan_context(full_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=full_app), base_url="http://127.0.0.1"
        ) as client:
            r = await client.put(
                "/api/samples?name=c.h5ad",
                content=payload,
                headers={"Content-Type": "application/x-hdf5"},
            )
            assert r.status_code == 507
            assert "limit" in r.json()["error"]


def _user(store: Store, name: str) -> int:
    return int(
        store.upsert_user(provider="github", subject=name, login=name, email=None, name=name, avatar_url=None)["id"]
    )


def _single(store: Store, user: int | None, model: str = "m1") -> int:
    run_id = store.run(
        "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at, created_by_user_id) "
        "VALUES ('s1', ?, 'embedding', '{}', '{}', 'queued', '2026-12-17T00:00:00+00:00', ?)",
        model,
        user,
    )
    store.join_ring(user or 0, model)  # what POST /api/runs does after its INSERT
    return run_id


def _batch(store: Store, user: int | None, members: int, model: str = "m1") -> int:
    batch = {"name": "b", "model": model, "task": "embedding", "arguments": {}, "input_policy": {}}
    member = {"sample_id": "s1", "arguments": {}, "input": {}, "sanity_report": {"passed": True, "checks": []}}
    return store.create_batch({**batch, "created_by_user_id": user}, [member] * members)


def _drain(store: Store, model: str = "m1") -> list[int]:
    """The order of next_run(): each run is claimed, as run_one() does."""
    order = []
    while (run := store.next_run(model)) is not None:
        assert store.claim(run["id"], 1)
        order.append(run["id"])
    return order


def _expected(ahead: dict[int, int]) -> list[int]:
    return [rid for rid, _ in sorted(ahead.items(), key=lambda item: item[1])]


def _members(store: Store, batch_id: int) -> list[int]:
    return [r["id"] for r in store.all("SELECT id FROM runs WHERE batch_id = ? ORDER BY batch_order", batch_id)]


def test_two_level_round_robin_and_runs_ahead(tmp_path: Path) -> None:
    """T23: users take turns, then the submissions of a user; a batch keeps batch_order and goes to the tail."""
    db = tmp_path / "web.db"
    store = Store(db)
    try:
        store.run(
            "INSERT INTO samples (id, name, source, bytes, cells, genes, summary, created_at) "
            "VALUES ('s1', 'a.h5ad', 'h5ad', 1, 1, 1, '{}', '2026-12-17T00:00:00+00:00')"
        )
        alice, bob = _user(store, "alice"), _user(store, "bob")
        batch = _batch(store, alice, 3)
        assert store.one("SELECT turn FROM batches WHERE id = ?", batch)["turn"] > 0
        rows = store.all("SELECT batch_id, batch_order, turn FROM runs ORDER BY id")
        assert [(r["batch_id"], r["batch_order"], r["turn"]) for r in rows] == [(batch, i, None) for i in range(3)]
        singles = [_single(store, alice) for _ in range(64)]
        bob_run = _single(store, bob)
        ahead = store.runs_ahead_map("m1")
        assert ahead[bob_run] == 1  # 1 run of alice, then bob, also with 64 queued single runs of alice
        members = _members(store, batch)
        assert ahead[members[0]] == 0
        assert ahead[members[1]] > ahead[bob_run]
        store.close()
        store = Store(db)  # a restart keeps the turn keys and the place of each run
        assert store.runs_ahead_map("m1") == ahead
        order = _drain(store)
        assert order == _expected(ahead)
        assert order[:2] == [members[0], bob_run]
        assert [i for i in order if i in members] == members  # batch_order ASC
        assert set(order) == {*members, *singles, bob_run}
        assert store.runs_ahead_map("m1") == {}

        # A batch of bob and single runs of alice alternate between the 2 users.
        b2 = _batch(store, bob, 3)
        a_runs = [_single(store, alice) for _ in range(3)]
        ahead = store.runs_ahead_map("m1")
        order = _drain(store)
        assert order == _expected(ahead)
        owners = ["b" if i in _members(store, b2) else "a" for i in order]
        assert owners in (["b", "a", "b", "a", "b", "a"], ["a", "b", "a", "b", "a", "b"])
        assert [i for i in order if i in a_runs] == a_runs

        # 2 batches of 1 user take turns, and a new batch goes to the tail of the ring of its user.
        first, second = _batch(store, alice, 2), _batch(store, alice, 2)
        ahead = store.runs_ahead_map("m1")
        order = _drain(store)
        assert order == _expected(ahead)
        f, s = _members(store, first), _members(store, second)
        assert order == [f[0], s[0], f[1], s[1]]

        # A retried batch (its runs queued again with a new turn key) goes to the tail.
        store.run("UPDATE runs SET state = 'queued' WHERE id = ?", f[1])
        third = _batch(store, alice, 1)
        store.set_batch(first, turn=store.take_turn())
        assert _drain(store) == [_members(store, third)[0], f[1]]

        counts = {u["login"]: u["batches_count"] for u in store.list_users()}
        assert counts == {"alice": 4, "bob": 1}
    finally:
        store.close()


def test_store_migration_adds_batch_columns(tmp_path: Path) -> None:
    """T23: an old store gets batches, queue_users, counters and runs.{batch_id,batch_order,turn}."""
    import sqlite3

    db = tmp_path / "old.db"
    old = sqlite3.connect(db)
    old.executescript(
        "CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL, model TEXT NOT NULL, "
        "task TEXT NOT NULL, arguments TEXT NOT NULL, input TEXT NOT NULL, form TEXT, state TEXT NOT NULL, "
        "attempts INTEGER NOT NULL DEFAULT 0, status INTEGER, error TEXT, cells INTEGER, request_bytes INTEGER, "
        "output_bytes INTEGER, object_prefix TEXT, wait_seconds REAL NOT NULL DEFAULT 0, request_seconds REAL, "
        "derive_seconds REAL, created_at TEXT NOT NULL, finished_at TEXT);"
    )
    for _ in range(5):
        old.execute(
            "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
            "VALUES ('s1', 'm1', 'embedding', '{}', '{}', 'queued', 'now')"
        )
    old.commit()
    old.close()
    store = Store(db)
    try:
        columns = {r["name"] for r in store.all("PRAGMA table_info(runs)")}
        assert {"batch_id", "batch_order", "turn"} <= columns
        assert store.one("SELECT value FROM counters WHERE name = 'turn'")["value"] == 5
        assert store.take_turn() == 6
        ahead = store.runs_ahead_map("m1")
        assert _drain(store) == [1, 2, 3, 4, 5] == _expected(ahead)
    finally:
        store.close()
