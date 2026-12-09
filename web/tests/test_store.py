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
