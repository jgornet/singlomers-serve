"""Tests for RunQueue states, claim/cancel races, recover(), stop(), and /api/runs (T7, T8)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from singlomers_web.app import create_app
from singlomers_web.runs import validate_arguments
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake


def test_validate_arguments() -> None:
    assert validate_arguments("embedding", {"radius": 20, "knn": "", "with_centre_cells": True}) == {
        "radius": "20.0",
        "with_centre_cells": "true",
    }
    with pytest.raises(ValueError, match="unknown arguments"):
        validate_arguments("simulation", {"with_centre_cells": True})
    with pytest.raises(ValueError, match="bad argument radius"):
        validate_arguments("embedding", {"radius": -1})
    with pytest.raises(ValueError, match="bad argument knn"):
        validate_arguments("embedding", {"knn": True})


async def test_run_lifecycle_queued_to_deriving_and_validation(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "ok.h5ad")
    bad_h5ad = make_h5ad(tmp_path / "bad.h5ad", with_spatial=False)
    fake = make_fake(key="wk-key", aliases=("cifm-test",), extra_models=("other/m",))
    settings = Settings(data_dir=tmp_path / "data", switchyard_url="https://switchyard.test", key="wk-key")
    app = create_app(settings, transport=httpx.ASGITransport(app=fake))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            cfg = await api.get("/api/config")
            assert cfg.status_code == 200
            assert cfg.json()["tasks"] == ["embedding", "simulation", "classification"]

            s_ok = (
                await api.put(
                    "/api/samples?name=ok.h5ad",
                    content=h5ad.read_bytes(),
                    headers={"Content-Type": "application/x-hdf5"},
                )
            ).json()
            s_bad = (
                await api.put(
                    "/api/samples?name=bad.h5ad",
                    content=bad_h5ad.read_bytes(),
                    headers={"Content-Type": "application/x-hdf5"},
                )
            ).json()

            # Error sample refused
            r_err = await api.post(
                "/api/runs",
                json={"sample_id": s_bad["id"], "model": "cifm-test", "task": "embedding", "input": {}},
            )
            assert r_err.status_code == 400

            # Cross-namespace model refused
            r_ns = await api.post(
                "/api/runs",
                json={"sample_id": s_ok["id"], "model": "other/m", "task": "embedding", "input": {}},
            )
            assert r_ns.status_code == 400

            # Valid run reaches done
            created = await api.post(
                "/api/runs",
                json={
                    "sample_id": s_ok["id"],
                    "model": "cifm-test",
                    "task": "embedding",
                    "arguments": {"radius": 20, "min_cells_per_sample": 1},
                    "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
                },
            )
            assert created.status_code == 201
            rid = created.json()["id"]

            for _ in range(120):
                cur = (await api.get(f"/api/runs/{rid}")).json()
                if cur["state"] == "done":
                    break
                await asyncio.sleep(0.05)
            assert cur["state"] == "done"
            assert cur["cells"] == 24
            assert cur["form"] == "body"
            # T5: the body goes after send(), and derive() reads the X.csc of the sample (no copy for the run).
            folder = settings.data_dir / "runs" / str(rid)
            assert not (folder / "request.h5ad").exists()
            assert not (folder / "columns" / "X.csc").exists()
            gene = await api.get(f"/api/runs/{rid}/columns/gene:ENSG00000000001")
            assert gene.status_code == 200 and len(gene.content) == 24 * 4
            agent = await api.get(f"/api/runs/{rid}/agent")
            assert agent.status_code == 200, agent.text


async def test_cancel_claim_race_recover_and_stop(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "ok.h5ad")
    data = tmp_path / "data"
    fake = make_fake(key="wk-key", aliases=("cifm-test",))
    settings = Settings(data_dir=data, switchyard_url="https://switchyard.test", key="wk-key")

    # 1. Cancel vs claim race on Store
    store = Store(tmp_path / "race.db")
    store.run(
        "INSERT INTO samples (id, name, source, conversion, bytes, cells, genes, summary, created_at) "
        "VALUES ('s1', 'ok.h5ad', 'h5ad', NULL, 100, 24, 8, '{}', '2026-12-09T00:00:00+00:00')"
    )
    r_id = store.run(
        "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
        "VALUES ('s1', 'cifm-test', 'embedding', '{}', '{}', 'queued', '2026-12-09T00:00:00+00:00')"
    )
    assert store.cancel_queued(r_id) is True
    assert store.claim(r_id, 1) is False  # cancel won
    store.close()

    # 2. Seed sample + runs in states running (attempts=1), running (attempts=2), and waiting (attempts=1), then recover
    app = create_app(settings, transport=httpx.ASGITransport(app=fake))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            s_ok = (
                await api.put(
                    "/api/samples?name=ok.h5ad",
                    content=h5ad.read_bytes(),
                    headers={"Content-Type": "application/x-hdf5"},
                )
            ).json()
            sid = s_ok["id"]

        # Cancel a waiting run cleanly via /cancel
        fake.state.script = [(503, {"retry-after": "30"})]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            created = await api.post(
                "/api/runs",
                json={
                    "sample_id": sid,
                    "model": "cifm-test",
                    "task": "embedding",
                    "arguments": {"radius": 20, "min_cells_per_sample": 1},
                    "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
                },
            )
            wid = created.json()["id"]
            for _ in range(50):
                if (await api.get(f"/api/runs/{wid}")).json()["state"] == "waiting":
                    break
                await asyncio.sleep(0.05)
            cancel_resp = await api.post(f"/api/runs/{wid}/cancel", headers={"X-Singlomers-Web": "1"})
            assert cancel_resp.status_code == 200
            for _ in range(50):
                if (await api.get(f"/api/runs/{wid}")).json()["state"] == "cancelled":
                    break
                await asyncio.sleep(0.05)
            assert (await api.get(f"/api/runs/{wid}")).json()["state"] == "cancelled"

        # Now start a run that stays waiting while app stops -> stop() must NOT mark it cancelled
        fake.state.script = [(503, {"retry-after": "30"})]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            created2 = await api.post(
                "/api/runs",
                json={
                    "sample_id": sid,
                    "model": "cifm-test",
                    "task": "embedding",
                    "arguments": {"radius": 20, "min_cells_per_sample": 1},
                    "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
                },
            )
            stop_id = created2.json()["id"]
            for _ in range(50):
                if (await api.get(f"/api/runs/{stop_id}")).json()["state"] == "waiting":
                    break
                await asyncio.sleep(0.05)

    # After lifespan exit (stop()), run `stop_id` is still `waiting` with attempts=1, NOT cancelled.
    db = Store(data / "web.db")
    row = db.one("SELECT state, attempts FROM runs WHERE id = ?", stop_id)
    assert row is not None and row["state"] == "waiting" and row["attempts"] == 1
    # Also insert a run with attempts=2 in `running` -> recover() must fail it
    fail_id = db.run(
        "INSERT INTO runs (sample_id, model, task, arguments, input, state, attempts, created_at) "
        "VALUES (?, 'cifm-test', 'embedding', '{}', "
        '\'{"coordinates_key": "spatial", "gene_key": "index", "normalize": false}\', '
        "'running', 2, '2026-12-09T00:00:00+00:00')",
        sid,
    )
    db.close()

    # Restart app -> recover() re-queues stop_id (attempts becomes 2 and reaches deriving) and fails fail_id
    fake2 = make_fake(key="wk-key", aliases=("cifm-test",))
    app2 = create_app(settings, transport=httpx.ASGITransport(app=fake2))
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://127.0.0.1") as api:
            failed = (await api.get(f"/api/runs/{fail_id}")).json()
            assert failed["state"] == "failed"
            assert "stopped 2 times" in failed["error"]

            for _ in range(120):
                recovered = (await api.get(f"/api/runs/{stop_id}")).json()
                if recovered["state"] == "done":
                    break
                await asyncio.sleep(0.05)
            assert recovered["state"] == "done"
            assert recovered["attempts"] == 2
