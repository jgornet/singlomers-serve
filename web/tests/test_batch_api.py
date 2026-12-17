"""The /api/batches routes, the exports, and the guards of a batch (T3, T4, T6, T12, T13, T26, T28, T29)."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import anndata
import httpx
import numpy as np
import pytest

from singlomers_web import app as app_module
from singlomers_web.app import create_app
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake
from tests.test_batch_queue import FailCalls

HOST = "singlomers.com"
MCP_KEY = "k" * 40
MODEL = "cifm-test"
H5AD = {"content-type": "application/x-hdf5"}


@contextlib.asynccontextmanager
async def api_for(tmp_path: Path, *, fail: tuple[int, ...] = (), **settings):
    """An app with a signed-in user (a call of singlomers-mcp from the loopback) and the fake Switchyard."""
    fake = FailCalls(make_fake(key="wk-key", aliases=(MODEL,)), fail)
    config = Settings(
        data_dir=tmp_path / "data",
        switchyard_url="https://switchyard.test",
        key="wk-key",
        allowed_hosts=(HOST, "localhost", "127.0.0.1"),
        public_url=f"https://{HOST}",
        session_secret="s" * 40,
        github_client_id="github-cid",
        github_client_secret="github-csec",
        require_auth=True,
        mcp_key=MCP_KEY,
        **settings,
    )
    app = create_app(config, transport=httpx.ASGITransport(app=fake))
    async with app.router.lifespan_context(app):
        user = app.state.store.upsert_user(
            provider="github", subject="1", login="alice", email="a@example.com", name="Alice", avatar_url=None
        )
        headers = {"X-Singlomers-Mcp-Key": MCP_KEY, "X-Singlomers-Mcp-User": str(user["id"]), "X-Singlomers-Web": "1"}
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 40000))
        async with httpx.AsyncClient(
            transport=transport, base_url=f"https://{HOST}", headers=headers, timeout=60
        ) as api:
            yield app, api, fake, int(user["id"])


async def upload(api: httpx.AsyncClient, path: Path) -> str:
    response = await api.put(f"/api/samples?name={path.name}", content=path.read_bytes(), headers=H5AD)
    assert response.status_code == 200, response.text
    return response.json()["id"]


async def samples(api: httpx.AsyncClient, tmp_path: Path, count: int, **kw) -> list[str]:
    return [await upload(api, make_h5ad(tmp_path / f"slide{i}.h5ad", seed=i, **kw)) for i in range(count)]


async def wait_batch(api: httpx.AsyncClient, batch_id: int, states=("done", "failed", "cancelled")) -> dict:
    for _ in range(1200):
        batch = (await api.get(f"/api/batches/{batch_id}")).json()
        if batch["state"] in states:
            return batch
        await asyncio.sleep(0.05)
    raise AssertionError(f"batch {batch_id} stayed {batch['state']}")


def form(sample_ids: list[str], task: str = "embedding", **arguments) -> dict:
    return {
        "sample_ids": sample_ids,
        "model": MODEL,
        "task": task,
        "arguments": {"min_cells_per_sample": 1, **arguments},
        "input_policy": {"coordinates_key": "auto", "gene_key": "auto"},
    }


async def test_create_list_and_audit(tmp_path: Path) -> None:
    """T3: 1 batches row and N runs in 1 transaction, the user ring, start_batch, and batches_count."""
    async with api_for(tmp_path) as (app, api, fake, user):
        ids = await samples(api, tmp_path, 3)
        check = await api.post("/api/batches/check", json=form(ids))
        assert check.status_code == 200, check.text
        assert check.json()["passed"] is True and "arguments" not in check.json()
        created = await api.post("/api/batches", json={**form(ids), "name": "cohort A"})
        assert created.status_code == 201, created.text
        batch = created.json()
        assert batch["name"] == "cohort A" and batch["total_runs"] == 3 and batch["created_by_user_id"] == user
        assert [r["batch_order"] for r in batch["runs"]] == [0, 1, 2]
        assert [r["sample_id"] for r in batch["runs"]] == ids
        assert all(r["arguments"]["gene_key"] == "index" for r in batch["runs"])
        assert batch["runs"][0]["input"]["coordinates_key"] == "spatial"
        assert batch["arguments"]["min_cells_per_sample"] == "1"
        store = app.state.store
        assert store.one("SELECT COUNT(*) AS n FROM runs WHERE batch_id = ?", batch["id"])["n"] == 3
        assert store.one("SELECT turn FROM queue_users WHERE user_key = ? AND model = ?", user, MODEL) is not None
        assert store.one("SELECT turn FROM batches WHERE id = ?", batch["id"])["turn"] > 0
        assert store.one("SELECT action, target FROM audit_events WHERE action = 'start_batch'")["target"] == (
            f"#B{batch['id']} (embedding, 3 samples)"
        )
        done = await wait_batch(api, batch["id"])
        assert done["state"] == "done" and done["done_runs"] == 3 and done["active_runs"] == 0
        assert done["runs_ahead"] is None
        listed = (await api.get("/api/batches")).json()
        assert [b["id"] for b in listed] == [batch["id"]]
        assert (await api.get("/api/batches?active=1")).json() == []
        assert (await api.get("/api/batches/999")).status_code == 404
        assert next(u for u in store.list_users() if u["id"] == user)["batches_count"] == 1
        bad = await api.post("/api/batches", json={**form(ids), "model": "nope"})
        assert bad.status_code == 400 and "nope" in bad.json()["error"]
        assert (await api.post("/api/batches", json={**form(["missing", ids[0]])})).status_code == 404
        assert (await api.post("/api/batches", json={**form([ids[0], ids[0]])})).status_code == 400


async def test_failed_checks_block_the_batch(tmp_path: Path) -> None:
    """T4: HTTP 400 with the failed checks of each sample: raw counts, and a classifier of another width."""
    async with api_for(tmp_path) as (app, api, fake, user):
        good = await samples(api, tmp_path, 2)
        raw = await upload(api, make_h5ad(tmp_path / "raw.h5ad", raw_counts=True, seed=9))
        blocked = await api.post("/api/batches", json=form([good[0], raw]))
        assert blocked.status_code == 400
        body = blocked.json()
        items = {i["sample_id"]: i for i in body["checks"]["items"]}
        assert items[good[0]]["passed"] is True and items[raw]["passed"] is False
        assert items[raw]["action"] == "run_qc"
        assert any(c["code"] == "normalization_scale" for c in items[raw]["checks"])
        assert app.state.store.one("SELECT COUNT(*) AS n FROM batches")["n"] == 0

        # A done embedding run of the model gives its width (8): a classifier of 16 values is blocked.
        done = await api.post("/api/batches", json=form(good))
        await wait_batch(api, done.json()["id"])
        app.state.store.upsert_classifier(
            id="wide",
            name="wide",
            source="upload",
            job_id=None,
            base_model=MODEL,
            hidden_size=16,
            classes=json.dumps(["a", "b"]),
            s3_uri="file:///wide.skops",
            sha256="0" * 64,
            created_at="2026-12-17T00:00:00+00:00",
        )
        mismatch = await api.post("/api/batches", json={**form(good, "classification"), "classifier_id": "wide"})
        assert mismatch.status_code == 400
        codes = {c["code"]: c["level"] for c in mismatch.json()["checks"]["items"][0]["checks"]}
        assert codes["classifier_dim_mismatch"] == "error"


async def test_partial_failure_retry_and_open_exports(tmp_path: Path) -> None:
    """T6 and T29: a 502 of run 2, the derive over runs 1 and 3, a retry of run 2, and the 409 of an open export."""
    async with api_for(tmp_path, fail=(2,)) as (app, api, fake, user):
        ids = await samples(api, tmp_path, 3)
        bid = (await api.post("/api/batches", json=form(ids))).json()["id"]
        batch = await wait_batch(api, bid)
        assert batch["state"] == "done" and [r["state"] for r in batch["runs"]] == ["done", "failed", "done"]
        assert batch["runs"][1]["status"] == 502 and batch["failed_runs"] == 1
        view = (await api.get(f"/api/batches/{bid}/view")).json()
        assert [s["run_id"] for s in view["samples"]] == [batch["runs"][0]["id"], batch["runs"][2]["id"]]

        # T29: an open archive stream or a cluster recompute blocks a retry and a delete.
        response = await app_module.get_batch_archive(SimpleNamespace(app=app), bid)
        assert app_module.BATCH_READERS == {bid: 1}
        assert (await api.post(f"/api/batches/{bid}/retry")).status_code == 409
        assert (await api.delete(f"/api/batches/{bid}")).status_code == 409
        chunks = [chunk async for chunk in response.body_iterator]
        assert app_module.BATCH_READERS == {}
        names = tarfile.open(fileobj=io.BytesIO(b"".join(chunks))).getnames()
        assert names[:2] == ["manifest.json", "summary.csv"] and len(names) == 4
        app_module.BUSY_BATCH_CLUSTERS.add(bid)
        try:
            assert (await api.post(f"/api/batches/{bid}/retry")).status_code == 409
            assert (await api.delete(f"/api/batches/{bid}")).status_code == 409
        finally:
            app_module.BUSY_BATCH_CLUSTERS.discard(bid)

        retried = await api.post(f"/api/batches/{bid}/retry")
        assert retried.status_code == 200, retried.text
        assert retried.json()["state"] == "running"
        assert (await api.get(f"/api/batches/{bid}/view")).status_code == 409  # not done: no cohort read
        assert (await api.get(f"/api/batches/{bid}/table.csv")).status_code == 409
        batch = await wait_batch(api, bid)
        assert batch["state"] == "done" and batch["done_runs"] == 3
        assert fake.calls == 4  # only run 2 went to the GPU again
        view = (await api.get(f"/api/batches/{bid}/view")).json()
        assert len(view["samples"]) == 3
        assert sorted(p.name for p in (app.state.settings.data_dir / "batches").iterdir()) == [str(bid)]
        nothing = await api.post(f"/api/batches/{bid}/retry")
        assert nothing.status_code == 409
        audit = [r["action"] for r in app.state.store.all("SELECT action FROM audit_events ORDER BY id")]
        assert audit.count("retry_batch") == 1


async def test_delete_guards_and_delete_batch(tmp_path: Path) -> None:
    """T12: a member run and a sample of a batch are not deleted alone; DELETE of the batch removes all of it."""
    async with api_for(tmp_path) as (app, api, fake, user):
        ids = await samples(api, tmp_path, 2)
        bid = (await api.post("/api/batches", json=form(ids))).json()["id"]
        batch = await wait_batch(api, bid)
        member = batch["runs"][0]["id"]
        run_delete = await api.delete(f"/api/runs/{member}")
        assert run_delete.status_code == 409 and f"batch {bid}" in run_delete.json()["error"]
        sample_delete = await api.delete(f"/api/samples/{ids[0]}")
        assert sample_delete.status_code == 409 and f"#B{bid}" in sample_delete.json()["error"]
        data = app.state.settings.data_dir
        assert (data / "batches" / str(bid)).is_dir() and (data / "runs" / str(member)).is_dir()
        deleted = await api.delete(f"/api/batches/{bid}")
        assert deleted.status_code == 200 and deleted.json() == {"deleted": bid}
        assert not (data / "batches" / str(bid)).exists() and not (data / "runs" / str(member)).exists()
        assert app.state.store.one("SELECT COUNT(*) AS n FROM runs")["n"] == 0
        assert app.state.store.one("SELECT target FROM audit_events WHERE action = 'delete_batch'") is not None
        assert (await api.delete(f"/api/batches/{bid}")).status_code == 404
        assert (await api.delete(f"/api/samples/{ids[0]}")).status_code == 200

        # T7: the cancel route cancels a running batch, and answers 409 in deriving and in an end state.
        fake.app.state.script = [(503, {"retry-after": "30"})]
        again = await upload(api, tmp_path / "slide0.h5ad")
        bid = (await api.post("/api/batches", json=form([ids[1], again]))).json()["id"]
        await wait_batch(api, bid, states=("running",))
        cancelled = await api.post(f"/api/batches/{bid}/cancel")
        assert cancelled.status_code == 200
        assert (await wait_batch(api, bid))["state"] == "cancelled"
        assert (await api.post(f"/api/batches/{bid}/cancel")).status_code == 409
        app.state.store.cas_batch(bid, "cancelled", "deriving")
        assert (await api.post(f"/api/batches/{bid}/cancel")).status_code == 409
        assert (await api.delete(f"/api/batches/{bid}")).status_code == 409
        app.state.store.cas_batch(bid, "deriving", "cancelled")
        assert (await api.post("/api/batches/999/cancel")).status_code == 404
        actions = {r["action"] for r in app.state.store.all("SELECT action FROM audit_events")}
        assert {"start_batch", "cancel_batch", "delete_batch"} <= actions


async def test_exports_and_annotated_batch_slots(tmp_path: Path) -> None:
    """T13: 409 before done, the summary and cell CSVs, a tar with sanitized names, and the batch slots."""
    async with api_for(tmp_path) as (app, api, fake, user):
        ids = await samples(api, tmp_path, 2, cells=30)
        # A batch name with characters that a file name cannot hold.
        bid = (await api.post("/api/batches", json={**form(ids), "name": "../cohort 1/A"})).json()["id"]
        batch = await wait_batch(api, bid)
        assert batch["state"] == "done"
        for state in ("deriving", "failed"):  # the cohort files are read in the state done only
            app.state.store.cas_batch(bid, "done", state)
            for path in ("summary.csv", "table.csv", "archive.tar", "view", "columns/x", "compare?obs=a"):
                early = await api.get(f"/api/batches/{bid}/{path}")
                assert early.status_code == (404 if path.startswith("compare") else 409), path
            assert (await api.post(f"/api/batches/{bid}/clusters", json={"resolution": 1})).status_code == 409
            app.state.store.cas_batch(bid, state, "done")
        runs = batch["runs"]

        summary = list(csv.reader(io.StringIO((await api.get(f"/api/batches/{bid}/summary.csv")).text)))
        assert summary[0][:3] == ["cluster", "cells", "mix_h"]
        assert sum(int(row[1]) for row in summary[1:]) == 60

        table = await api.get(f"/api/batches/{bid}/table.csv")
        assert table.headers["content-type"].startswith("text/csv")
        assert table.headers["content-disposition"] == f'attachment; filename="A-embedding-{bid}.csv"'
        rows = list(csv.reader(io.StringIO(table.text)))
        assert rows[0][:6] == ["run_id", "sample_id", "sample_name", "cell_id", "x", "y"]
        assert len(rows) == 61 and rows[1][:4] == [str(runs[0]["id"]), ids[0], "slide0.h5ad", "cell_0"]
        assert rows[31][:4] == [str(runs[1]["id"]), ids[1], "slide1.h5ad", "cell_0"]
        assert (await api.get(f"/api/batches/{bid}/table.csv?step=1")).status_code == 400  # not a simulation

        archive = await api.get(f"/api/batches/{bid}/archive.tar")
        tar = tarfile.open(fileobj=io.BytesIO(archive.content))
        names = tar.getnames()
        assert names == [
            "manifest.json",
            "summary.csv",
            f"slide0-embedding-{runs[0]['id']}.npy",
            f"slide1-embedding-{runs[1]['id']}.npy",
        ]
        manifest = json.loads(tar.extractfile("manifest.json").read())
        assert manifest["kind"] == "output" and len(manifest["members"]) == 2
        assert np.load(io.BytesIO(tar.extractfile(names[2]).read())).shape == (30, 8)
        assert (await api.get(f"/api/batches/{bid}/archive.tar?kind=other")).status_code == 400

        annotated = await api.get(f"/api/batches/{bid}/archive.tar?kind=annotated")
        tar = tarfile.open(fileobj=io.BytesIO(annotated.content))
        assert tar.getnames()[2] == f"slide0-embedding-{runs[0]['id']}.h5ad"
        assert list((app.state.settings.data_dir / "tmp").iterdir()) == []
        download = await api.get(f"/api/runs/{runs[1]['id']}/download")
        assert download.status_code == 200
        (tmp_path / "ann.h5ad").write_bytes(download.content)
        adata = anndata.read_h5ad(tmp_path / "ann.h5ad")
        assert adata.obs["singlomers_batch_leiden"].size == 30
        assert adata.obsm["X_singlomers_batch_umap"].shape == (30, 2)
        view = (await api.get(f"/api/batches/{bid}/view")).json()
        umap = np.load(app.state.settings.data_dir / "batches" / str(bid) / "umap.npy")
        np.testing.assert_array_equal(adata.obsm["X_singlomers_batch_umap"], umap[30:])
        assert adata.obsm["X_singlomers_batch_pca"].shape[0] == 30 and "singlomers_leiden" in adata.obs
        assert view["samples"][1]["offset"] == 30

        column = await api.get(f"/api/batches/{bid}/columns/umap_1")
        assert column.status_code == 200 and len(column.content) == 60 * 4
        gene = await api.get(f"/api/batches/{bid}/columns/gene:ENSG00000000001")
        assert gene.status_code == 200 and len(gene.content) == 60 * 4
        assert (await api.get(f"/api/batches/{bid}/columns/nope")).status_code == 404
        clusters = await api.post(f"/api/batches/{bid}/clusters", json={"resolution": 2.0})
        assert clusters.status_code == 200 and clusters.json()["clusters"]["resolution"] == 2.0
        assert (await api.post(f"/api/batches/{bid}/clusters", json={"resolution": 9})).status_code == 400
        assert (await api.get(f"/api/batches/{bid}/compare?obs=cell_type")).status_code == 404  # not classification


async def test_simulation_batch_steps_and_clamps(tmp_path: Path) -> None:
    """T26: canonical clamps of each sample, the last step in view.json, and table.csv?step=<k>."""
    async with api_for(tmp_path) as (app, api, fake, user):
        ensembl = await upload(api, make_h5ad(tmp_path / "ens.h5ad", cells=30, seed=1))
        symbols = await upload(api, make_h5ad(tmp_path / "sym.h5ad", cells=30, seed=2, ensembl_ids=False))
        payload = form([ensembl, symbols], "simulation", radius=1000, num_steps=3, clamps="SYM1:kd")
        created = await api.post("/api/batches", json=payload)
        assert created.status_code == 201, created.text
        batch = await wait_batch(api, created.json()["id"])
        assert batch["state"] == "done", [r["error"] for r in batch["runs"]]
        bid = batch["id"]
        assert [r["arguments"]["clamps"] for r in batch["runs"]] == ["ENSG00000000001:NKD", "GENE_1:NKD"]
        assert batch["arguments"]["clamps"] == "SYM1:NKD"
        view = (await api.get(f"/api/batches/{bid}/view")).json()
        assert view["num_steps"] == 3
        member_views = [
            json.loads((app.state.settings.data_dir / "runs" / str(r["id"]) / "view.json").read_text())
            for r in batch["runs"]
        ]
        assert [p["model_gene_r"] for p in view["per_sample"]] == [
            v["steps"][2]["scores"]["model"]["gene_r"] for v in member_views
        ]
        last = list(csv.reader(io.StringIO((await api.get(f"/api/batches/{bid}/table.csv")).text)))
        first = list(csv.reader(io.StringIO((await api.get(f"/api/batches/{bid}/table.csv?step=1")).text)))
        header = last[0]
        assert header[:7] == [
            "gene_id",
            "symbol",
            "samples_present",
            "median_r_model",
            "iqr_r_model",
            "median_r_baseline",
            "median_gain",
        ]
        assert header[7:] == [f"r_model:{r['id']}" for r in batch["runs"]]
        assert len(last) == len(first) == 17  # 8 + 8 gene IDs: the 2 panels share no ID
        by_id = {row[0]: row for row in first[1:]}
        step_one = member_views[0]["steps"][0]["gene_r"]["model"][2]
        assert by_id["ENSG00000000002"][7] == ("" if step_one is None else str(step_one))
        assert by_id["ENSG00000000002"][8] == ""  # the symbol panel has no such ID
        assert (await api.get(f"/api/batches/{bid}/table.csv?step=4")).status_code == 400
        assert (await api.get(f"/api/batches/{bid}/table.csv?step=0")).status_code == 400
        summary = list(csv.reader(io.StringIO((await api.get(f"/api/batches/{bid}/summary.csv")).text)))
        assert summary[0][-1] == "clamps" and summary[1][-1] == "ENSG00000000001:NKD"


async def test_full_data_directory_gives_507(tmp_path: Path, monkeypatch) -> None:
    """T28: POST /api/batches and the retry answer 507 when the data directory is full."""
    async with api_for(tmp_path, fail=(1,)) as (app, api, fake, user):
        ids = await samples(api, tmp_path, 2)
        bid = (await api.post("/api/batches", json=form(ids))).json()["id"]
        await wait_batch(api, bid)
        monkeypatch.setattr(app_module, "used_bytes", lambda *args, **kwargs: 10**15)
        full = await api.post("/api/batches", json=form(ids))
        assert full.status_code == 507
        assert (await api.post(f"/api/batches/{bid}/retry")).status_code == 507
        assert app.state.store.one("SELECT COUNT(*) AS n FROM batches")["n"] == 1


@pytest.fixture(autouse=True)
def _clean_globals():
    yield
    app_module.BATCH_READERS.clear()
    app_module.BUSY_BATCH_CLUSTERS.clear()
