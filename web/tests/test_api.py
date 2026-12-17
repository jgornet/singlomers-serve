"""End-to-end ASGI API tests for upload, runs, and all 4 downloads (T10)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import anndata
import httpx
import numpy as np

from singlomers_web.app import create_app, download_name
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake

H5AD = {"content-type": "application/x-hdf5"}


def test_download_name_sanitizes() -> None:
    assert download_name("../my sample (rep 2).h5ad", "embedding", 12, "h5ad") == "my_sample__rep_2_-embedding-12.h5ad"


async def test_upload_both_tasks_and_all_downloads(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "xenium-breast-rep2.h5ad", cells=36, genes=6)
    data = tmp_path / "data"
    fake = make_fake(key="wk-key", aliases=("cifm-test",))
    settings = Settings(data_dir=data, switchyard_url="https://switchyard.test", key="wk-key")
    app = create_app(settings, transport=httpx.ASGITransport(app=fake))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            sample = (
                await api.put(
                    "/api/samples?name=xenium-breast-rep2.h5ad",
                    content=h5ad.read_bytes(),
                    headers={"Content-Type": "application/x-hdf5"},
                )
            ).json()
            sid = sample["id"]

            # Sample file download
            sfile = await api.get(f"/api/samples/{sid}/file")
            assert sfile.status_code == 200
            assert "attachment;" in sfile.headers["content-disposition"]

            for task in ("embedding", "simulation"):
                r = await api.post(
                    "/api/runs",
                    json={
                        "sample_id": sid,
                        "model": "cifm-test",
                        "task": task,
                        "arguments": {"radius": 1000, "min_cells_per_sample": 1},
                        "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
                    },
                )
                assert r.status_code == 201
                rid = r.json()["id"]
                for _ in range(600):
                    cur = (await api.get(f"/api/runs/{rid}")).json()
                    if cur["state"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.05)
                assert cur["state"] == "done", cur.get("error")

                # 1. Raw output download
                raw = await api.get(f"/api/runs/{rid}/output")
                assert raw.status_code == 200
                assert "attachment;" in raw.headers["content-disposition"]

                # 2. Annotated h5ad download opened with anndata
                ann = await api.get(f"/api/runs/{rid}/download")
                assert ann.status_code == 200
                assert "attachment;" in ann.headers["content-disposition"]
                dl_path = tmp_path / f"ann-{task}.h5ad"
                dl_path.write_bytes(ann.content)
                ad = anndata.read_h5ad(dl_path)
                assert "singlomers_run" in ad.uns
                if task == "embedding":
                    assert "X_singlomers" in ad.obsm
                    assert "X_singlomers_pca" in ad.obsm
                    assert "X_singlomers_umap" in ad.obsm
                    assert "singlomers_connectivities" in ad.obsp
                    assert "singlomers_leiden" in ad.obs
                    assert ad.obsm["X_singlomers"].shape[0] == 36
                else:
                    assert "singlomers_simulation" in ad.layers
                    assert "singlomers_gene_r" in ad.var
                    assert "singlomers_baseline_gene_r" in ad.var
                    assert "singlomers_cell_r" in ad.obs
                    assert np.isfinite(ad.var["singlomers_gene_r"]).any()

                # 3. CSV table download
                tbl = await api.get(f"/api/runs/{rid}/table.csv")
                assert tbl.status_code == 200
                lines = tbl.text.strip().splitlines()
                if task == "embedding":
                    assert lines[0].startswith("cell_id,x,y,cluster")
                    assert len(lines) == 37
                else:
                    assert lines[0] == "gene_id,symbol,r_model,r_baseline,mean"
                    assert len(lines) == 7

                # Temporary annotated h5ad cleaned up after response
                assert list((data / "tmp").iterdir()) == []


async def test_list_runs_gives_runs_ahead_and_standalone(tmp_path: Path) -> None:
    """GET /api/runs: batch_id, batch_order and runs_ahead on each row, and ?standalone=1 for the single runs."""
    h5ad = make_h5ad(tmp_path / "a.h5ad")
    app = create_app(Settings(data_dir=tmp_path / "data"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            sid = (await api.put("/api/samples?name=a.h5ad", content=h5ad.read_bytes(), headers=H5AD)).json()["id"]
            store = app.state.store
            member = {"sample_id": sid, "input": {}, "arguments": {}, "sanity_report": {}}
            batch = {"name": "b", "model": "m", "task": "embedding", "arguments": {}, "input_policy": {}}
            batch_id = store.create_batch(batch, [member, member])  # no worker: the runs stay queued
            single = store.run(
                "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
                "VALUES (?, 'm', 'embedding', '{}', '{}', 'queued', '2026-12-17T00:00:00+00:00')",
                sid,
            )
            rows = (await api.get("/api/runs")).json()
            assert sorted(r["runs_ahead"] for r in rows) == [0, 1, 2]
            members = sorted((r for r in rows if r["batch_id"] == batch_id), key=lambda r: r["batch_order"])
            assert [r["batch_order"] for r in members] == [0, 1]
            assert members[0]["runs_ahead"] < members[1]["runs_ahead"]
            standalone = (await api.get("/api/runs?standalone=1")).json()
            assert [r["id"] for r in standalone] == [single] and standalone[0]["batch_id"] is None
            store.set_run(single, state="done")
            done = next(r for r in (await api.get("/api/runs")).json() if r["id"] == single)
            assert done["runs_ahead"] is None
            # A member run is deleted with its batch only (open question 15).
            store.run("UPDATE runs SET state = 'failed' WHERE batch_id = ?", batch_id)
            response = await api.delete(f"/api/runs/{members[0]['id']}", headers={"X-Singlomers-Web": "1"})
            assert response.status_code == 409
            assert (await api.delete(f"/api/runs/{single}", headers={"X-Singlomers-Web": "1"})).status_code == 200
