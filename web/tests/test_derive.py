"""Tests for embedding & simulation derive steps, Leiden reclustering, and derive_again recovery (T9)."""

from __future__ import annotations

import asyncio
import os
import warnings
from pathlib import Path

import anndata
import httpx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse

from singlomers_web.app import create_app
from singlomers_web.derive import derive_simulation
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake


@pytest.fixture(autouse=True)
def _no_future_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        yield


async def test_embedding_three_groups_recluster_and_derive_again(tmp_path: Path) -> None:
    # 60 cells arranged along x -> fake Switchyard creates 3 well-separated clusters
    h5ad = make_h5ad(tmp_path / "embed.h5ad", cells=60, genes=8)
    data = tmp_path / "data"
    fake = make_fake(key="wk-key", aliases=("cifm-test",))
    settings = Settings(data_dir=data, switchyard_url="https://switchyard.test", key="wk-key")
    app = create_app(settings, transport=httpx.ASGITransport(app=fake))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            sample = (
                await api.put(
                    "/api/samples?name=embed.h5ad",
                    content=h5ad.read_bytes(),
                    headers={"Content-Type": "application/x-hdf5"},
                )
            ).json()

            created = await api.post(
                "/api/runs",
                json={
                    "sample_id": sample["id"],
                    "model": "cifm-test",
                    "task": "embedding",
                    "arguments": {"radius": 20, "min_cells_per_sample": 1},
                    "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
                },
            )
            assert created.status_code == 201
            rid = created.json()["id"]
            for _ in range(1800):
                run = (await api.get(f"/api/runs/{rid}")).json()
                if run["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert run["state"] == "done", run.get("error")

            view = (await api.get(f"/api/runs/{rid}/view")).json()
            assert view["cells"] == 60
            assert view["clusters"]["count"] == 3
            assert view["layouts"] == ["tissue", "umap", "pca"]

            # Verify derived columns & gene slice
            umap1 = np.frombuffer((await api.get(f"/api/runs/{rid}/columns/umap_1")).content, dtype="<f4")
            assert umap1.shape == (60,)
            clusters = np.frombuffer((await api.get(f"/api/runs/{rid}/columns/cluster")).content, dtype="<u2")
            assert clusters.shape == (60,)
            assert set(clusters.tolist()) == {0, 1, 2}
            g0 = np.frombuffer((await api.get(f"/api/runs/{rid}/columns/gene:ENSG00000000000")).content, dtype="<f4")
            assert g0.shape == (60,)

            # Recluster using stored graph.npz -> only cluster.bin and view.json change
            folder = data / "runs" / str(rid)
            graph_mtime = os.stat(folder / "graph.npz").st_mtime_ns
            umap_mtime = os.stat(folder / "columns" / "umap_1.bin").st_mtime_ns
            recl = await api.post(f"/api/runs/{rid}/clusters", json={"resolution": 2.0})
            assert recl.status_code == 200
            assert recl.json()["resolution"] == 2.0
            assert os.stat(folder / "graph.npz").st_mtime_ns == graph_mtime
            assert os.stat(folder / "columns" / "umap_1.bin").st_mtime_ns == umap_mtime

    # Simulate restart while run is in `deriving` with request.h5ad deleted -> derive_again regenerates it
    db = Store(data / "web.db")
    db.set_run(rid, state="deriving")
    db.close()
    assert not (data / "runs" / str(rid) / "request.h5ad").exists()

    app2 = create_app(settings, transport=httpx.ASGITransport(app=fake))
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://127.0.0.1") as api:
            for _ in range(300):
                run2 = (await api.get(f"/api/runs/{rid}")).json()
                if run2["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert run2["state"] == "done", run2.get("error")


def test_simulation_equal_to_baseline_and_api(tmp_path: Path) -> None:
    # Build a small 2D grid where every cell has neighbours within radius=25
    cells, genes = 30, 6
    rng = np.random.default_rng(123)
    x = np.log1p(rng.uniform(0.1, 4.0, size=(cells, genes))).astype(np.float32)
    coords = np.column_stack([np.linspace(0, 100, cells), np.zeros(cells)]).astype(np.float32)
    ids = [f"ENSG{i:011d}" for i in range(genes)]

    body = tmp_path / "request.h5ad"
    ad = anndata.AnnData(
        X=scipy.sparse.csr_matrix(x),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(cells)]),
        var=pd.DataFrame(index=ids),
    )
    ad.obsm["spatial"] = coords
    ad.write_h5ad(body)

    # Compute exact neighbour-mean baseline as the model output -> model scores must equal baseline scores
    from scipy.spatial import cKDTree

    pairs = cKDTree(coords.astype(np.float64)).query_pairs(25.0, output_type="ndarray")
    rows = np.r_[pairs[:, 0], pairs[:, 1]]
    cols = np.r_[pairs[:, 1], pairs[:, 0]]
    graph = scipy.sparse.coo_matrix((np.ones(rows.size, np.float32), (rows, cols)), shape=(cells, cells)).tocsr()
    deg = np.asarray(graph.sum(axis=1)).ravel()
    counts = np.expm1(x.astype(np.float64))
    base_pred = np.log1p((graph @ counts) / np.maximum(deg, 1)[:, None]).astype(np.float32)

    folder = tmp_path / "run"
    folder.mkdir()
    out_ad = anndata.AnnData(
        X=scipy.sparse.csr_matrix(base_pred),
        obs=ad.obs.copy(),
        var=ad.var.copy(),
    )
    out_ad.write_h5ad(folder / "output.h5ad")

    part = derive_simulation(folder, body, radius=25.0)
    assert part["scores"]["cells"] == cells
    assert part["scores"]["model"]["gene_r"] == pytest.approx(part["scores"]["baseline"]["gene_r"], abs=1e-4)
    assert part["scores"]["model"]["cell_r"] == pytest.approx(part["scores"]["baseline"]["cell_r"], abs=1e-4)
    assert part["gene_r"]["model"] == part["gene_r"]["baseline"]
    assert len(part["gene_r"]["mean"]) == genes
