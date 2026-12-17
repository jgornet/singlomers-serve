"""Tests for embedding & simulation derive steps, Leiden reclustering, and derive recovery (T9, T5, T24)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import warnings
from pathlib import Path

import anndata
import h5py
import httpx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse

from singlomers_web.app import create_app
from singlomers_web.client import EndpointClient
from singlomers_web.derive import DeriveInputs, derive, derive_simulation, run_column
from singlomers_web.runs import RunQueue
from singlomers_web.samples import gene_slice, normalize, request_body, store_sample_file
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake


@pytest.fixture(autouse=True)
def _no_future_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        yield


async def test_embedding_three_groups_recluster_and_derive_on_recover(tmp_path: Path) -> None:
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

    # A restart while the run is in `deriving`: _derive() reads sample.h5ad, and no request.h5ad is written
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

    inputs = DeriveInputs(ids, coords, tmp_path / "X.csc", scipy.sparse.csr_matrix(x))
    part = derive_simulation(folder, inputs, radius=25.0)
    assert part["scores"]["cells"] == cells
    assert part["scores"]["model"]["gene_r"] == pytest.approx(part["scores"]["baseline"]["gene_r"], abs=1e-4)
    assert part["scores"]["model"]["cell_r"] == pytest.approx(part["scores"]["baseline"]["cell_r"], abs=1e-4)
    assert part["gene_r"]["model"] == part["gene_r"]["baseline"]
    assert len(part["gene_r"]["mean"]) == genes


async def test_derive_reads_the_sample_file_for_each_task(tmp_path: Path) -> None:
    """T24: normalize False reads var[gene_key], obsm[coordinates_key] and the sample X.csc; a legacy run its body."""
    data = tmp_path / "data"
    data.mkdir()
    settings = Settings(data_dir=data)
    store = Store(data / "web.db")
    cells, genes = 60, 8
    path = make_h5ad(tmp_path / "s.h5ad", cells=cells, genes=genes)
    adata = anndata.read_h5ad(path)
    rng = np.random.default_rng(4)
    adata.obsm["X_alt"] = np.column_stack([np.linspace(0, 120, cells), rng.uniform(0, 10, cells)]).astype(np.float32)
    adata.write_h5ad(path)
    store_sample_file(settings, store, "s1", path, "s.h5ad", "h5ad")
    sample_file = data / "samples" / "s1" / "sample.h5ad"
    with h5py.File(sample_file, "r") as file:
        x = scipy.sparse.csr_matrix(anndata.io.read_elem(file["X"]), dtype=np.float32)
    symbols = [f"SYM{i}" for i in range(genes)]
    chosen = {"coordinates_key": "X_alt", "gene_key": "symbol", "sample_key": None, "normalize": False}

    def add_run(task: str, opts: dict, arguments: dict | None = None) -> int:
        return store.run(
            "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
            "VALUES ('s1', 'm', ?, ?, ?, 'deriving', '2026-12-17T00:00:00+00:00')",
            task,
            json.dumps(arguments or {}),
            json.dumps(opts),
        )

    def folder(run_id: int) -> Path:
        out = data / "runs" / str(run_id)
        out.mkdir(parents=True, exist_ok=True)
        return out

    try:
        embedding = add_run("embedding", chosen)
        np.save(folder(embedding) / "output.npy", rng.normal(size=(cells, 8)).astype(np.float32))
        classification = add_run("classification", chosen)
        np.savez(folder(classification) / "output.npz", scores=rng.random((cells, 3)), labels=np.array(["a", "b", "c"]))
        simulation = add_run("simulation", chosen, {"radius": 30.0})
        predicted = scipy.sparse.csr_matrix(x.toarray() * 0.9 + 0.01)
        anndata.AnnData(X=predicted, var=pd.DataFrame(index=symbols)).write_h5ad(folder(simulation) / "output.h5ad")

        for run_id in (embedding, classification, simulation):
            derive(settings, store, run_id)
            view = json.loads((folder(run_id) / "view.json").read_text())
            assert [g["id"] for g in view["genes"]] == symbols  # var["symbol"], not var.index
            assert not (folder(run_id) / "request.h5ad").exists()
            assert not (folder(run_id) / "columns" / "X.csc").exists()  # the sample X.csc serves the genes
            run = store.one("SELECT * FROM runs WHERE id = ?", run_id)
            column = np.frombuffer(run_column(settings, run, "gene:SYM3"), dtype="<f4")
            np.testing.assert_array_equal(column, x[:, 3].toarray().ravel())

        # The same view as a derive from the request body: the body has X_alt as obsm["spatial"].
        body = tmp_path / "request.h5ad"
        request_body(sample_file, body, "X_alt", "symbol", None, False)
        reference = tmp_path / "reference"
        (reference / "columns").mkdir(parents=True)
        shutil.copy(folder(simulation) / "output.h5ad", reference / "output.h5ad")
        with h5py.File(body, "r") as file:
            body_x = scipy.sparse.csr_matrix(anndata.io.read_elem(file["X"]), dtype=np.float32)
            body_ids = [str(v) for v in anndata.io.read_elem(file["var"]).index]
            body_positions = np.asarray(file["obsm"]["spatial"][:], dtype=np.float32)
        from_body = derive_simulation(
            reference, DeriveInputs(body_ids, body_positions, reference / "X.csc", body_x), radius=30.0
        )
        view = json.loads((folder(simulation) / "view.json").read_text())
        assert view["scores"] == from_body["scores"]
        assert view["gene_r"] == from_body["gene_r"]
        np.testing.assert_array_equal(
            np.fromfile(folder(simulation) / "columns" / "neighbours.bin", dtype="<u2"),
            np.fromfile(reference / "columns" / "neighbours.bin", dtype="<u2"),
        )

        # A legacy run with normalize True: _derive() writes its body again and keeps a normalized X.csc.
        legacy = add_run("embedding", {"coordinates_key": "spatial", "gene_key": "index", "normalize": True})
        np.save(folder(legacy) / "output.npy", rng.normal(size=(cells, 8)).astype(np.float32))
        queue = RunQueue(settings, store, EndpointClient(settings, None))  # derive_fn is derive()
        await queue._derive(store.one("SELECT * FROM runs WHERE id = ?", legacy))
        assert store.one("SELECT state, error FROM runs WHERE id = ?", legacy) == {"state": "done", "error": None}
        own = folder(legacy) / "columns" / "X.csc"
        assert own.is_dir() and not (folder(legacy) / "request.h5ad").exists()
        expected = normalize(x)[:, 2].toarray().ravel()
        np.testing.assert_allclose(gene_slice(own, 2), expected, rtol=1e-6)
    finally:
        store.close()
