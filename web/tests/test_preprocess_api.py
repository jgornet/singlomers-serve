"""POST /api/samples/{id}/preprocess, the matrix lock, and parent detach (T17, T29, T39, T43)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import anndata
import httpx
import numpy as np
import pandas as pd
import scipy.sparse
from singlomers.data.preprocessing import QCConfig, preprocess_adata
from singlomers.data.vocabularies import resolve_known_vocabulary

from singlomers_web.app import create_app
from singlomers_web.settings import Settings

MODEL = "cifm-v2-100m-data-v1-23m-finetuned-ibd"
H5AD = {"content-type": "application/x-hdf5"}


def raw_sample(path: Path, *, cells: int = 60, genes: int = 12, seed: int = 0) -> Path:
    """Raw counts with Ensembl IDs of the IBD vocabulary in var_names, 2 samples, and a layer."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(4.0, size=(cells, genes)).astype(np.float32)
    counts[:, 0] += 1.0
    ids = [entry[0] for entry in resolve_known_vocabulary(MODEL)[: genes - 2]] + ["ENSG99999999998", "ENSG99999999999"]
    adata = anndata.AnnData(
        X=scipy.sparse.csr_matrix(counts),
        obs=pd.DataFrame({"sample": [f"s{i % 2}" for i in range(cells)]}, index=[f"c{i}" for i in range(cells)]),
        var=pd.DataFrame({"symbol": [f"SYM{i}" for i in range(genes)]}, index=ids),
        obsm={"spatial": (rng.random((cells, 2)) * 200).astype(np.float32)},
    )
    adata.write_h5ad(path)
    return path


async def upload(client: httpx.AsyncClient, path: Path, name: str = "raw.h5ad") -> dict:
    response = await client.put(f"/api/samples?name={name}", content=path.read_bytes(), headers=H5AD)
    assert response.status_code == 200, response.text
    return response.json()


def app_and_client(tmp_path: Path, **settings):
    app = create_app(Settings(data_dir=tmp_path / "data", **settings))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1", timeout=60)
    return app, client


async def test_dry_run_create_dedup_and_one_hop(tmp_path: Path) -> None:
    """T17."""
    app, client = app_and_client(tmp_path)
    async with app.router.lifespan_context(app), client:
        parent = await upload(client, raw_sample(tmp_path / "raw.h5ad"))
        assert parent["summary"]["detected_scale"] == "raw_counts"
        body = {"preset": "minimal", "sample_key": "sample", "target_model": MODEL, "dry_run": True}
        dry = await client.post(f"/api/samples/{parent['id']}/preprocess", json=body)
        assert dry.status_code == 200, dry.text
        report = dry.json()["report"]
        assert report["matched_genes"] == 10
        assert report["normalization_applied"] == "raw_counts"
        assert len((await client.get("/api/samples")).json()) == 1  # a dry run writes nothing

        body["dry_run"] = False
        created = await client.post(f"/api/samples/{parent['id']}/preprocess", json=body)
        assert created.status_code == 200, created.text
        child = created.json()
        assert child["source"] == "preprocessed"
        assert child["parent_sample_id"] == parent["id"]
        assert child["name"] == "raw (minimal)"
        assert child["genes"] == 10
        assert child["preprocessing"]["target_model"] == MODEL
        assert child["summary"]["detected_scale"] == "log1p_cp10k"

        again = await client.post(f"/api/samples/{parent['id']}/preprocess", json=body)
        assert again.status_code == 200
        assert again.json()["id"] == child["id"]
        assert len((await client.get("/api/samples")).json()) == 2

        chained = await client.post(f"/api/samples/{child['id']}/preprocess", json=body)
        assert chained.status_code == 400
        assert "raw uploaded samples" in chained.json()["error"]

        deleted = await client.delete(f"/api/samples/{parent['id']}", headers={"X-Singlomers-Web": "1"})
        assert deleted.status_code == 200
        samples = (await client.get("/api/samples")).json()
        assert [s["id"] for s in samples] == [child["id"]]
        assert samples[0]["parent_sample_id"] is None
        assert samples[0]["preprocessing"]["parent_name"] == "raw.h5ad"


async def test_errors_and_limits(tmp_path: Path) -> None:
    """T29: 400 for an unknown model or field, 413 above the limit, 409 for a delete during a call."""
    app, client = app_and_client(tmp_path, max_preprocess_nnz=100)
    async with app.router.lifespan_context(app), client:
        parent = await upload(client, raw_sample(tmp_path / "raw.h5ad"))
        url = f"/api/samples/{parent['id']}/preprocess"
        unknown = await client.post(url, json={"preset": "minimal", "target_model": "ft-unknown", "dry_run": True})
        assert unknown.status_code == 400
        assert "not known" in unknown.json()["error"]
        bad_field = await client.post(url, json={"qc": {"nope": 1}, "dry_run": True})
        assert bad_field.status_code == 400
        bad_layer = await client.post(url, json={"qc": {"layer": "counts"}, "dry_run": True})
        assert bad_layer.status_code == 400
        too_large = await client.post(url, json={"preset": "minimal", "dry_run": True})
        assert too_large.status_code == 413
        assert "python -m singlomers.data.preprocessing" in too_large.json()["error"]
        assert (await client.post("/api/samples/nope/preprocess", json={})).status_code == 404

        app.state.preprocessing.add(parent["id"])
        busy = await client.delete(f"/api/samples/{parent['id']}", headers={"X-Singlomers-Web": "1"})
        assert busy.status_code == 409
        app.state.preprocessing.discard(parent["id"])


async def test_zero_cells_is_400(tmp_path: Path) -> None:
    app, client = app_and_client(tmp_path)
    async with app.router.lifespan_context(app), client:
        parent = await upload(client, raw_sample(tmp_path / "raw.h5ad"))
        response = await client.post(f"/api/samples/{parent['id']}/preprocess", json={"qc": {"min_counts": 10**9}})
        assert response.status_code == 400
        assert "0 cells" in response.json()["error"]
        assert list((tmp_path / "data" / "tmp").iterdir()) == []


async def test_concurrent_identical_calls_and_uploads_store_one_row(tmp_path: Path) -> None:
    """T29: 2 identical calls and 2 identical uploads keep the sample directory and give 1 row."""
    app, client = app_and_client(tmp_path)
    async with app.router.lifespan_context(app), client:
        path = raw_sample(tmp_path / "raw.h5ad")
        first, second = await asyncio.gather(upload(client, path), upload(client, path))
        assert first["id"] == second["id"]
        body = {"preset": "minimal"}
        url = f"/api/samples/{first['id']}/preprocess"
        a, b = await asyncio.gather(client.post(url, json=body), client.post(url, json=body))
        assert a.status_code == b.status_code == 200
        assert a.json()["id"] == b.json()["id"]
        samples = (await client.get("/api/samples")).json()
        assert len(samples) == 2
        for sample in samples:
            assert (tmp_path / "data" / "samples" / sample["id"] / "sample.h5ad").is_file()
            assert (tmp_path / "data" / "samples" / sample["id"] / "columns" / "X.csc").is_dir()
        assert list((tmp_path / "data" / "tmp").iterdir()) == []


async def test_upload_waits_for_the_matrix_lock(tmp_path: Path) -> None:
    """T39: an upload is received, and stored only after a preprocess call releases the lock."""
    app, client = app_and_client(tmp_path)
    async with app.router.lifespan_context(app), client:
        await app.state.matrix_lock.acquire()
        task = asyncio.create_task(upload(client, raw_sample(tmp_path / "raw.h5ad")))
        await asyncio.sleep(0.5)
        assert not task.done()
        assert (await client.get("/api/samples")).json() == []
        app.state.matrix_lock.release()
        stored = await asyncio.wait_for(task, 30)
        assert stored["source"] == "h5ad"


async def test_upload_of_a_preprocessed_file(tmp_path: Path) -> None:
    """T43: a file of preprocess_adata() is a preprocessed sample with no parent, and is not preprocessed again."""
    raw = anndata.read_h5ad(raw_sample(tmp_path / "raw.h5ad"))
    out, _ = preprocess_adata(raw, QCConfig(min_counts=0), sample_key="sample", target_model_name=MODEL)
    path = tmp_path / "cli.h5ad"
    out.write_h5ad(path)
    app, client = app_and_client(tmp_path)
    async with app.router.lifespan_context(app), client:
        sample = await upload(client, path, "cli.h5ad")
        assert sample["source"] == "preprocessed"
        assert sample["parent_sample_id"] is None
        assert sample["preprocessing"]["target_model"] == MODEL
        refused = await client.post(f"/api/samples/{sample['id']}/preprocess", json={"dry_run": True})
        assert refused.status_code == 400
        assert json.loads(refused.text)["error"].startswith("Preprocess & QC runs only")
