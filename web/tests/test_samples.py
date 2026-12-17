"""Tests for sample summary, 4 checks, column reading, and delete rules (T1)."""

from __future__ import annotations

from pathlib import Path

import anndata
import httpx
import numpy as np
from singlomers.data.scale import SCALE_STATES

from singlomers_web.app import create_app
from singlomers_web.samples import summarize
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad

SCALES = (*SCALE_STATES, "empty")


def codes(summary: dict, level: str | None = None) -> set[str]:
    return {c["code"] for c in summary["checks"] if level is None or c["level"] == level}


def test_checks_on_synthetic_variants(tmp_path: Path) -> None:
    clean = summarize(make_h5ad(tmp_path / "clean.h5ad"))
    assert codes(clean, "error") == set()
    assert clean["gene_key"] == "index"
    assert clean["coordinates"] == ["spatial"]
    assert len(clean["preview"]) == 24
    assert clean["detected_scale"] in SCALES
    assert "ids" not in clean["stats"]["gene_id_stats"]
    assert clean["raw_layers"] == []

    no_coords = summarize(make_h5ad(tmp_path / "nocoords.h5ad", with_spatial=False))
    assert "coordinates_valid" in codes(no_coords, "error")

    raw = summarize(make_h5ad(tmp_path / "raw.h5ad", raw_counts=True))
    assert raw["detected_scale"] == "raw_counts"
    assert any(c["code"] == "normalization_scale" and c["action"] == "run_qc" for c in raw["checks"])

    symbols = summarize(make_h5ad(tmp_path / "sym.h5ad", ensembl_ids=False))
    assert "gene_ids_ensembl" in codes(symbols, "warning")
    assert symbols["gene_key"] is None

    three_d = summarize(make_h5ad(tmp_path / "3d.h5ad", spatial_cols=3))
    assert three_d["coordinates"] == ["spatial"]
    assert codes(three_d, "error") == set()

    dense = summarize(make_h5ad(tmp_path / "dense.h5ad", dense=True))
    assert codes(dense, "error") == set()
    assert dense["nnz"] > 0

    neg = summarize(make_h5ad(tmp_path / "neg.h5ad", negative=True))
    assert "expression_nonneg" in codes(neg, "error")


def test_nan_and_raw_layers_are_found(tmp_path: Path) -> None:
    """T15: NaN in X is an error, and a layer of counts is cached in raw_layers."""
    path = make_h5ad(tmp_path / "nan.h5ad")
    adata = anndata.read_h5ad(path)
    adata.layers["counts"] = np.round(np.expm1(adata.X.toarray()) * 10).astype(np.float32)
    adata.X.data[0] = np.nan
    adata.write_h5ad(path)
    summary = summarize(path)
    assert "expression_finite" in codes(summary, "error")
    assert summary["raw_layers"] == ["counts"]
    assert summary["stats"]["nonfinite"] == 1


async def test_upload_columns_and_delete_api(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "ok.h5ad")
    data = tmp_path / "data"
    app = create_app(Settings(data_dir=data))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            up = await client.put(
                "/api/samples?name=ok.h5ad",
                content=h5ad.read_bytes(),
                headers={"Content-Type": "application/x-hdf5"},
            )
            assert up.status_code == 200
            sample = up.json()
            sid = sample["id"]
            assert sample["cells"] == 24
            assert sample["genes"] == 8

            # x, y, numeric obs, categorical obs, gene
            rx = await client.get(f"/api/samples/{sid}/columns/x")
            assert rx.status_code == 200
            assert len(np.frombuffer(rx.content, dtype="<f4")) == 24

            rnum = await client.get(f"/api/samples/{sid}/columns/obs:score")
            assert rnum.status_code == 200
            assert len(np.frombuffer(rnum.content, dtype="<f4")) == 24

            rcat = await client.get(f"/api/samples/{sid}/columns/obs:cell_type")
            assert rcat.status_code == 200
            assert len(np.frombuffer(rcat.content, dtype="<u2")) == 24

            rgene = await client.get(f"/api/samples/{sid}/columns/gene:ENSG00000000000")
            assert rgene.status_code == 200
            assert len(np.frombuffer(rgene.content, dtype="<f4")) == 24

            r404 = await client.get(f"/api/samples/{sid}/columns/gene:MISSING")
            assert r404.status_code == 404

            # Invalid upload
            bad = await client.put(
                "/api/samples?name=bad.h5ad",
                content=b"not an h5ad file",
                headers={"Content-Type": "application/x-hdf5"},
            )
            assert bad.status_code == 400

            # Active run blocks delete with 409
            app.state.store.run(
                "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
                "VALUES (?, 'm1', 'embedding', '{}', '{}', 'running', '2026-12-09T00:00:00+00:00')",
                sid,
            )
            blocked = await client.delete(f"/api/samples/{sid}", headers={"X-Singlomers-Web": "1"})
            assert blocked.status_code == 409
            app.state.store.run("UPDATE runs SET state = 'done' WHERE sample_id = ?", sid)
            deleted = await client.delete(f"/api/samples/{sid}", headers={"X-Singlomers-Web": "1"})
            assert deleted.status_code == 200
            assert not (data / "samples" / sid).exists()


def test_spatial_first_auto_keys_and_display_suffix(tmp_path: Path) -> None:
    """T1: "spatial" comes before "X_umap", "auto" resolves per sample, and a used derived name gets (#2)."""
    import pandas as pd
    import scipy.sparse
    from singlomers.data.preprocessing import NormalizationConfig, QCConfig, preprocess_adata

    from singlomers_web.runs import input_options
    from singlomers_web.samples import _persist_derived_sample, unique_display_name
    from singlomers_web.store import Store

    path = make_h5ad(tmp_path / "umap.h5ad")
    adata = anndata.read_h5ad(path)
    adata.obsm["X_umap"] = np.zeros((adata.n_obs, 2), dtype=np.float32)
    adata.write_h5ad(path)
    summary = summarize(path)
    assert summary["coordinates"] == ["spatial", "X_umap"]
    assert input_options(summary, {"coordinates_key": "auto", "gene_key": "auto"})["coordinates_key"] == "spatial"
    # A stored summary from before C1 lists "X_umap" first; "auto" still gives "spatial".
    old = {**summary, "coordinates": ["X_umap", "spatial"], "gene_key": "symbol"}
    chosen = input_options(old, {"coordinates_key": "auto", "gene_key": "auto"})
    assert chosen == {"coordinates_key": "spatial", "gene_key": "symbol", "sample_key": None, "normalize": False}
    assert input_options({**old, "gene_key": None}, {})["gene_key"] == "index"

    data = tmp_path / "data"
    data.mkdir()
    settings = Settings(data_dir=data)
    store = Store(data / "web.db")
    try:
        now = "2026-12-17T00:00:00+00:00"
        store.run(
            "INSERT INTO samples (id, name, source, bytes, cells, genes, summary, created_at) "
            "VALUES ('parent', 'raw.h5ad', 'h5ad', 1, 60, 6, '{}', ?)",
            now,
        )
        parent = store.one("SELECT * FROM samples WHERE id = 'parent'")
        rng = np.random.default_rng(0)
        made = []
        for seed in range(3):
            counts = rng.poisson(4.0 + seed, size=(60, 6)).astype(np.float32) + 1.0
            raw = anndata.AnnData(
                X=scipy.sparse.csr_matrix(counts),
                obs=pd.DataFrame(index=[f"c{i}" for i in range(60)]),
                var=pd.DataFrame(index=[f"ENSG{i:011d}" for i in range(6)]),
                obsm={"spatial": rng.random((60, 2)).astype(np.float32)},
            )
            qc, norm = QCConfig(min_counts=0), NormalizationConfig()
            out, report = preprocess_adata(raw, qc, norm)
            made.append(_persist_derived_sample(settings, store, parent, {}, "custom", qc, norm, out, report))
        assert [m["name"] for m in made] == ["raw (custom)", "raw (custom) (#2)", "raw (custom) (#3)"]
        assert len({m["id"] for m in made}) == 3
        # The same content keeps its row and its name; the existing rows do not change.
        assert unique_display_name(store, "raw (custom)", made[0]["id"]) == "raw (custom)"
        assert unique_display_name(store, "raw (custom) (#2)", made[1]["id"]) == "raw (custom) (#2)"
        names = {row["id"]: row["name"] for row in store.all("SELECT id, name FROM samples")}
        assert names[made[0]["id"]] == "raw (custom)"
        assert unique_display_name(store, "other", "x") == "other"
    finally:
        store.close()
