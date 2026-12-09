"""Tests for sample summary, 4 checks, column reading, and delete rules (T1)."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np

from singlomers_web.app import create_app
from singlomers_web.samples import summarize
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad


def test_checks_on_synthetic_variants(tmp_path: Path) -> None:
    clean = summarize(make_h5ad(tmp_path / "clean.h5ad"))
    assert clean["checks"] == []
    assert clean["gene_key"] == "index"
    assert clean["coordinates"] == ["spatial"]
    assert len(clean["preview"]) == 24

    no_coords = summarize(make_h5ad(tmp_path / "nocoords.h5ad", with_spatial=False))
    assert any(c["check"] == "coordinates" and c["level"] == "error" for c in no_coords["checks"])

    raw = summarize(make_h5ad(tmp_path / "raw.h5ad", raw_counts=True))
    assert any(c["check"] == "normalization" and c["action"] == "normalize" for c in raw["checks"])

    symbols = summarize(make_h5ad(tmp_path / "sym.h5ad", ensembl_ids=False))
    assert any(c["check"] == "gene_ids" and c["level"] == "warning" for c in symbols["checks"])
    assert symbols["gene_key"] is None

    three_d = summarize(make_h5ad(tmp_path / "3d.h5ad", spatial_cols=3))
    assert three_d["coordinates"] == ["spatial"]
    assert three_d["checks"] == []

    dense = summarize(make_h5ad(tmp_path / "dense.h5ad", dense=True))
    assert dense["checks"] == []
    assert dense["nnz"] > 0

    neg = summarize(make_h5ad(tmp_path / "neg.h5ad", negative=True))
    assert any(c["check"] == "expression" and c["level"] == "error" for c in neg["checks"])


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
