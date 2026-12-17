"""Tests for GET /api/runs/{id}/{agent,report.md,records.jsonl} (designs/agent-mcp.org, T3, T4, T26)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from singlomers_web.app import create_app
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake
from tests.test_agent_format import _done_run


def _lines(response: httpx.Response) -> tuple[dict, list[dict]]:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    rows = [json.loads(line) for line in response.text.splitlines()]
    return rows[0]["_meta"], rows[1:]


@pytest.fixture
async def runs(tmp_path: Path):
    h5ad = make_h5ad(tmp_path / "s.h5ad", cells=60, genes=8)
    settings = Settings(data_dir=tmp_path / "data", switchyard_url="https://switchyard.test", key="wk-key")
    app = create_app(settings, transport=httpx.ASGITransport(app=make_fake(key="wk-key", aliases=("cifm-test",))))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            sample = (
                await api.put(
                    "/api/samples?name=s.h5ad",
                    content=h5ad.read_bytes(),
                    headers={"Content-Type": "application/x-hdf5"},
                )
            ).json()
            emb = await _done_run(api, sample["id"], "embedding")
            sim = await _done_run(api, sample["id"], "simulation")
            yield api, settings, emb, sim


async def test_t3_t26_served_digest_rebuilds_once_with_the_state_of_now(runs) -> None:
    api, settings, emb, _sim = runs
    path = settings.data_dir / "runs" / str(emb) / "agent.json"
    path.unlink()  # a run of before this change: no agent.json
    (settings.data_dir / "runs" / str(emb) / "pca_var.npy").unlink()
    answers = await asyncio.gather(*(api.get(f"/api/runs/{emb}/agent") for _ in range(4)))
    assert {a.status_code for a in answers} == {200}
    assert path.is_file()
    digest = answers[0].json()
    assert digest["run"]["state"] == "done"  # T26: the run block of read time
    assert digest["run"]["timings_seconds"]["derive"] is not None
    assert digest["embedding"]["dimensions"]["pca_components"] == 0  # no pca_var.npy: the fallback
    assert "state" not in json.loads(path.read_text())["run"]
    report = await api.get(f"/api/runs/{emb}/report.md")
    assert report.status_code == 200 and report.headers["content-type"].startswith("text/markdown")
    assert "| state | done |" in report.text
    assert (await api.get("/api/runs/999/agent")).status_code == 404


async def test_post_clusters_refreshes_the_digest(runs) -> None:
    api, settings, emb, _sim = runs
    answer = await api.post(f"/api/runs/{emb}/clusters", json={"resolution": 0.5}, headers={"X-Singlomers-Web": "1"})
    assert answer.status_code == 200, answer.text
    digest = (await api.get(f"/api/runs/{emb}/agent")).json()
    assert digest["embedding"]["clustering"]["resolution"] == 0.5


async def test_t4_records_of_cells_and_genes(runs) -> None:
    api, _settings, emb, sim = runs
    meta, rows = _lines(await api.get(f"/api/runs/{emb}/records.jsonl?cluster=0&limit=5&sort=umap_1:desc"))
    assert meta["scope"] == "cells" and meta["returned"] == len(rows) <= 5
    assert meta["total_matching"] >= len(rows)
    assert all(r["cluster"] == 0 for r in rows)
    assert [r["umap_1"] for r in rows] == sorted((r["umap_1"] for r in rows), reverse=True)

    # a gene by symbol and by ID, a section, an obs filter and a box
    query = "genes=SYM1,ENSG00000000002&section=section_0&obs_filter=cell_type:type_1&bbox=0,0,500,500&limit=500"
    meta, rows = _lines(await api.get(f"/api/runs/{emb}/records.jsonl?{query}"))
    assert rows and all(r["section"] == "section_0" for r in rows)
    assert all(r["obs:cell_type"] == "type_1" for r in rows)
    assert {"gene:ENSG00000000001", "gene:ENSG00000000002"} <= set(rows[0])

    # genes of 1 cluster: the fields that the digest leaves out (open question 32)
    meta, rows = _lines(await api.get(f"/api/runs/{emb}/records.jsonl?scope=genes&cluster=1&limit=3"))
    assert meta["sort"] is None and len(rows) == 3
    assert {"log2_fc", "pct_in", "pct_out", "mean_log1p_in"} <= set(rows[0])
    assert [r["log2_fc"] for r in rows] == sorted((r["log2_fc"] for r in rows), reverse=True)

    # simulation: genes by default, sorted by r_model; and the cells
    meta, rows = _lines(await api.get(f"/api/runs/{sim}/records.jsonl?limit=4&offset=2"))
    assert meta["scope"] == "genes" and meta["offset"] == 2 and meta["total_matching"] == 8
    assert {"r_model", "r_baseline", "delta_r", "mean"} <= set(rows[0])
    meta, rows = _lines(await api.get(f"/api/runs/{sim}/records.jsonl?scope=cells&min_cell_r=-1&sort=cell_r:desc"))
    assert {"cell_r", "neighbours", "x", "y"} <= set(rows[0])
    meta, rows = _lines(await api.get(f"/api/runs/{sim}/records.jsonl?sort=symbol:desc&limit=2"))
    assert [r["symbol"] for r in rows] == ["SYM7", "SYM6"]


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ("limit=501", "limit must be 1..500"),
        ("limit=0", "limit must be 1..500"),
        ("limit=x", "limit is not a number"),
        ("bbox=1,2,3", "bbox is"),
        ("obs_filter=nocolon", "obs_filter is"),
        ("scope=tissue", "scope must be"),
        ("sort=nofield:asc", "sort is"),
        ("min_confidence=0.5", "confidence is not a field"),
        ("genes=NOPE", "unknown gene"),
        ("obs_filter=missing:x", "unknown obs column"),
    ],
)
async def test_t4_records_refuse_a_query_that_is_not_valid(runs, query: str, message: str) -> None:
    api, _settings, emb, _sim = runs
    answer = await api.get(f"/api/runs/{emb}/records.jsonl?{query}")
    assert answer.status_code == 400
    assert message in answer.json()["error"]
