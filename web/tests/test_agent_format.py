"""Tests for the agent formats of a run: agent.json and report.md (designs/agent-mcp.org, T1-T3, T23, T26)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from singlomers_web import agent_format as af
from singlomers_web.app import create_app
from singlomers_web.derive import clusters_again, write_digest_or_log
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake


async def _done_run(api: httpx.AsyncClient, sample_id: str, task: str) -> int:
    created = await api.post(
        "/api/runs",
        json={
            "sample_id": sample_id,
            "model": "cifm-test",
            "task": task,
            "arguments": {"radius": 200, "min_cells_per_sample": 1},
            "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False, "sample_key": "tissue"},
        },
    )
    assert created.status_code == 201, created.text
    rid = created.json()["id"]
    for _ in range(1800):
        run = (await api.get(f"/api/runs/{rid}")).json()
        if run["state"] in ("done", "failed"):
            break
        await asyncio.sleep(0.05)
    assert run["state"] == "done", run.get("error")
    return rid


async def test_t1_t2_t26_embedding_and_simulation_digests(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "s.h5ad", cells=60, genes=8)
    data = tmp_path / "data"
    settings = Settings(data_dir=data, switchyard_url="https://switchyard.test", key="wk-key")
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
        store = app.state.store

        # T1: the digest of an embedding, written by derive()
        path = data / "runs" / str(emb) / "agent.json"
        digest = json.loads(path.read_text())
        assert digest["schema"] == af.AGENT_RUN_SCHEMA
        assert len(path.read_bytes()) <= af.MAX_AGENT_JSON_BYTES
        assert "state" not in digest["run"] and "timings_seconds" not in digest["run"]  # T26: open question 30
        assert (data / "runs" / str(emb) / "pca_var.npy").is_file()
        payload = digest["embedding"]
        assert payload["dimensions"]["cells"] == 60
        assert payload["dimensions"]["pca_components"] >= 2
        clustering = payload["clustering"]
        assert clustering["cluster_count"] == 3 and len(clustering["clusters"]) == 3
        assert "truncated" not in digest
        for item in clustering["clusters"]:
            assert item["spatial"]["centroid_xy"] is None  # sample_key: no global centroid (open question 19)
            assert item["spatial"]["top_sections"]
            assert 1 <= len(item["top_genes"]) <= 8
            for gene in item["top_genes"]:
                assert set(gene) == {"gene", "log2_fc", "pct_in"}  # T26: open questions 32 and 37
                assert gene["gene"].startswith("SYM")
        assert sum(c["cells"] for c in clustering["clusters"]) == 60
        assert set(clustering["nmi_by_obs"]) <= {"cell_type", "tissue"}

        # The digest follows a new Leiden resolution.
        assert clustering["resolution"] == 1.0
        clusters_again(data / "runs" / str(emb), 2.0, settings, store, emb)
        assert json.loads(path.read_text())["embedding"]["clustering"]["resolution"] == 2.0

        # T2: the digest of a simulation, and report.md
        sim_digest = json.loads((data / "runs" / str(sim) / "agent.json").read_text())
        assert (data / "runs" / str(sim) / "columns" / "baseline_cell_r.bin").is_file()
        sim_payload = sim_digest["simulation"]
        assert sim_payload["graph"]["radius"] == 200.0
        assert (
            sim_payload["scores"]["gene_pearson_r"]["evaluated_genes"]
            + sim_payload["scores"]["gene_pearson_r"]["nan_genes"]
            == 8
        )
        assert [r["neighbors"] for r in sim_payload["cell_r_by_neighbor_regime"]] == ["1..5", "6..20", "gt_20"]
        assert "tissue" in {g["obs"] for g in sim_payload["cell_r_by_obs"]}
        report = af.render_run_markdown(sim_digest)
        assert report.startswith(f"# Run {sim}: simulation of s.h5ad")
        assert len(report.encode()) <= af.MAX_REPORT_MD_BYTES


def _big_embedding_digest(clusters: int, name_len: int) -> dict:
    name = "g" * name_len
    items = [
        {
            "cluster": str(c),
            "cells": 10,
            "fraction": 0.01,
            "spatial": {"same_cluster_spatial_15nn_median": 0.5, "centroid_xy": None, "bbox_xy": None},
            "umap_centroid": [0.0, 0.0],
            "top_genes": [{"gene": f"{name}{g}", "log2_fc": 1.0, "pct_in": 0.5} for g in range(8)],
            "top_obs": [{"obs": name, "mode": name, "purity": 1.0} for _ in range(3)],
        }
        for c in range(min(clusters, 32))
    ]
    return {
        "schema": af.AGENT_RUN_SCHEMA,
        "run": {"id": 1, "task": "embedding"},
        "sample": {"id": "s", "name": name, "cells": 10 * clusters, "genes": 8},
        "arguments": {},
        "sanity": {"passed": True, "warning_count": 0, "warnings": []},
        "anomalies": [],
        "artifacts": {"agent": {"digest_json": "/api/runs/1/agent"}},
        "embedding": {
            "dimensions": {"cells": 10 * clusters},
            "clustering": {
                "cluster_count": clusters,
                "clusters": items,
                "nmi_by_obs": {name + str(i): 0.1 for i in range(4)},
                "omitted_clusters": max(0, clusters - 32),
                "omitted_cells": 10 * max(0, clusters - 32),
            },
        },
    }


@pytest.mark.parametrize(("clusters", "name_len"), [(14, 10), (40, 30), (40, 120)])
def test_t23_trim_holds_the_cap_and_the_counts(clusters: int, name_len: int) -> None:
    digest = af.enforce_digest_budget(_big_embedding_digest(clusters, name_len))
    assert af.digest_bytes(digest) <= af.MAX_AGENT_JSON_BYTES
    if "embedding" in digest:
        cl = digest["embedding"]["clustering"]
        assert len(cl["clusters"]) + cl["omitted_clusters"] == clusters
        assert sum(c["cells"] for c in cl["clusters"]) + cl["omitted_cells"] == 10 * clusters
    else:
        assert digest["truncated"] is True and set(digest) == {
            "schema",
            "run",
            "sample",
            "anomalies",
            "artifacts",
            "truncated",
        }


def test_t23_marker_genes_and_markdown_escape() -> None:
    lfc = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    pct = np.array([0.01, 0.5, 0.5, 0.01, 0.5])
    mean = np.array([1.0, 1.0, 1.0, 0.0, 1.0])
    # genes with pct_in >= 0.05 first, by fold change; then the other expressed genes
    assert af.top_marker_genes(lfc, pct, mean, count=4).tolist() == [1, 2, 4, 0]
    assert af.md_cell("a|b\nc`d") == "a\\|b c'd"
    assert af.sanitize_label("x\x00\x1fy" + "z" * 200) == ("x y" + "z" * 200)[:120]


def test_t23_digest_fault_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(data_dir=tmp_path)
    folder = tmp_path / "runs" / "7"
    folder.mkdir(parents=True)
    (folder / "agent.json").write_text("{}")  # a stale digest of an older resolution

    def boom(*_args):
        raise ValueError("broken input")

    monkeypatch.setattr(af, "write_run_agent_digest", boom)
    write_digest_or_log(settings, None, 7)  # no exception for the caller
    assert not (folder / "agent.json").exists()


def test_t26_run_block_of_read_time() -> None:
    row = {"state": "done", "finished_at": "2026-12-17T00:00:00", "wait_seconds": 1.0, "request_seconds": 2.0}
    row["derive_seconds"] = 3.0
    assert af.run_block(row) == {
        "state": "done",
        "finished_at": "2026-12-17T00:00:00",
        "timings_seconds": {"wait": 1.0, "request": 2.0, "derive": 3.0},
    }


@pytest.mark.parametrize("classes", [1, 60])
def test_t3_classification_payload_one_class_and_many(tmp_path: Path, classes: int) -> None:
    rng = np.random.default_rng(3)
    cells = 400
    scores = rng.dirichlet(np.ones(classes), size=cells).astype(np.float32)
    labels = np.array([f"class|{k}\n" for k in range(classes)])
    (tmp_path / "columns").mkdir()
    np.savez(tmp_path / "output.npz", scores=scores, labels=labels)
    order = np.sort(scores, axis=1)
    pred = scores.argmax(axis=1).astype("<u2")
    conf = order[:, -1].astype("<f4")
    margin = (order[:, -1] - (order[:, -2] if classes > 1 else 0)).astype("<f4")
    for name, values in (("pred_class", pred), ("confidence", conf), ("margin", margin)):
        values.tofile(tmp_path / "columns" / f"{name}.bin")
    import pandas as pd

    obs = pd.DataFrame({"region": rng.choice(["a", "b"], cells)})
    xy = rng.uniform(0, 100, (cells, 2)).astype(np.float32)
    run = {"classifier_id": None, "model": "cifm-test"}
    payload, _ = af.classification_payload(Settings(data_dir=tmp_path), run, {}, tmp_path, xy, obs, None, None)
    assert payload["classifier"]["class_count"] == classes
    assert len(payload["per_class"]) == min(classes, 48)
    assert all("\n" not in c["label"] for c in payload["per_class"])  # sanitized dataset strings
    assert payload["auto_obs_comparisons"] == []
    if classes == 1:
        assert payload["top_confusion_boundaries"] == []
    else:
        assert 1 <= len(payload["top_confusion_boundaries"]) <= 10
    digest = af.enforce_digest_budget(
        {
            "schema": af.AGENT_RUN_SCHEMA,
            "run": {},
            "sample": {},
            "arguments": {},
            "anomalies": [],
            "artifacts": {},
            "sanity": {"warnings": []},
            "classification": payload,
        }
    )
    assert af.digest_bytes(digest) <= af.MAX_AGENT_JSON_BYTES


def test_t6_training_digest_keeps_the_last_milestone_and_the_cap(tmp_path: Path) -> None:
    from singlomers_web.store import Store

    store = Store(tmp_path / "web.db")
    history = [{"epoch": i, "val_spearman": 0.1 + i / 100, "preempted": i in (7, 21)} for i in range(40)]
    als = {"reconstruction": {"overall": {"trained_spearman": 0.61, "base_spearman": 0.52}}, "blob": "x" * 9000}
    row = {
        "id": 3,
        "name": "als\\x00-run",
        "recipe": "als-finetune",
        "base_model": "cifm-test",
        "state": "done",
        "sample_ids": "[]",
        "hyperparams": json.dumps({"max_gpu_seconds": 3600}),
        "progress": json.dumps({"epoch": 39, "epochs": 40, "history": history}),
        "metrics": json.dumps({"history": history, "als_eval": als}),
        "sanity_report": None,
        "preemptions": 2,
        "recoveries": 2,
    }
    digest = af.build_training_agent_digest(store, row)
    assert digest["schema"] == af.AGENT_TRAINING_SCHEMA and digest["classifier_id"] is None
    assert len(json.dumps(digest).encode()) <= af.MAX_AGENT_TRAINING_BYTES
    assert digest["eval_summary"]["als_spearman_delta"] == 0.09
    assert "als_eval" not in digest["eval_summary"] and digest["truncated"] is True  # the first cut
    milestones = digest["progress_summary"]["milestones"]
    assert milestones[-1]["epoch"] == 39 and {7, 21} <= {m["epoch"] for m in milestones}
    assert len(milestones) <= 12


async def test_t5_compact_samples(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "s.h5ad", cells=30, genes=8)
    raw = make_h5ad(tmp_path / "raw.h5ad", cells=30, genes=8, raw_counts=True, seed=9)
    app = create_app(Settings(data_dir=tmp_path / "data"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            hdr = {"Content-Type": "application/x-hdf5"}
            put = await api.put("/api/samples?name=s.h5ad&compact=1", content=h5ad.read_bytes(), headers=hdr)
            assert put.status_code in (200, 201), put.text
            assert "preview" not in put.json()["summary"] and put.json()["ready_for_inference"] is True
            raw_put = await api.put("/api/samples?name=raw.h5ad&compact=1", content=raw.read_bytes(), headers=hdr)
            assert raw_put.json()["ready_for_inference"] is False and raw_put.json()["needs_preprocess"] is True
            full = (await api.get("/api/samples")).json()
            assert all("preview" in s["summary"] for s in full)
            compact = (await api.get("/api/samples?compact=1")).json()
            assert all("preview" not in s["summary"] for s in compact)
            one = (await api.get(f"/api/samples/{put.json()['id']}?compact=1")).json()
            assert "preview" not in one["summary"] and one["needs_preprocess"] is False
            assert len(json.dumps(compact)) < len(json.dumps(full))
