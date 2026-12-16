"""The sanity scan of an upload and the store migration (T15, T16 of designs/qc-and-normalization.org)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import anndata
import httpx
import numpy as np

from singlomers_web.app import create_app
from singlomers_web.samples import format_sample
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from tests.conftest import make_h5ad

# The schema of a store of the first release: no parent, no provenance, no sanity reports, no classifier column.
LEGACY_SCHEMA = """
CREATE TABLE samples (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, conversion TEXT,
  bytes INTEGER NOT NULL, cells INTEGER NOT NULL, genes INTEGER NOT NULL,
  summary TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL REFERENCES samples(id),
  model TEXT NOT NULL, task TEXT NOT NULL, arguments TEXT NOT NULL, input TEXT NOT NULL,
  form TEXT, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, status INTEGER, error TEXT,
  cells INTEGER, request_bytes INTEGER, output_bytes INTEGER, object_prefix TEXT,
  wait_seconds REAL NOT NULL DEFAULT 0, request_seconds REAL, derive_seconds REAL,
  created_at TEXT NOT NULL, finished_at TEXT);
"""
OLD_SUMMARY = {
    "cells": 10,
    "genes": 5,
    "nnz": 50,
    "checks": [{"check": "normalization", "level": "warning", "action": "normalize", "message": "raw"}],
}


def test_legacy_store_upgrades_and_old_rows_stay_readable(tmp_path: Path) -> None:
    """T16: the ALTER statements run 1 time, and a run with input.normalize stays readable."""
    path = tmp_path / "web.db"
    db = sqlite3.connect(path)
    db.executescript(LEGACY_SCHEMA)
    db.execute(
        "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("s1", "old.h5ad", "h5ad", None, 100, 10, 5, json.dumps(OLD_SUMMARY), "2026-12-01T00:00:00+00:00"),
    )
    db.execute(
        "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("s1", "m", "embedding", "{}", json.dumps({"normalize": True}), "done", "2026-12-01T00:00:00+00:00"),
    )
    db.commit()
    db.close()
    for _ in range(2):  # the second open finds each column and runs no ALTER
        store = Store(path)
        try:
            sample_columns = {r["name"] for r in store.all("PRAGMA table_info(samples)")}
            run_columns = {r["name"] for r in store.all("PRAGMA table_info(runs)")}
            job_columns = {r["name"] for r in store.all("PRAGMA table_info(training_jobs)")}
            assert {"parent_sample_id", "preprocessing"} <= sample_columns
            assert {"sanity_report", "classifier_id"} <= run_columns
            assert "sanity_report" in job_columns
            row = store.one("SELECT * FROM samples WHERE id = ?", "s1")
            sample = format_sample(store, row)
            assert sample["summary"]["checks"][0]["code"] == "normalization"
            assert sample["parent_sample_id"] is None
            assert sample["preprocessing"] is None
            assert sample["runs"] == 1
            run = store.one("SELECT * FROM runs WHERE sample_id = ?", "s1")
            assert json.loads(run["input"]) == {"normalize": True}
        finally:
            store.close()


async def test_upload_caches_the_scan(tmp_path: Path) -> None:
    """T15: an upload with NaN in X is flagged, and the scale and the raw layers are cached in the row."""
    path = make_h5ad(tmp_path / "nan.h5ad")
    adata = anndata.read_h5ad(path)
    adata.layers["counts"] = np.round(np.expm1(adata.X.toarray()) * 10).astype(np.float32)
    adata.X.data[0] = np.nan
    adata.write_h5ad(path)
    settings = Settings(data_dir=tmp_path / "data")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            response = await client.put(
                "/api/samples?name=nan.h5ad", content=path.read_bytes(), headers={"content-type": "application/x-hdf5"}
            )
            assert response.status_code == 200, response.text
            sample = response.json()
            summary = sample["summary"]
            assert any(c["code"] == "expression_finite" and c["level"] == "error" for c in summary["checks"])
            assert summary["raw_layers"] == ["counts"]
            assert summary["detected_scale"]
            assert "ids" not in summary["stats"]["gene_id_stats"]
            listed = (await client.get("/api/samples")).json()
            assert listed[0]["summary"]["raw_layers"] == ["counts"]
