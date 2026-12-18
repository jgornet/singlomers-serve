"""Unit tests for singlomers-worker CLI (T14 of designs/web-runtime.org)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import anndata
import httpx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse

from singlomers_web import derive, worker_cli


class FakeSignerTransport(httpx.BaseTransport):
    """In-memory mock for Go's :8081 internal signer + S3 presigned URLs, enforcing attempt prefix scope."""

    def __init__(self, job_id: str, attempt: int, token: str):
        self.job_id = job_id
        self.attempt = attempt
        self.token = token
        self.objects: dict[tuple[str, str], bytes] = {}
        self.multipart: dict[str, tuple[str, str, dict[int, bytes]]] = {}
        self.mp_counter = 0
        self.multipart_completed = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/spec.json":
            return httpx.Response(200, content=self.objects[("spec", "spec.json")])
        if path == f"/internal/jobs/{self.job_id}/sign":
            if request.headers.get("Authorization") != f"Bearer {self.token}":
                return httpx.Response(403, json={"error": "bad token"})
            body = json.loads(request.content)
            bucket, op, key = body["bucket"], body["op"], body["key"]
            gen_prefix = f"gen/j{self.job_id}-a{self.attempt}/"
            job_prefix = f"cpu-jobs/{self.job_id}/a{self.attempt}/"
            if op in ("PUT", "MP_INIT", "MP_PART"):
                if not (key.startswith(gen_prefix) or key.startswith(job_prefix)):
                    return httpx.Response(403, json={"error": f"out of scope: {key}"})
            if op == "MP_INIT":
                self.mp_counter += 1
                uid = f"mp-{self.mp_counter}"
                self.multipart[uid] = (bucket, key, {})
                return httpx.Response(200, json={"upload_id": uid})
            if op == "MP_PART":
                uid = body["upload_id"]
                pn = body["part_number"]
                return httpx.Response(200, json={"url": f"http://s3.local/mp/{uid}/{pn}"})
            return httpx.Response(200, json={"url": f"http://s3.local/obj/{bucket}/{key}"})

        if path == f"/internal/jobs/{self.job_id}/multipart/complete":
            body = json.loads(request.content)
            uid = body["upload_id"]
            bucket, key, parts = self.multipart.pop(uid)
            joined = b"".join(parts[p["part_number"]] for p in sorted(body["parts"], key=lambda x: x["part_number"]))
            self.objects[(bucket, key)] = joined
            self.multipart_completed += 1
            return httpx.Response(200, json={"ok": True})

        if path.startswith("/mp/"):
            _, _, uid, pn = path.split("/", 3)
            self.multipart[uid][2][int(pn)] = request.content
            return httpx.Response(200, headers={"ETag": f'"{pn}"'})

        if path.startswith("/obj/"):
            _, _, bucket, key = path.split("/", 3)
            if request.method == "PUT":
                self.objects[(bucket, key)] = request.content
                return httpx.Response(200)
            if request.method == "GET":
                if (bucket, key) not in self.objects:
                    return httpx.Response(404)
                return httpx.Response(200, content=self.objects[(bucket, key)])

        return httpx.Response(404)


def _sample_h5ad_bytes(tmp_path: Path) -> bytes:
    x = scipy.sparse.csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=np.float32))
    obs = pd.DataFrame({"cell type with spaces": ["T", "B"], "score": [0.5, 1.5]}, index=["c0", "c1"])
    var = pd.DataFrame({"ensembl": ["ENSG1", "ENSG2", "ENSG3"]}, index=["SYM1", "SYM2", "SYM3"])
    adata = anndata.AnnData(X=x, obs=obs, var=var)
    adata.obsm["spatial"] = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    p = tmp_path / "sample.h5ad"
    adata.write_h5ad(p)
    return p.read_bytes()


def test_t14_all_12_runtime_job_kinds_zero_db_and_multipart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Block sqlite3.connect during all 12 runtime job kinds to assert 0 DB connections.
    def _forbid_db(*args, **kwargs):
        raise AssertionError("runtime job must not open any database connection")

    monkeypatch.setattr(sqlite3, "connect", _forbid_db)

    h5_bytes = _sample_h5ad_bytes(tmp_path)
    job_id = "11111111-1111-1111-1111-111111111111"
    tr = FakeSignerTransport(job_id, 1, "secret-tok")
    cli = httpx.Client(transport=tr)

    # Seed inputs in fake S3.
    tr.objects[("singlomers-gke", "uri-staging/up1")] = h5_bytes
    tr.objects[("singlomers-gke", "samples/s1/sample.h5ad")] = h5_bytes
    tr.objects[("singlomers-gke", "uri-staging/sk1")] = b"SKOPS_VALID_BYTES"
    tr.objects[("singlomers-gke-hot", "gen/prior1/manifest.json")] = json.dumps(
        {
            "version": 1,
            "kind": "run",
            "files": {"umap_1.bin": "gen/prior1/umap_1.bin", "graph.npz": "gen/prior1/graph.npz"},
        }
    ).encode()

    specs: list[dict] = [
        {"kind": "ingest", "staging_key": "uri-staging/up1"},
        {"kind": "preprocess", "staging_key": "samples/s1/sample.h5ad"},
        {"kind": "preprocess_dry_run", "input_key": "samples/s1/sample.h5ad"},
        {"kind": "derive_run", "cells": 2},
        {"kind": "derive_batch", "cells": 2},
        {"kind": "recluster", "prior_generation": "prior1", "resolution": 0.8, "cells": 2},
        {"kind": "batch_recluster", "prior_generation": "prior1", "resolution": 1.2, "cells": 2},
        {"kind": "annotated", "mock_payload_bytes": 64},
        {"kind": "batch_annotated", "mock_payload_bytes": 128},  # exercises multipart upload below
        {"kind": "validate_skops", "staging_key": "uri-staging/sk1"},
        {"kind": "build_request", "training_job_id": 7, "sample_ids": ["s1"]},
        {"kind": "cpu_fit", "training_job_id": 7},
    ]
    assert {s["kind"] for s in specs} == worker_cli.RUNTIME_JOB_KINDS

    for s in specs:
        full_spec = {
            "job_id": job_id,
            "attempt": 1,
            "gcs_bucket": "singlomers-gke-hot",
            "wasabi_bucket": "singlomers-gke",
            **s,
        }
        tr.objects[("spec", "spec.json")] = json.dumps(full_spec).encode()
        rc = worker_cli.run_job(
            "http://s3.local/spec.json",
            "http://signer.local",
            job_id,
            "secret-tok",
            client=cli,
            multipart_threshold=100,
            multipart_part_size=50,
        )
        assert rc == 0
        res = json.loads(tr.objects[("singlomers-gke-hot", f"cpu-jobs/{job_id}/a1/result.json")])
        assert res["status"] == "ok", (s["kind"], res)
        assert res["attempt"] == 1
        if s["kind"] == "recluster":
            man = json.loads(tr.objects[("singlomers-gke-hot", f"gen/j{job_id}-a1/manifest.json")])
            assert man["files"]["umap_1.bin"] == "gen/prior1/umap_1.bin"
            assert man["files"]["cluster.bin"] == f"gen/j{job_id}-a1/cluster.bin"
        if s["kind"] == "ingest":
            sm = json.loads(tr.objects[("singlomers-gke-hot", f"gen/j{job_id}-a1/columns/manifest.json")])
            assert "cell type with spaces" in sm["obs"]
            assert sm["obs"]["cell type with spaces"]["key"].endswith(".bin")
            assert res["promotions"][0]["target_key"].startswith("samples/")

    assert tr.multipart_completed >= 1

    # Typed BadSample error exits 0 and writes retryable=False with http_code=400.
    tr.objects[("singlomers-gke", "uri-staging/empty")] = b""
    tr.objects[("spec", "spec.json")] = json.dumps(
        {"job_id": job_id, "attempt": 1, "kind": "validate_skops", "staging_key": "uri-staging/empty"}
    ).encode()
    assert worker_cli.run_job("http://s3.local/spec.json", "http://signer.local", job_id, "secret-tok", client=cli) == 0
    err_res = json.loads(tr.objects[("singlomers-gke-hot", f"cpu-jobs/{job_id}/a1/result.json")])
    assert err_res["status"] == "error" and err_res["http_code"] == 400 and err_res["retryable"] is False


def test_t14_derive_simulation_accepts_superset_and_precutover_outputs(tmp_path: Path) -> None:
    measured = scipy.sparse.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0], [2.0, 1.0]], dtype=np.float32))
    positions = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    csc = tmp_path / "X.csc"
    csc.mkdir()
    inputs = derive.DeriveInputs(
        ids=["ENSG1", "ENSG2"],
        index_ids=["SYM1", "SYM2"],
        positions=positions,
        csc=csc,
        measured=measured,
    )

    # Case 1: post-cutover superset output carries original var.index ("SYM1", "SYM2").
    run1 = tmp_path / "run_superset"
    run1.mkdir()
    out1 = anndata.AnnData(X=measured.toarray(), var=pd.DataFrame(index=["SYM1", "SYM2"]))
    out1.layers["step_1"] = measured.toarray()
    out1.layers["step_2"] = measured.toarray()
    out1.write_h5ad(run1 / "output.h5ad")
    view1 = derive.derive_simulation(run1, inputs, radius=2.0)
    assert len(view1["steps"]) == 2

    # Case 2: retried pre-cutover output carries selected gene_key ("ENSG1", "ENSG2").
    run2 = tmp_path / "run_precutover"
    run2.mkdir()
    out2 = anndata.AnnData(X=measured.toarray(), var=pd.DataFrame(index=["ENSG1", "ENSG2"]))
    out2.write_h5ad(run2 / "output.h5ad")
    view2 = derive.derive_simulation(run2, inputs, radius=2.0)
    assert "scores" in view2 and view2["scores"]["cells"] == 3


def test_t14_offline_backfill_samples_runs_and_reclustered_batches(tmp_path: Path) -> None:
    db_path = tmp_path / "web.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE samples (id TEXT PRIMARY KEY);
        CREATE TABLE runs (id INTEGER PRIMARY KEY, task TEXT, state TEXT);
        CREATE TABLE batches (id INTEGER PRIMARY KEY, task TEXT, state TEXT);
        INSERT INTO samples VALUES ('s1');
        INSERT INTO runs VALUES (1, 'embedding', 'done');
        INSERT INTO batches VALUES (10, 'embedding', 'done');
        """
    )
    conn.commit()
    conn.close()

    data_dir = tmp_path / "data"
    (data_dir / "samples" / "s1").mkdir(parents=True)
    (data_dir / "samples" / "s1" / "sample.h5ad").write_bytes(_sample_h5ad_bytes(tmp_path))
    (data_dir / "runs" / "1").mkdir(parents=True)
    (data_dir / "runs" / "1" / "view.json").write_text('{"cells":2}')
    (data_dir / "batches" / "10").mkdir(parents=True)
    (data_dir / "batches" / "10" / "view.json").write_text('{"cells":2}')
    (data_dir / "batches" / "10" / "cluster.bin").write_bytes(b"\x00\x00\x00\x00")

    uploaded: dict[str, bytes] = {}

    class FakeGCS:
        def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:
            uploaded[Key] = Body

    c1 = worker_cli.backfill_offline(db_path, data_dir, FakeGCS(), "singlomers-gke-hot")
    assert c1 == {"samples": 1, "runs": 1, "batches": 1}
    assert "gen/backfill-sample-s1/columns/manifest.json" in uploaded
    assert "gen/backfill-run-1/manifest.json" in uploaded
    assert "gen/backfill-batch-10/manifest.json" in uploaded

    # Simulate a batch recluster updating only cluster.bin after initial pre-seed -> delta backfill catches it.
    cutoff = time.time() + 0.05
    time.sleep(0.1)
    (data_dir / "batches" / "10" / "cluster.bin").write_bytes(b"\x01\x00\x00\x00")
    c2 = worker_cli.backfill_offline(db_path, data_dir, FakeGCS(), "singlomers-gke-hot", changed_since=cutoff)
    assert c2 == {"samples": 0, "runs": 0, "batches": 1}
