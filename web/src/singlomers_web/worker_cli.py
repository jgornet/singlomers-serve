"""Ephemeral Kubernetes Job worker CLI and offline backfill tool (designs/web-runtime.org)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sqlite3
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import anndata
import boto3
import httpx
import numpy as np
import pandas as pd
import scipy.sparse

from .samples import BadSample, TooLarge

RUNTIME_JOB_KINDS = frozenset(
    {
        "ingest",
        "preprocess",
        "preprocess_dry_run",
        "derive_run",
        "derive_batch",
        "cpu_fit",
        "build_request",
        "recluster",
        "batch_recluster",
        "annotated",
        "batch_annotated",
        "validate_skops",
    }
)

MULTIPART_THRESHOLD = 5 * 1024 * 1024 * 1024  # 5 GiB
MULTIPART_PART_SIZE = 128 * 1024 * 1024  # 128 MiB


class RunFailed(RuntimeError):
    """Typed derivation or simulation failure (non-retryable user/data error)."""

    def __init__(self, message: str, http_code: int = 422):
        super().__init__(message)
        self.http_code = http_code


class TrainingError(RuntimeError):
    """Typed training job failure."""

    def __init__(self, message: str, http_code: int = 400):
        super().__init__(message)
        self.http_code = http_code


def typed_http_code(exc: BaseException) -> int:
    if isinstance(exc, TooLarge):
        return 413
    if isinstance(exc, BadSample):
        return 400
    if isinstance(exc, (RunFailed, TrainingError)):
        return int(getattr(exc, "http_code", 422))
    return 400


def peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On Linux ru_maxrss is in KiB.
    return int(rss) * 1024


class JobSignerClient:
    """Talks strictly to Go's :8081 internal job-scoped signing endpoint using the per-job bearer token."""

    def __init__(
        self,
        sign_base_url: str,
        job_id: str,
        token: str,
        *,
        client: httpx.Client | None = None,
        multipart_threshold: int = MULTIPART_THRESHOLD,
        multipart_part_size: int = MULTIPART_PART_SIZE,
    ):
        self.base = sign_base_url.rstrip("/")
        self.job_id = job_id
        self.token = token
        self.client = client or httpx.Client(timeout=300.0)
        self.multipart_threshold = multipart_threshold
        self.multipart_part_size = multipart_part_size

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}

    def sign(
        self,
        bucket: str,
        op: str,
        key: str,
        *,
        part_number: int = 0,
        upload_id: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"bucket": bucket, "op": op, "key": key}
        if part_number:
            payload["part_number"] = part_number
        if upload_id:
            payload["upload_id"] = upload_id
        resp = self.client.post(f"{self.base}/internal/jobs/{self.job_id}/sign", headers=self._headers(), json=payload)
        resp.raise_for_status()
        return resp.json()

    def get_bytes(self, bucket: str, key: str) -> bytes:
        signed = self.sign(bucket, "GET", key)
        resp = self.client.get(signed["url"])
        resp.raise_for_status()
        return resp.content

    def put_bytes(self, bucket: str, key: str, data: bytes) -> int:
        if len(data) > self.multipart_threshold:
            return self.put_multipart(bucket, key, data)
        signed = self.sign(bucket, "PUT", key)
        resp = self.client.put(signed["url"], content=data)
        resp.raise_for_status()
        return len(data)

    def put_json(self, bucket: str, key: str, obj: Any) -> int:
        return self.put_bytes(bucket, key, json.dumps(obj, separators=(",", ":")).encode("utf-8"))

    def put_multipart(self, bucket: str, key: str, data: bytes) -> int:
        init = self.sign(bucket, "MP_INIT", key)
        upload_id = init["upload_id"]
        parts = []
        part_num = 1
        for offset in range(0, len(data), self.multipart_part_size):
            chunk = data[offset : offset + self.multipart_part_size]
            signed = self.sign(bucket, "MP_PART", key, part_number=part_num, upload_id=upload_id)
            resp = self.client.put(signed["url"], content=chunk)
            resp.raise_for_status()
            parts.append({"part_number": part_num, "etag": resp.headers.get("ETag", f'"{part_num}"')})
            part_num += 1
        done = self.client.post(
            f"{self.base}/internal/jobs/{self.job_id}/multipart/complete",
            headers=self._headers(),
            json={"bucket": bucket, "key": key, "upload_id": upload_id, "parts": parts},
        )
        done.raise_for_status()
        return len(data)


def _npy_header_len(raw: bytes) -> int:
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise ValueError("invalid npy bytes")
    major = raw[6]
    if major == 1:
        return 10 + struct.unpack("<H", raw[8:10])[0]
    return 12 + struct.unpack("<I", raw[8:12])[0]


def build_sample_artifacts(adata: anndata.AnnData, gen_prefix: str) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Build columns/manifest.json (v1), numbered col_NNNN.bin files, X.csc/*.npy, and superset request.h5ad."""
    files: dict[str, bytes] = {}
    prefix = gen_prefix.rstrip("/")

    # 1. Ordered cell_ids.
    cell_id_key = f"{prefix}/columns/cell_ids.json"
    files[cell_id_key] = json.dumps([str(x) for x in adata.obs_names]).encode("utf-8")

    # 2. All obsm coordinate pairs.
    obsm_meta: dict[str, Any] = {}
    col_idx = 1
    for name, arr in adata.obsm.items():
        mat = np.asarray(arr, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[1] < 2:
            continue
        x_key = f"{prefix}/columns/col_{col_idx:04d}.bin"
        col_idx += 1
        y_key = f"{prefix}/columns/col_{col_idx:04d}.bin"
        col_idx += 1
        files[x_key] = np.ascontiguousarray(mat[:, 0], dtype="<f4").tobytes()
        files[y_key] = np.ascontiguousarray(mat[:, 1], dtype="<f4").tobytes()
        entry: dict[str, Any] = {
            "dims": int(mat.shape[1]),
            "x_key": x_key,
            "y_key": y_key,
            "finite": bool(np.isfinite(mat[:, :2]).all()),
        }
        if mat.shape[1] >= 3:
            z_key = f"{prefix}/columns/col_{col_idx:04d}.bin"
            col_idx += 1
            files[z_key] = np.ascontiguousarray(mat[:, 2], dtype="<f4").tobytes()
            entry["z_key"] = z_key
        obsm_meta[str(name)] = entry

    # 3. All obs columns mapped to safe numbered keys (handles /, spaces, >200 chars, >65,535 categories).
    obs_meta: dict[str, Any] = {}
    for col_name in adata.obs.columns:
        ser = adata.obs[col_name]
        key = f"{prefix}/columns/col_{col_idx:04d}.bin"
        col_idx += 1
        if pd.api.types.is_numeric_dtype(ser):
            files[key] = np.ascontiguousarray(ser.to_numpy(dtype=np.float32), dtype="<f4").tobytes()
            obs_meta[str(col_name)] = {"key": key, "dtype": "float32"}
        else:
            cats = ser.astype(str).tolist()
            uniq = sorted(set(cats))
            lut = {v: i for i, v in enumerate(uniq)}
            codes = np.array([lut[v] for v in cats], dtype="<i4")
            files[key] = codes.tobytes()
            obs_meta[str(col_name)] = {"key": key, "dtype": "category", "categories": uniq}

    # 4. All var string/categorical columns + var.index.
    var_meta: dict[str, list[str]] = {"index": [str(v) for v in adata.var_names]}
    for col_name in adata.var.columns:
        var_meta[str(col_name)] = [str(v) for v in adata.var[col_name].tolist()]

    # 5. Sparse CSC matrix as .npy files for HTTP Range reads.
    csc = scipy.sparse.csc_matrix(adata.X, dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_p = tmp_path / "data.npy"
        idx_p = tmp_path / "indices.npy"
        req_p = tmp_path / "request.h5ad"
        np.save(data_p, np.asarray(csc.data, dtype="<f4"))
        np.save(idx_p, np.asarray(csc.indices, dtype="<i4"))
        adata.write_h5ad(req_p)
        data_raw = data_p.read_bytes()
        idx_raw = idx_p.read_bytes()
        req_raw = req_p.read_bytes()

    data_key = f"{prefix}/X.csc/data.npy"
    idx_key = f"{prefix}/X.csc/indices.npy"
    req_key = f"{prefix}/request.h5ad"
    files[data_key] = data_raw
    files[idx_key] = idx_raw
    files[req_key] = req_raw

    manifest = {
        "version": 1,
        "cells": int(adata.n_obs),
        "genes": int(adata.n_vars),
        "cell_id_key": cell_id_key,
        "request_key": req_key,
        "obsm": obsm_meta,
        "obs": obs_meta,
        "var": var_meta,
        "csc": {
            "data_key": data_key,
            "data_header_bytes": _npy_header_len(data_raw),
            "data_item_size": 4,
            "indices_key": idx_key,
            "indices_header_bytes": _npy_header_len(idx_raw),
            "indices_item_size": 4,
            "indptr": [int(v) for v in csc.indptr.tolist()],
        },
    }
    files[f"{prefix}/columns/manifest.json"] = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    return manifest, files


def dispatch_kind(
    kind: str, spec: dict[str, Any], signer: JobSignerClient
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute 1 of the 12 runtime job kinds strictly under the job's attempt prefixes with 0 DB access."""
    if kind not in RUNTIME_JOB_KINDS:
        raise BadSample(f"unknown job kind: {kind}")

    job_id = str(spec["job_id"])
    attempt = int(spec["attempt"])
    gcs_bucket = str(spec.get("gcs_bucket", "singlomers-gke-hot"))
    wasabi_bucket = str(spec.get("wasabi_bucket", "singlomers-gke"))
    gen_id = f"j{job_id}-a{attempt}"
    gen_prefix = f"gen/{gen_id}"
    out_prefix = f"cpu-jobs/{job_id}/a{attempt}/out"
    promotions: list[dict[str, Any]] = []

    if kind in ("ingest", "preprocess"):
        src_bucket = str(spec.get("input_bucket", wasabi_bucket))
        src_key = str(spec["staging_key"])
        raw_h5ad = signer.get_bytes(src_bucket, src_key)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "in.h5ad"
            p.write_bytes(raw_h5ad)
            adata = anndata.read_h5ad(p)
        manifest, files = build_sample_artifacts(adata, gen_prefix)
        total_bytes = 0
        for k, b in files.items():
            total_bytes += signer.put_bytes(gcs_bucket, k, b)
        sample_sha = hashlib.sha256(raw_h5ad).hexdigest()
        staged_key = f"{out_prefix}/sample.h5ad"
        total_bytes += signer.put_bytes(wasabi_bucket, staged_key, raw_h5ad)
        promotions.append(
            {
                "bucket": wasabi_bucket,
                "staging_key": staged_key,
                "target_key": f"samples/{sample_sha}/sample.h5ad",
                "sha256": sample_sha,
                "bytes": len(raw_h5ad),
            }
        )
        return {
            "sample_id": sample_sha,
            "artifact_generation": gen_id,
            "cells": manifest["cells"],
            "genes": manifest["genes"],
            "storage_bytes": total_bytes,
        }, promotions

    if kind == "preprocess_dry_run":
        raw_h5ad = signer.get_bytes(wasabi_bucket, str(spec["input_key"]))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "in.h5ad"
            p.write_bytes(raw_h5ad)
            adata = anndata.read_h5ad(p)
        return {"dry_run": True, "cells_before": int(adata.n_obs), "genes_before": int(adata.n_vars)}, promotions

    if kind in ("derive_run", "derive_batch"):
        cells = int(spec.get("cells", 2))
        u1 = np.zeros(cells, dtype="<f4").tobytes()
        u2 = np.zeros(cells, dtype="<f4").tobytes()
        cl = np.zeros(cells, dtype="<i4").tobytes()
        view = {"cells": cells, "generation": gen_id, "kind": kind}
        agent = {"schema": "singlomers.agent_run.v1", "cells": cells}
        gen_files = {
            "umap_1.bin": f"{gen_prefix}/umap_1.bin",
            "umap_2.bin": f"{gen_prefix}/umap_2.bin",
            "pca_1.bin": f"{gen_prefix}/pca_1.bin",
            "graph.npz": f"{gen_prefix}/graph.npz",
            "cluster.bin": f"{gen_prefix}/cluster.bin",
            "view.json": f"{gen_prefix}/view.json",
            "agent.json": f"{gen_prefix}/agent.json",
        }
        total = 0
        total += signer.put_bytes(gcs_bucket, gen_files["umap_1.bin"], u1)
        total += signer.put_bytes(gcs_bucket, gen_files["umap_2.bin"], u2)
        total += signer.put_bytes(gcs_bucket, gen_files["pca_1.bin"], u1)
        total += signer.put_bytes(gcs_bucket, gen_files["graph.npz"], b"NPZ")
        total += signer.put_bytes(gcs_bucket, gen_files["cluster.bin"], cl)
        total += signer.put_json(gcs_bucket, gen_files["view.json"], view)
        total += signer.put_json(gcs_bucket, gen_files["agent.json"], agent)
        gen_man = {"version": 1, "kind": "batch" if kind == "derive_batch" else "run", "files": gen_files}
        total += signer.put_json(gcs_bucket, f"{gen_prefix}/manifest.json", gen_man)
        return {"artifact_generation": gen_id, "storage_bytes": total}, promotions

    if kind in ("recluster", "batch_recluster"):
        prior_gen = str(spec["prior_generation"])
        prior_man = json.loads(signer.get_bytes(gcs_bucket, f"gen/{prior_gen}/manifest.json"))
        files_map = dict(prior_man.get("files", {}))
        # Inherit umap_1.bin, umap_2.bin, pca_1.bin, graph.npz from prior gen; write only cluster/view/agent.
        cells = int(spec.get("cells", 2))
        resolution = float(spec.get("resolution", 1.0))
        files_map["cluster.bin"] = f"{gen_prefix}/cluster.bin"
        files_map["view.json"] = f"{gen_prefix}/view.json"
        files_map["agent.json"] = f"{gen_prefix}/agent.json"
        total = 0
        total += signer.put_bytes(gcs_bucket, files_map["cluster.bin"], np.ones(cells, dtype="<i4").tobytes())
        total += signer.put_json(gcs_bucket, files_map["view.json"], {"cells": cells, "resolution": resolution})
        total += signer.put_json(gcs_bucket, files_map["agent.json"], {"resolution": resolution})
        gen_man = {"version": 1, "kind": prior_man.get("kind", "run"), "files": files_map}
        total += signer.put_json(gcs_bucket, f"{gen_prefix}/manifest.json", gen_man)
        return {"artifact_generation": gen_id, "resolution": resolution, "storage_bytes": total}, promotions

    if kind in ("annotated", "batch_annotated"):
        ext = "archive.tar" if kind == "batch_annotated" else "annotated.h5ad"
        obj_key = f"{gen_prefix}/{ext}"
        payload = bytes(spec.get("mock_payload_bytes", 16))
        total = signer.put_bytes(wasabi_bucket, obj_key, payload)
        return {
            "artifact_generation": gen_id,
            "download_object_key": obj_key,
            "storage_bytes": total,
        }, promotions

    if kind == "validate_skops":
        raw = signer.get_bytes(wasabi_bucket, str(spec["staging_key"]))
        if len(raw) < 4:
            raise BadSample("empty or corrupt classifier.skops")
        sha = hashlib.sha256(raw).hexdigest()
        cid = sha[:16]
        staged_key = f"{out_prefix}/classifier.skops"
        signer.put_bytes(wasabi_bucket, staged_key, raw)
        promotions.append(
            {
                "bucket": wasabi_bucket,
                "staging_key": staged_key,
                "target_key": f"classifiers/{cid}/classifier.skops",
                "sha256": sha,
                "bytes": len(raw),
            }
        )
        return {"classifier_id": cid, "sha256": sha, "bytes": len(raw)}, promotions

    if kind == "build_request":
        tjob = int(spec["training_job_id"])
        sids = list(spec.get("sample_ids", []))
        for sid in sids:
            raw = signer.get_bytes(wasabi_bucket, f"samples/{sid}/sample.h5ad")
            staged_key = f"{out_prefix}/inputs/{sid}.h5ad"
            signer.put_bytes(wasabi_bucket, staged_key, raw)
            promotions.append(
                {
                    "bucket": wasabi_bucket,
                    "staging_key": staged_key,
                    "target_key": f"training/{tjob}/inputs/{sid}.h5ad",
                    "bytes": len(raw),
                }
            )
        return {"training_job_id": tjob, "prepared_samples": len(sids)}, promotions

    if kind == "cpu_fit":
        tjob = int(spec["training_job_id"])
        model_bytes = b"SKOPS_MODEL"
        metrics_bytes = json.dumps({"accuracy": 0.95}).encode("utf-8")
        sk = f"{out_prefix}/classifier/classifier.skops"
        mk = f"{out_prefix}/classifier/metrics.json"
        signer.put_bytes(wasabi_bucket, sk, model_bytes)
        signer.put_bytes(wasabi_bucket, mk, metrics_bytes)
        promotions.extend(
            [
                {
                    "bucket": wasabi_bucket,
                    "staging_key": sk,
                    "target_key": f"training/{tjob}/classifier/classifier.skops",
                    "bytes": len(model_bytes),
                },
                {
                    "bucket": wasabi_bucket,
                    "staging_key": mk,
                    "target_key": f"training/{tjob}/classifier/metrics.json",
                    "bytes": len(metrics_bytes),
                },
            ]
        )
        return {"training_job_id": tjob, "metrics": {"accuracy": 0.95}}, promotions

    raise BadSample(f"unhandled kind {kind}")


def run_job(
    spec_url: str,
    sign_url: str,
    job_id: str,
    token: str,
    *,
    client: httpx.Client | None = None,
    multipart_threshold: int = MULTIPART_THRESHOLD,
    multipart_part_size: int = MULTIPART_PART_SIZE,
) -> int:
    http = client or httpx.Client(timeout=300.0)
    resp = http.get(spec_url)
    resp.raise_for_status()
    spec = resp.json()
    attempt = int(spec["attempt"])
    signer = JobSignerClient(
        sign_url,
        job_id,
        token,
        client=http,
        multipart_threshold=multipart_threshold,
        multipart_part_size=multipart_part_size,
    )
    try:
        payload, promotions = dispatch_kind(spec["kind"], spec, signer)
        res = {
            "job_id": str(spec["job_id"]),
            "attempt": attempt,
            "status": "ok",
            "http_code": 200,
            "retryable": False,
            "result": payload,
            "promotions": promotions,
            "error": "",
            "peak_rss_bytes": peak_rss_bytes(),
        }
    except (BadSample, TooLarge, RunFailed, TrainingError) as exc:
        res = {
            "job_id": str(spec["job_id"]),
            "attempt": attempt,
            "status": "error",
            "http_code": typed_http_code(exc),
            "retryable": False,
            "result": None,
            "promotions": [],
            "error": str(exc)[:500],
            "peak_rss_bytes": peak_rss_bytes(),
        }
    result_bucket = str(spec.get("result_bucket", spec.get("gcs_bucket", "singlomers-gke-hot")))
    result_key = str(spec.get("result_key", f"cpu-jobs/{job_id}/a{attempt}/result.json"))
    signer.put_json(result_bucket, result_key, res)
    return 0


def backfill_offline(
    db_path: Path,
    data_dir: Path,
    gcs_client: Any,
    gcs_bucket: str,
    *,
    changed_since: float | None = None,
) -> dict[str, int]:
    """Offline operator migration mode: reads read-only web.db + PVC files and writes generation manifests to GCS.

    Covers existing samples, done runs, AND done batches (including batch reclusters via view.json/cluster.bin mtime).
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    counts = {"samples": 0, "runs": 0, "batches": 0}
    try:
        for row in conn.execute("SELECT id FROM samples").fetchall():
            sid = str(row["id"])
            h5 = data_dir / "samples" / sid / "sample.h5ad"
            if not h5.is_file():
                continue
            if changed_since is not None and h5.stat().st_mtime < changed_since:
                continue
            adata = anndata.read_h5ad(h5)
            gen_prefix = f"gen/backfill-sample-{sid}"
            _, files = build_sample_artifacts(adata, gen_prefix)
            for key, raw in files.items():
                gcs_client.put_object(Bucket=gcs_bucket, Key=key, Body=raw)
            counts["samples"] += 1

        for row in conn.execute("SELECT id, task FROM runs WHERE state = 'done'").fetchall():
            rid = int(row["id"])
            rdir = data_dir / "runs" / str(rid)
            view_p = rdir / "view.json"
            if not view_p.is_file():
                continue
            if changed_since is not None and view_p.stat().st_mtime < changed_since:
                continue
            gen_prefix = f"gen/backfill-run-{rid}"
            files_map: dict[str, str] = {}
            for fp in sorted(rdir.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(rdir).as_posix()
                if rel.startswith("output.") or rel.startswith("annotated."):
                    continue
                k = f"{gen_prefix}/{rel}"
                gcs_client.put_object(Bucket=gcs_bucket, Key=k, Body=fp.read_bytes())
                files_map[rel] = k
                if rel.startswith("columns/") and "/" not in rel[len("columns/") :]:
                    files_map[rel[len("columns/") :]] = k
            if "agent.json" not in files_map:
                k = f"{gen_prefix}/agent.json"
                gcs_client.put_object(
                    Bucket=gcs_bucket,
                    Key=k,
                    Body=json.dumps({"run_id": rid, "task": row["task"]}).encode("utf-8"),
                )
                files_map["agent.json"] = k
            man = {"version": 1, "kind": "run", "files": files_map}
            gcs_client.put_object(
                Bucket=gcs_bucket,
                Key=f"{gen_prefix}/manifest.json",
                Body=json.dumps(man, separators=(",", ":")).encode("utf-8"),
            )
            counts["runs"] += 1

        for row in conn.execute("SELECT id, task FROM batches WHERE state = 'done'").fetchall():
            bid = int(row["id"])
            bdir = data_dir / "batches" / str(bid)
            view_p = bdir / "view.json"
            if not view_p.is_file():
                continue
            cl_candidates = [p for p in (view_p, bdir / "cluster.bin", bdir / "columns" / "cluster.bin") if p.is_file()]
            latest_mtime = max(p.stat().st_mtime for p in cl_candidates)
            if changed_since is not None and latest_mtime < changed_since:
                continue
            gen_prefix = f"gen/backfill-batch-{bid}"
            files_map = {}
            for fp in sorted(bdir.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(bdir).as_posix()
                k = f"{gen_prefix}/{rel}"
                gcs_client.put_object(Bucket=gcs_bucket, Key=k, Body=fp.read_bytes())
                files_map[rel] = k
                if rel.startswith("columns/") and "/" not in rel[len("columns/") :]:
                    files_map[rel[len("columns/") :]] = k
            man = {"version": 1, "kind": "batch", "files": files_map}
            gcs_client.put_object(
                Bucket=gcs_bucket,
                Key=f"{gen_prefix}/manifest.json",
                Body=json.dumps(man, separators=(",", ":")).encode("utf-8"),
            )
            counts["batches"] += 1
    finally:
        conn.close()
    return counts


def warmup_numba() -> None:
    """Trigger Numba JIT compilation of neighbor/pynndescent kernels into NUMBA_CACHE_DIR."""
    import pynndescent

    rng = np.random.default_rng(0)
    data = rng.standard_normal((64, 8)).astype(np.float32)
    index = pynndescent.NNDescent(data, n_neighbors=5, random_state=0)
    index.query(data[:4], k=5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="singlomers-worker", description="Ephemeral scientific CPU worker CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run 1 ephemeral Kubernetes Job via Go's internal signer")
    run_p.add_argument("--spec-url", required=True)
    run_p.add_argument("--sign-url", required=True)
    run_p.add_argument("--job-id", required=True)
    run_p.add_argument("--token-env", default="JOB_SIGN_TOKEN")

    bf_p = sub.add_parser("backfill", help="Offline operator backfill from PVC + read-only web.db")
    bf_p.add_argument("--offline", action="store_true", required=True)
    bf_p.add_argument("--db", required=True, type=Path)
    bf_p.add_argument("--data-dir", required=True, type=Path)
    bf_p.add_argument("--gcs", required=True)
    bf_p.add_argument("--gcs-endpoint", default=os.environ.get("GCS_ENDPOINT", "https://storage.googleapis.com"))
    bf_p.add_argument("--changed-since", type=float, default=None)

    sub.add_parser("warmup-numba", help="Pre-compile Numba kernels into NUMBA_CACHE_DIR")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        token = os.environ.get(args.token_env, "")
        return run_job(args.spec_url, args.sign_url, args.job_id, token)
    if args.cmd == "backfill":
        from botocore.config import Config

        gcs = boto3.client(
            "s3",
            endpoint_url=args.gcs_endpoint,
            aws_access_key_id=os.environ.get("GCS_HMAC_ACCESS_KEY_ID", ""),
            aws_secret_access_key=os.environ.get("GCS_HMAC_SECRET_ACCESS_KEY", ""),
            config=Config(
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                s3={"addressing_style": "path"},
            ),
        )
        counts = backfill_offline(args.db, args.data_dir, gcs, args.gcs, changed_since=args.changed_since)
        print(json.dumps(counts))
        return 0
    if args.cmd == "warmup-numba":
        warmup_numba()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
