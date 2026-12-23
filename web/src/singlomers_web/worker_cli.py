"""Ephemeral Kubernetes Job worker CLI and offline backfill tool (designs/web-runtime.org)."""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import resource
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any, BinaryIO

import anndata
import boto3
import httpx
import numpy as np

from . import worker_jobs
from .client import RunFailed
from .samples import BadSample, TooLarge
from .training import TrainingError, validate_skops_bytes
from .worker_jobs import build_sample_artifacts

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


RESULT_CODES = frozenset({400, 413, 422, 507})  # the CHECK of cpu_jobs.http_code


def typed_http_code(exc: BaseException) -> int:
    """The http_code of a fault of the input. RunFailed and TrainingError carry it, or None for a failed derivation."""
    if isinstance(exc, TooLarge):
        return 413
    if isinstance(exc, BadSample):
        return 400
    status = getattr(exc, "status", None)
    return status if status in RESULT_CODES else 422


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

    def download(self, bucket: str, key: str, path: Path) -> None:
        """Stream an object to a file. An object that is not there fails the job with no retry."""
        signed = self.sign(bucket, "GET", key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.client.stream("GET", signed["url"]) as resp:
            if resp.status_code == 404:
                raise RunFailed(422, f"the stored object {key} is missing")
            resp.raise_for_status()
            with open(path, "wb") as file:
                for chunk in resp.iter_bytes(1 << 20):
                    file.write(chunk)

    def _put(self, bucket: str, key: str, body: BinaryIO, size: int) -> int:
        if size > self.multipart_threshold:
            return self._put_multipart(bucket, key, body, size)
        signed = self.sign(bucket, "PUT", key)
        # httpx sends the file with this Content-Length. A signed PUT takes no chunked body.
        self.client.put(signed["url"], content=body, headers={"Content-Length": str(size)}).raise_for_status()
        return size

    def upload(self, bucket: str, key: str, path: Path) -> int:
        """Stream a file to an object. Return its size."""
        with open(path, "rb") as body:
            return self._put(bucket, key, body, path.stat().st_size)

    def put_bytes(self, bucket: str, key: str, data: bytes) -> int:
        return self._put(bucket, key, io.BytesIO(data), len(data))

    def put_json(self, bucket: str, key: str, obj: Any) -> int:
        return self.put_bytes(bucket, key, json.dumps(obj, separators=(",", ":")).encode("utf-8"))

    def _multipart_call(self, action: str, body: dict[str, Any]) -> None:
        url = f"{self.base}/internal/jobs/{self.job_id}/multipart/{action}"
        self.client.post(url, headers=self._headers(), json=body).raise_for_status()

    def _put_multipart(self, bucket: str, key: str, body: BinaryIO, size: int) -> int:
        target = {"bucket": bucket, "key": key, "upload_id": self.sign(bucket, "MP_INIT", key)["upload_id"]}
        try:
            parts: list[dict[str, Any]] = []
            while chunk := body.read(self.multipart_part_size):
                number = len(parts) + 1
                signed = self.sign(bucket, "MP_PART", key, part_number=number, upload_id=target["upload_id"])
                resp = self.client.put(signed["url"], content=chunk)
                resp.raise_for_status()
                parts.append({"part_number": number, "etag": resp.headers.get("ETag", f'"{number}"')})
            self._multipart_call("complete", {**target, "parts": parts})
        except BaseException:
            try:  # the parts of an open upload cost storage, and no listing of the bucket shows them
                self._multipart_call("abort", target)
            except httpx.HTTPError:
                logging.getLogger(__name__).exception("the multipart upload of %s stays open", key)
            raise
        return size


def dispatch_kind(
    kind: str, spec: dict[str, Any], signer: JobSignerClient
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute 1 of the 12 runtime job kinds strictly under the job's attempt prefixes with 0 DB access."""
    if kind not in RUNTIME_JOB_KINDS:
        raise BadSample(f"unknown job kind: {kind}")

    job_id = str(spec["job_id"])
    attempt = int(spec["attempt"])
    wasabi_bucket = str(spec.get("wasabi_bucket", "singlomers-gke"))
    out_prefix = f"cpu-jobs/{job_id}/a{attempt}/out"
    promotions: list[dict[str, Any]] = []

    if kind in worker_jobs.HANDLERS:
        with tempfile.TemporaryDirectory(prefix="singlomers-job-") as tmp:
            ws = worker_jobs.Workspace(spec, signer, Path(tmp))
            return worker_jobs.HANDLERS[kind](ws), ws.promotions

    if kind == "validate_skops":
        raw = signer.get_bytes(wasabi_bucket, str(spec["staging_key"]))
        hidden_size, classes, sha = validate_skops_bytes(raw)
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
        return {
            "id": cid,  # the web form adds this result to its list of classifiers
            "name": spec.get("name") or cid,
            "source": "upload",
            "base_model": spec.get("base_model") or None,
            "classifier_id": cid,
            "sha256": sha,
            "bytes": len(raw),
            "hidden_size": hidden_size,
            "classes": classes,
        }, promotions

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
        with tempfile.TemporaryDirectory(prefix="singlomers-job-") as tmp:
            result, files = worker_jobs.cpu_fit(worker_jobs.Workspace(spec, signer, Path(tmp)))
        for name, data in files.items():
            staged = f"{out_prefix}/classifier/{name}"
            signer.put_bytes(wasabi_bucket, staged, data)
            promotions.append(
                {
                    "bucket": wasabi_bucket,
                    "staging_key": staged,
                    "target_key": f"training/{result['training_job_id']}/classifier/{name}",
                    "bytes": len(data),
                }
            )
        return result, promotions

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
