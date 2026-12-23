"""The scientific handlers of singlomers-worker: uploads, Preprocess & QC, derivation, clusters again, annotated
downloads and CPU fits.

Each handler gets its rows from the spec of the job and its files from signed URLs. It puts them in a temporary
directory with the layout of the FastAPI app, calls the store-free functions of derive.py, batch_derive.py and
training.py, and uploads what they wrote (designs/web-runtime-run-fixes.org, Real Python worker handlers).
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anndata
import numpy as np
import pandas as pd
import scipy.sparse
from singlomers.data.vocabularies import resolve_known_vocabulary

from singlomers_web import batch_derive, derive, training
from singlomers_web.batches import iter_batch_tar
from singlomers_web.client import RunFailed
from singlomers_web.samples import BadSample, preprocess_file, request_body, summarize
from singlomers_web.settings import Settings
from singlomers_web.vocab import channels
from singlomers_web.xenium import convert_archive

if TYPE_CHECKING:
    from singlomers_web.worker_cli import JobSignerClient

OUTPUT_SUFFIX = {"embedding": "npy", "classification": "npz", "simulation": "h5ad"}
# The files of a run generation that annotated() reads.
ANNOTATED_FILES = {
    "embedding": ("view.json", "pca.npy", "umap.npy", "graph.npz", "columns/cluster.bin"),
    "classification": ("view.json", "columns/pred_class.bin", "columns/confidence.bin", "columns/margin.bin"),
    "simulation": ("view.json", "gene_r.npy", "columns/cell_r.bin"),
}
ANNOTATED_BATCH_FILES = ("view.json", "umap.npy", "pca.npy", "columns/cluster.bin")
# The files of a run that clusters_again() and the digest of an embedding read. pca_var.npy came later.
RECLUSTER_FILES = ("view.json", "umap.npy", "graph.npz", "columns/cluster.bin")
JSON_COLUMNS = ("arguments", "input", "summary", "sanity_report", "preprocessing", "classes", "hyperparams")


def sqlite_row(row: dict | None) -> dict | None:
    """A row of the spec as the scientific code reads it from SQLite: the JSON columns are text."""
    if row is None:
        return None
    return {k: json.dumps(v) if k in JSON_COLUMNS and v is not None else v for k, v in row.items()}


class Workspace:
    """The temporary data directory of 1 job attempt."""

    def __init__(self, spec: dict[str, Any], signer: JobSignerClient, root: Path):
        self.spec, self.signer, self.root = spec, signer, root
        self.gcs = str(spec["gcs_bucket"])
        self.wasabi = str(spec["wasabi_bucket"])
        self.generation = f"j{spec['job_id']}-a{int(spec['attempt'])}"
        self.promotions: list[dict[str, Any]] = []
        (root / "tmp").mkdir()

    def rows(self, member: dict) -> tuple[dict, dict, dict | None]:
        """The run, sample and classifier rows of a member. The sample file of the member is in the workspace."""
        run, sample = dict(member["run"]), dict(member["sample"])
        path = self.root / "samples" / sample["id"] / "sample.h5ad"
        if not path.is_file():
            self.signer.download(self.wasabi, f"samples/{sample['id']}/sample.h5ad", path)
        summary = dict(sample.get("summary") or {})
        if "obs" not in summary or "coordinates" not in summary:  # the Go server stored no summary of the file
            try:
                summary = {**summarize(path), **summary}
            except BadSample:
                logging.getLogger(__name__).exception("sample %s has no summary", sample["id"])
            summary.pop("preview", None)
        sample["summary"] = summary
        options = dict(run.get("input") or {})
        if not options.get("coordinates_key"):
            options["coordinates_key"] = (summary.get("coordinates") or ["spatial"])[0]
        if not options.get("gene_key"):
            options["gene_key"] = summary.get("gene_key") or "index"
        run["input"] = options
        return sqlite_row(run), sqlite_row(sample), sqlite_row(member.get("classifier"))

    def output(self, run: dict) -> None:
        name = f"output.{OUTPUT_SUFFIX[run['task']]}"
        key = run.get("output_key") or f"runs/{run['id']}/{name}"  # a run of the FastAPI app has no output_key
        self.signer.download(self.wasabi, key, self.root / "runs" / str(run["id"]) / name)

    def manifest(self, generation: str) -> dict[str, str]:
        """The files of a generation: the path in the folder of the run or batch, and the key on GCS."""
        path = self.root / "tmp" / f"manifest-{generation}.json"
        self.signer.download(self.gcs, f"gen/{generation}/manifest.json", path)
        return dict(json.loads(path.read_text()).get("files") or {})

    def fetch(self, files: dict[str, str], folder: Path, names: Iterable[str]) -> None:
        for name in names:
            key = files.get(name) or files.get(name.rpartition("/")[2])
            if not key:
                raise RunFailed(422, f"the stored views have no file {name}; run it again")
            self.signer.download(self.gcs, key, folder / name)

    def publish(self, folder: Path, kind: str, files: dict[str, str] | None = None) -> dict[str, Any]:
        """Upload each file of `folder` and write manifest.json last. `files` has the keys that stay from before."""
        prefix, total = f"gen/{self.generation}", 0
        files = dict(files or {})
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            name = path.relative_to(folder).as_posix()
            if name.startswith("output."):  # the output stays on Wasabi
                continue
            key = f"{prefix}/{name}"
            total += self.signer.upload(self.gcs, key, path)
            files[name] = key
            head, _, tail = name.rpartition("/")
            if head == "columns":  # the column routes and the exports read the name with no folder
                files[tail] = key
        total += self.signer.put_json(self.gcs, f"{prefix}/manifest.json", {"version": 1, "kind": kind, "files": files})
        return {"artifact_generation": self.generation, "storage_bytes": total}

    def stage(self, path: Path, name: str, target_key: str) -> int:
        """Upload a file that the server copies to `target_key` when the job is good."""
        key = f"cpu-jobs/{self.spec['job_id']}/a{int(self.spec['attempt'])}/out/{name}"
        size = self.signer.upload(self.wasabi, key, path)
        self.promotions.append(
            {
                "bucket": self.wasabi,
                "staging_key": key,
                "target_key": target_key,
                "sha256": file_sha256(path),
                "bytes": size,
            }
        )
        return size

    def publish_download(self, path: Path, name: str) -> dict[str, Any]:
        key = f"gen/{self.generation}/{name}"
        size = self.signer.upload(self.wasabi, key, path)
        return {"artifact_generation": self.generation, "download_object_key": key, "storage_bytes": size}


def file_sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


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
        if pd.api.types.is_numeric_dtype(ser) and not pd.api.types.is_bool_dtype(ser):  # as obs_column()
            files[key] = np.ascontiguousarray(ser.to_numpy(dtype=np.float32), dtype="<f4").tobytes()
            obs_meta[str(col_name)] = {"key": key, "dtype": "float32"}
        else:
            cats = [str(v) for v in ser.tolist()]  # astype(str) of pandas 3 keeps a missing value as a float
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


def require_version(ws: Workspace, action: str) -> None:
    """Refuse a job that an older server queued: its spec has no rows and no reads."""
    if not ws.spec.get("spec_version"):
        raise RunFailed(422, f"an older release made this job; {action} again")


def store_sample(
    ws: Workspace,
    path: Path,
    sample_id: str,
    name: str,
    source: str,
    *,
    conversion: dict | None = None,
    preprocessing: dict | None = None,
) -> dict[str, Any]:
    """Write the generation of a sample and stage its file. The server inserts the row, as store_sample_file() does."""
    summary = summarize(path)  # BadSample for a file that is not a sample
    provenance = (summary.get("stats") or {}).get("preprocessing_provenance")
    if source == "h5ad" and provenance is not None:  # preprocess_adata() wrote the file, for example on a command line
        source, preprocessing = "preprocessed", provenance
    manifest, files = build_sample_artifacts(anndata.read_h5ad(path), f"gen/{ws.generation}")
    stored = sum(ws.signer.put_bytes(ws.gcs, key, data) for key, data in files.items())
    size = ws.stage(path, "sample.h5ad", f"samples/{sample_id}/sample.h5ad")
    return {
        "sample_id": sample_id,
        "name": name,
        "source": source,
        "conversion": conversion,
        "preprocessing": preprocessing,
        "artifact_generation": ws.generation,
        "cells": manifest["cells"],
        "genes": manifest["genes"],
        "bytes": size,
        "storage_bytes": stored + size,
        "summary": summary,
    }


def ingest(ws: Workspace) -> dict[str, Any]:
    """An .h5ad file, or a Xenium archive that becomes one. The ID is the full SHA-256 of the content."""
    require_version(ws, "upload the file")
    upload, name = ws.root / "tmp" / "upload", str(ws.spec["name"])
    ws.signer.download(ws.wasabi, str(ws.spec["staging_key"]), upload)
    if ws.spec["content_type"] == "application/x-hdf5":
        return store_sample(ws, upload, file_sha256(upload), name, "h5ad")
    work = ws.root / "xenium"
    work.mkdir()
    sha, converted, conversion = convert_archive(upload, work, Settings.max_upload_bytes, int(ws.spec["min_counts"]))
    return store_sample(ws, converted, sha, name, "xenium", conversion=conversion)


def target_vocabulary(ws: Workspace, model: str | None) -> list[list[str]] | None:
    """The gene vocabulary of the target model: from the config.json of a trained model, else from singlomers."""
    if not model:
        return None
    if key := ws.spec.get("vocabulary_key"):
        path = ws.root / "tmp" / "config.json"
        ws.signer.download(ws.wasabi, str(key), path)
        config = json.loads(path.read_text(encoding="utf-8"))
        vocabulary = channels(config.get("gene_vocabulary") or config.get("gene_ids"))
    else:
        vocabulary = resolve_known_vocabulary(model)
    if vocabulary is None:
        raise BadSample(f"the gene vocabulary of {model!r} is not known; select a base model or no model")
    return vocabulary


def run_preprocess(ws: Workspace, out: Path, *, dry_run: bool) -> dict[str, Any]:
    require_version(ws, "start Preprocess & QC")
    parent, payload = ws.spec["parent"], {**(ws.spec.get("payload") or {}), "dry_run": dry_run}
    vocabulary = target_vocabulary(ws, payload.get("target_model"))
    path = ws.root / "samples" / parent["id"] / "sample.h5ad"
    ws.signer.download(ws.wasabi, f"samples/{parent['id']}/sample.h5ad", path)
    layers, limit = (parent.get("summary") or {}).get("raw_layers") or [], int(ws.spec["max_nnz"])
    try:
        return preprocess_file(path, parent["name"], layers, payload, vocabulary, max_nnz=limit, out=out)
    except (ValueError, KeyError, TypeError) as error:  # the pipeline refuses the input, as POST /preprocess answers it
        raise BadSample(str(error)) from error


def preprocess(ws: Workspace) -> dict[str, Any]:
    out = ws.root / "tmp" / "derived.h5ad"
    result = run_preprocess(ws, out, dry_run=False)
    return store_sample(
        ws, out, file_sha256(out), result["name"], "preprocessed", preprocessing=result["preprocessing"]
    )


def preprocess_dry_run(ws: Workspace) -> dict[str, Any]:
    return run_preprocess(ws, ws.root / "tmp" / "derived.h5ad", dry_run=True)


def derive_run(ws: Workspace) -> dict[str, Any]:
    run, sample, classifier = ws.rows(ws.spec)
    if json.loads(run["input"]).get("normalize"):  # the normalized body of these runs was never stored
        raise RunFailed(422, "this run normalized its request in an older release; make a new run")
    ws.output(run)
    start = time.perf_counter()
    derive.derive_run_from_paths(ws.root, run, sample, classifier)
    derive.write_gene_stats(ws.root / "runs" / str(run["id"]), run)
    seconds = time.perf_counter() - start
    return {**ws.publish(ws.root / "runs" / str(run["id"]), "run"), "derive_seconds": round(seconds, 3)}


def publish_clusters(ws: Workspace, folder: Path, kind: str, files: dict[str, str]) -> dict[str, Any]:
    """A new generation with the files that the clusters change. The other keys stay those of the older generation."""
    changed = ("view.json", "agent.json", "gene_stats.npy", "columns/cluster.bin")
    for path in [p for p in folder.rglob("*") if p.is_file() and p.relative_to(folder).as_posix() not in changed]:
        path.unlink()
    files.pop("agent.json", None)  # publish() adds the new one. Without it no digest of the older clusters stays.
    return ws.publish(folder, kind, files)


def recluster(ws: Workspace) -> dict[str, Any]:
    run, sample, classifier = ws.rows(ws.spec)
    folder = ws.root / "runs" / str(run["id"])
    files = ws.manifest(str(ws.spec["prior_generation"]))
    own_genes = [name for name in files if name.startswith("columns/X.csc/")]  # a legacy run has a normalized copy
    ws.fetch(files, folder, [*RECLUSTER_FILES, *own_genes, *[n for n in ("pca_var.npy",) if n in files]])
    ws.output(run)
    if not own_genes:
        derive.sample_x_csc(ws.root / "samples" / sample["id"])
    clusters = derive.recluster_run_from_paths(ws.root, run, sample, classifier, float(ws.spec["resolution"]))
    derive.write_gene_stats(folder, run)
    return {**publish_clusters(ws, folder, "run", files), "clusters": clusters}


def fetch_annotated_inputs(ws: Workspace, run: dict, files: dict[str, str]) -> None:
    ws.output(run)
    ws.fetch(files, ws.root / "runs" / str(run["id"]), ANNOTATED_FILES[run["task"]])


def annotated(ws: Workspace) -> dict[str, Any]:
    run, sample, _ = ws.rows(ws.spec)
    fetch_annotated_inputs(ws, run, ws.manifest(str(ws.spec["run_generation"])))
    if ws.spec.get("batch_generation") and run["task"] == "embedding":
        files = ws.manifest(str(ws.spec["batch_generation"]))
        ws.fetch(files, ws.root / "batches" / str(run["batch_id"]), ANNOTATED_BATCH_FILES)
    target = ws.root / "tmp" / "annotated.h5ad"
    derive.annotated(Settings(data_dir=ws.root), run, sample, target)
    return ws.publish_download(target, "annotated.h5ad")


def batch_members(ws: Workspace) -> list[dict]:
    """The members of the spec in batch order, as batch_derive.batch_members() reads them from the Store."""
    members = []
    for member in ws.spec["members"]:
        run, sample, _ = ws.rows(member)
        names = {f"sample_{key}": sample[key] for key in ("name", "cells", "summary")}
        members.append({**run, **names})
    return members


def derive_batch(ws: Workspace) -> dict[str, Any]:
    batch, members = sqlite_row(ws.spec["batch"]), batch_members(ws)
    for member in members:
        files = ws.manifest(member["artifact_generation"])
        names = ["view.json"]
        if batch["task"] == "classification":
            wanted = ("pred_class.bin", "confidence.bin", "margin.bin")
            names += [n for n in files if n.startswith("columns/") and (n[8:] in wanted or n[8:].startswith("prob_"))]
        elif batch["task"] == "embedding":
            ws.output(member)
        ws.fetch(files, ws.root / "runs" / str(member["id"]), names)
    start = time.perf_counter()
    batch_derive.derive_batch_from_paths(ws.root, batch, members)
    seconds = time.perf_counter() - start
    return {**ws.publish(ws.root / "batches" / str(batch["id"]), "batch"), "derive_seconds": round(seconds, 3)}


def batch_recluster(ws: Workspace) -> dict[str, Any]:
    folder = ws.root / "batches" / str(ws.spec["batch_id"])
    files = ws.manifest(str(ws.spec["prior_generation"]))
    ws.fetch(files, folder, ["view.json", "graph.npz", *[n for n in ("nearest.npy",) if n in files]])
    clusters = batch_derive.batch_clusters_again(folder, float(ws.spec["resolution"]))
    return {**publish_clusters(ws, folder, "batch", files), "clusters": clusters["clusters"]}


def batch_annotated(ws: Workspace) -> dict[str, Any]:
    batch, members = sqlite_row(ws.spec["batch"]), batch_members(ws)
    for member in members:
        fetch_annotated_inputs(ws, member, ws.manifest(member["artifact_generation"]))
    names = ANNOTATED_BATCH_FILES if batch["task"] == "embedding" else ("view.json",)
    files = ws.manifest(str(ws.spec["batch_generation"]))
    ws.fetch(files, ws.root / "batches" / str(batch["id"]), names)
    target = ws.root / "tmp" / "archive.tar"
    with open(target, "wb") as archive:
        for chunk in iter_batch_tar(Settings(data_dir=ws.root), batch, members, "annotated"):
            archive.write(chunk)
    return ws.publish_download(target, "archive.tar")


def cpu_fit(ws: Workspace) -> tuple[dict[str, Any], dict[str, bytes]]:
    """The result, and the files that the server promotes to `training/{id}/classifier/`."""
    job, members = ws.spec["training"], ws.spec["members"]
    hyper = dict(job.get("hyperparams") or {})
    if not hyper.get("label_key"):
        raise training.TrainingError(400, "classifier-fit requires hyperparams.label_key")
    cells = sum(m["sample"]["cells"] for m in members)
    if cells > Settings.max_cpu_fit_cells:
        raise training.TrainingError(
            400,
            f"the source has {cells} cells, and the CPU fit takes at most {Settings.max_cpu_fit_cells}; "
            "use the GPU classifier-fit",
        )
    runs = []
    for member in members:
        run, sample, _ = ws.rows(member)
        ws.output(run)
        runs.append({"id": run["id"], "sample_id": sample["id"], "name": sample["name"]})
    raw, metrics = training.fit_classifier_cpu_from_paths(ws.root, runs, hyper)
    result = {
        "training_job_id": int(job["id"]),
        "classifier_id": metrics["classifier_sha256"][:16],
        "sha256": metrics["classifier_sha256"],
        "hidden_size": metrics["hidden_size"],
        "classes": metrics["classes"],
        "metrics": metrics,
    }
    return result, {"classifier.skops": raw, "metrics.json": json.dumps(metrics).encode()}


def build_request(ws: Workspace) -> dict[str, Any]:
    """The request body of each sample of a GPU training job, as _upload_inputs() of training.py writes them."""
    require_version(ws, "make the training job")
    job = ws.spec["training"]
    hyper, total = dict(job.get("hyperparams") or {}), 0
    labels = [hyper["label_key"]] if job["recipe"] == "classifier-fit" and hyper.get("label_key") else None
    for sample in ws.spec["samples"]:
        summary = sample.get("summary") or {}
        path, body = ws.root / "tmp" / "sample.h5ad", ws.root / "tmp" / "body.h5ad"
        ws.signer.download(ws.wasabi, f"samples/{sample['id']}/sample.h5ad", path)
        total += request_body(
            path,
            body,
            hyper.get("coordinates_key") or (summary.get("coordinates") or ["spatial"])[0],
            hyper.get("gene_key") or summary.get("gene_key") or "index",
            hyper.get("sample_key") or None,
            keep_obs_keys=labels,
        )
        if total > Settings.max_uri_bytes:
            raise training.TrainingError(413, "total training input exceeds max_uri_bytes")
        ws.stage(body, f"inputs/{sample['id']}.h5ad", f"training/{job['id']}/inputs/{sample['id']}.h5ad")
    return {"training_job_id": int(job["id"]), "prepared_samples": len(ws.spec["samples"])}


HANDLERS = {
    "build_request": build_request,
    "ingest": ingest,
    "preprocess": preprocess,
    "preprocess_dry_run": preprocess_dry_run,
    "derive_run": derive_run,
    "recluster": recluster,
    "annotated": annotated,
    "derive_batch": derive_batch,
    "batch_recluster": batch_recluster,
    "batch_annotated": batch_annotated,
}
