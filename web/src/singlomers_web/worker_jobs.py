"""The scientific handlers of singlomers-worker: derivation, clusters again, annotated downloads and CPU fits.

Each handler gets its rows from the spec of the job and its files from signed URLs. It puts them in a temporary
directory with the layout of the FastAPI app, calls the store-free functions of derive.py, batch_derive.py and
training.py, and uploads what they wrote (designs/web-runtime-run-fixes.org, Real Python worker handlers).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from singlomers_web import batch_derive, derive, training
from singlomers_web.batches import iter_batch_tar
from singlomers_web.client import RunFailed
from singlomers_web.samples import BadSample, summarize
from singlomers_web.settings import Settings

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

    def publish_download(self, path: Path, name: str) -> dict[str, Any]:
        key = f"gen/{self.generation}/{name}"
        size = self.signer.upload(self.wasabi, key, path)
        return {"artifact_generation": self.generation, "download_object_key": key, "storage_bytes": size}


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


HANDLERS = {
    "derive_run": derive_run,
    "recluster": recluster,
    "annotated": annotated,
    "derive_batch": derive_batch,
    "batch_recluster": batch_recluster,
    "batch_annotated": batch_annotated,
}
