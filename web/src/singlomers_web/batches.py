"""Batch pre-flight checks and the estimate of the bytes that a batch writes (designs/batch-inference.org)."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import secrets
import tarfile
import time
from pathlib import Path

import anndata
import h5py
import numpy as np

from singlomers_web.batch_derive import gene_leaderboard
from singlomers_web.clamps import resolve_clamps_for_sample
from singlomers_web.client import RunFailed
from singlomers_web.derive import annotated
from singlomers_web.runs import TASK_ARGUMENTS, check_run_preflight, input_options, validate_arguments
from singlomers_web.samples import BadSample, used_bytes
from singlomers_web.settings import Settings
from singlomers_web.store import END_STATES, Store
from singlomers_web.vocab import resolve_model_hidden_size

MAX_BATCH_SAMPLES = 64
DEFAULT_WIDTH = 1024  # the width of the built-in 100m weights, used when resolve_model_hidden_size() gives None
# A real run of 3 steps on 16,315 cells x 3,000 genes wrote 5.9 bytes per cell, gene and step into output.h5ad and
# the sim_step_<k>.csc columns (Measurement, Results, 2026-12-17). 8 bytes is the bound: a value of a step is 1
# float32 and 1 int32 index in the output, and the same again in the CSC copy, at a density of at most 50 %.
SIMULATION_BYTES_PER_VALUE = 8


def estimated_output_bytes(
    task: str, cells: int, *, width: int | None, classes: int | None, genes: int, steps: int
) -> int:
    """The estimate for 1 sample. ValueError for a task that is not known."""
    if task == "embedding":
        return cells * (width or DEFAULT_WIDTH) * 4
    if task == "classification":
        return cells * max(1, classes or 1) * 4
    if task == "simulation":
        return cells * genes * max(1, steps) * SIMULATION_BYTES_PER_VALUE
    raise ValueError(f"unknown task {task!r}")


def estimate_request_bytes(sample: dict) -> int:
    """The bound of the request body of 1 sample: the body holds X, the positions, and the index of the sample file."""
    return int(sample["bytes"])


async def check_sample_for_batch(
    state, sample: dict, payload: dict, raw: dict, arguments: dict, width: int | None
) -> dict:
    """1 item of BatchCheckResponse. It reads the stored scan and 1 or 2 columns, and no part of X.

    `raw` are the arguments of the form, which check_run_preflight() validates. `arguments` is their validated form.
    """
    task, policy = payload["task"], payload.get("input_policy") or {}
    item = {
        "sample_id": sample["id"],
        "sample_name": sample["name"],
        "cells": sample["cells"],
        "genes": sample["genes"],
        "resolved_input": None,
        "form": None,
        "estimated_bytes": None,
        "estimated_output_bytes": None,
        "clamps": None,
        "action": None,
    }
    try:
        chosen = input_options(json.loads(sample["summary"]), policy)
        report = await check_run_preflight(
            state, {**payload, "sample_id": sample["id"], "input": chosen, "arguments": raw, "_width": width}
        )
    except (ValueError, BadSample) as error:
        item.update(
            passed=False,
            checks=[{"code": "bad_input", "level": "error", "scope": "inference", "message": str(error)}],
        )
        return item
    checks = report.to_dict(include_stats=False)["checks"]
    item["resolved_input"] = chosen
    if task == "simulation" and arguments.get("clamps"):
        path = state.settings.data_dir / "samples" / sample["id"] / "sample.h5ad"
        try:
            item["clamps"], _ = await asyncio.to_thread(
                resolve_clamps_for_sample, path, chosen["gene_key"], arguments["clamps"]
            )
        except ValueError:
            pass  # check_run_preflight() already added clamp_gene_invalid
    size = estimate_request_bytes(sample)
    item["estimated_bytes"] = size
    try:
        item["form"] = state.queue.form(size, task=task, classifier_id=payload.get("classifier_id"))
    except RunFailed as error:
        checks.append({"code": "no_request_form", "level": "error", "scope": "inference", "message": str(error)})
    classes = None
    if payload.get("classifier_id"):
        clf = state.store.get_classifier(payload["classifier_id"])
        classes = len(json.loads(clf["classes"])) if clf else None
    item["estimated_output_bytes"] = estimated_output_bytes(
        task,
        sample["cells"],
        width=width,
        classes=classes,
        genes=sample["genes"],
        steps=int(arguments.get("num_steps", 1)),
    )
    if any(c.get("action") == "run_qc" for c in checks):
        item["action"] = "run_qc"
    item["checks"] = checks
    item["passed"] = report.passed and item["form"] is not None
    return item


def validate_batch_payload(payload: dict) -> tuple[dict, dict]:
    """(raw, validated) arguments of a batch, with an explicit min_cells_per_sample. ValueError for a bad payload."""
    ids = payload.get("sample_ids")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("sample_ids is a list of strings")
    if len(set(ids)) != len(ids):
        raise ValueError("sample_ids has a sample 2 times")
    if not 2 <= len(ids) <= MAX_BATCH_SAMPLES:
        raise ValueError(f"a batch has 2 to {MAX_BATCH_SAMPLES} samples, not {len(ids)}")
    if payload.get("task") not in TASK_ARGUMENTS:
        raise ValueError("the task is embedding, simulation, or classification")
    raw = dict(payload.get("arguments") or {})
    if raw.get("min_cells_per_sample") in (None, ""):
        raw["min_cells_per_sample"] = 100  # the default of the pipeline, written explicitly (open question 35)
    return raw, validate_arguments(payload["task"], raw)


async def check_batch_preflight(state, payload: dict) -> dict:
    """BatchCheckResponse. LookupError for an unknown sample, ValueError for a bad payload."""
    raw, arguments = validate_batch_payload(payload)
    marks = ", ".join("?" for _ in payload["sample_ids"])
    rows = {
        row["id"]: row
        for row in state.store.all(f"SELECT * FROM samples WHERE id IN ({marks})", *payload["sample_ids"])
    }
    missing = [i for i in payload["sample_ids"] if i not in rows]
    if missing:
        raise LookupError(f"unknown samples {missing}")
    width = await resolve_model_hidden_size(state.training, payload.get("model"))
    items = [
        await check_sample_for_batch(state, rows[i], payload, raw, arguments, width) for i in payload["sample_ids"]
    ]
    used = await asyncio.to_thread(used_bytes, state.settings.data_dir)
    output = sum(i["estimated_output_bytes"] or 0 for i in items)
    checks = []
    if used + output > state.settings.max_data_bytes:
        checks.append(
            {
                "code": "data_dir_too_small",
                "level": "error",
                "scope": "inference",
                "message": f"the batch writes about {output} bytes, and the data directory has "
                f"{max(0, state.settings.max_data_bytes - used)} bytes free",
            }
        )
    cells = sum(i["cells"] for i in items)
    if payload["task"] == "embedding" and cells > state.settings.max_batch_embedding_cells:
        checks.append(
            {
                "code": "embedding_landmarks",
                "level": "info",
                "scope": "inference",
                "message": f"{cells} cells: the joint UMAP and Leiden use a landmark set "
                f"(max_batch_embedding_cells {state.settings.max_batch_embedding_cells})",
            }
        )
    totals = {
        "samples": len(items),
        "cells": cells,
        "estimated_request_bytes": sum(i["estimated_bytes"] or 0 for i in items),
        "estimated_output_bytes": output,
        "used_bytes": used,
        "max_data_bytes": state.settings.max_data_bytes,
        "body_runs": sum(i["form"] == "body" for i in items),
        "uri_runs": sum(i["form"] == "uri" for i in items),
        "blocked_samples": sum(not i["passed"] for i in items),
        "warning_samples": sum(any(c["level"] == "warning" for c in i["checks"]) for i in items),
        "checks": checks,
    }
    passed = all(i["passed"] for i in items) and not any(c["level"] == "error" for c in checks)
    return {"passed": passed, "totals": totals, "items": items, "arguments": arguments}


def format_run(row: dict, sample_name: str | None = None) -> dict:
    out = dict(row)
    out["arguments"] = json.loads(row["arguments"])
    out["input"] = json.loads(row["input"])
    out["sanity_report"] = json.loads(row["sanity_report"]) if row.get("sanity_report") else None
    if sample_name is not None:
        out["sample_name"] = sample_name
    return out


def download_name(sample_name: str, task: str, run_id: int, suffix: str) -> str:
    """A file name from the sample name: only letters, digits, `.`, `-` and `_` stay."""
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(sample_name).stem)[:80] or "sample"
    return f"{stem}-{task}-{run_id}.{suffix}"


def format_batch(store: Store, batch_id: int, ahead: dict[int, int] | None = None) -> dict | None:
    """The Batch of the API, or None. `ahead` is runs_ahead_map(model) when the caller has it already."""
    row = store.one("SELECT * FROM batches WHERE id = ?", batch_id)
    if row is None:
        return None
    runs = store.all(
        "SELECT r.*, s.name AS sample_name FROM runs r JOIN samples s ON s.id = r.sample_id "
        "WHERE r.batch_id = ? ORDER BY r.batch_order",
        batch_id,
    )
    ahead = store.runs_ahead_map(row["model"]) if ahead is None else ahead
    out = {**row, "arguments": json.loads(row["arguments"]), "input_policy": json.loads(row["input_policy"])}
    out["runs"] = []
    for run in runs:
        name = run.pop("sample_name")
        out["runs"].append({**format_run(run, name), "runs_ahead": ahead.get(run["id"])})
    states = [r["state"] for r in runs]
    out.update(
        done_runs=states.count("done"),
        failed_runs=states.count("failed"),
        cancelled_runs=states.count("cancelled"),
        active_runs=sum(s not in END_STATES for s in states),
        runs_ahead=min((ahead[r["id"]] for r in runs if r["id"] in ahead), default=None),
    )
    return out


def _flusher(buf: io.StringIO):
    def flush() -> str:
        text = buf.getvalue()
        buf.seek(0)
        buf.truncate(0)
        return text

    return flush


def iter_batch_summary_csv(view: dict):
    """The cohort summary: the class counts and shares of each sample (classification), the cluster-by-sample counts
    with mix_h (embedding), or the scores of each sample (simulation)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    flush = _flusher(buf)
    if view["task"] == "classification":
        labels = view["classification"]["labels"]
        writer.writerow(
            [
                "run_id",
                "sample_id",
                "sample_name",
                "cells",
                "mean_confidence",
                "low_margin_cells",
                *[f"count:{label}" for label in labels],
                *[f"share:{label}" for label in labels],
            ]
        )
        for row in view["classification"]["per_sample"]:
            writer.writerow(
                [
                    row["run_id"],
                    row["sample_id"],
                    row["sample_name"],
                    row["cells"],
                    row["mean_confidence"],
                    row["low_margin_cells"],
                    *row["counts"],
                    *row["shares"],
                ]
            )
    elif view["task"] == "embedding":
        samples = view["samples"]
        writer.writerow(["cluster", "cells", "mix_h", *[f"cells:{s['run_id']}" for s in samples]])
        for cluster, (counts, mix) in enumerate(zip(view["cluster_by_sample"], view["mixing_entropy"], strict=True)):
            writer.writerow([cluster, sum(counts), mix, *counts])
    else:
        keys = (
            "scored_cells",
            "model_gene_r",
            "baseline_gene_r",
            "gain_gene_r",
            "model_cell_r",
            "baseline_cell_r",
        )
        writer.writerow(["run_id", "sample_id", "sample_name", "cells", *keys, "clamps"])
        for row in view["per_sample"]:
            clamps = "+".join(f"{c['id']}:{c['token']}" for c in row["clamps"])
            values = ["" if row[k] is None else row[k] for k in keys]
            writer.writerow([row["run_id"], row["sample_id"], row["sample_name"], row["cells"], *values, clamps])
    yield flush()


def iter_batch_table_csv(settings: Settings, batch: dict, members: list[dict], view: dict, *, step: int | None = None):
    """CSV text in chunks of 2,000 rows. Cell rows start with run_id, sample_id, sample_name, cell_id."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    flush = _flusher(buf)

    if batch["task"] == "simulation":
        views = [json.loads((settings.data_dir / "runs" / str(m["id"]) / "view.json").read_text()) for m in members]
        ids = [m["id"] for m in members]
        writer.writerow(
            [
                "gene_id",
                "symbol",
                "samples_present",
                "median_r_model",
                "iqr_r_model",
                "median_r_baseline",
                "median_gain",
                *[f"r_model:{i}" for i in ids],
            ]
        )

        def cell(value) -> object:
            return "" if value is None else value

        for n, row in enumerate(gene_leaderboard(views, ids, step), start=1):
            writer.writerow(
                [
                    row["id"],
                    row["symbol"] or "",
                    row["samples_present"],
                    cell(row["median_model_r"]),
                    cell(row["iqr_model_r"]),
                    cell(row["median_baseline_r"]),
                    cell(row["median_gain"]),
                    *[cell(row["per_sample_model_r"].get(i)) for i in ids],
                ]
            )
            if n % 2000 == 0:
                yield flush()
        yield flush()
        return
    folder = settings.data_dir / "batches" / str(batch["id"]) / "columns"
    names = (
        ["cluster", "umap_1", "umap_2", "pca_1", "pca_2"]
        if batch["task"] == "embedding"
        else ["pred_class", "confidence", "margin"]
    )
    columns = {
        n: np.fromfile(folder / f"{n}.bin", dtype="<u2" if n in ("cluster", "pred_class") else "<f4")
        for n in ("x", "y", *names)
    }
    labels = view["classification"]["labels"] if batch["task"] == "classification" else None
    writer.writerow(["run_id", "sample_id", "sample_name", "cell_id", "x", "y", *names])
    yield flush()
    for member, sample in zip(members, view["samples"], strict=True):
        with h5py.File(settings.data_dir / "samples" / member["sample_id"] / "sample.h5ad", "r") as file:
            cell_ids = [str(v) for v in anndata.io.read_elem(file["obs"]).index]
        for i, cell_id in enumerate(cell_ids):
            k = sample["offset"] + i
            values = [labels[int(columns[n][k])] if n == "pred_class" else columns[n][k] for n in names]
            writer.writerow(
                [
                    member["id"],
                    member["sample_id"],
                    member["sample_name"],
                    cell_id,
                    f"{columns['x'][k]:.4f}",
                    f"{columns['y'][k]:.4f}",
                    *values,
                ]
            )
            if (i + 1) % 2000 == 0:
                yield flush()
        yield flush()


def _tar_entry(name: str, size: int) -> bytes:
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = size, 0o600, int(time.time())
    return info.tobuf(format=tarfile.PAX_FORMAT)


def _padding(size: int) -> bytes:
    return b"\0" * (-size % tarfile.BLOCKSIZE)


def iter_batch_tar(settings: Settings, batch: dict, members: list[dict], kind: str):
    """manifest.json, summary.csv, and 1 file for each done member: the raw output or a temporary annotated h5ad."""
    view = json.loads((settings.data_dir / "batches" / str(batch["id"]) / "view.json").read_text())
    summary = "".join(iter_batch_summary_csv(view)).encode()
    manifest = json.dumps(
        {
            "batch": {k: batch[k] for k in ("id", "name", "model", "task", "arguments")},
            "members": [
                {"run_id": m["id"], "sample_id": m["sample_id"], "sample_name": m["sample_name"]} for m in members
            ],
            "kind": kind,
        }
    ).encode()
    for name, data in (("manifest.json", manifest), ("summary.csv", summary)):
        yield _tar_entry(name, len(data)) + data + _padding(len(data))
    suffix = {"embedding": "npy", "classification": "npz"}.get(batch["task"], "h5ad")
    for member in members:
        sample = {"id": member["sample_id"], "name": member["sample_name"]}
        if kind == "annotated":
            path = settings.data_dir / "tmp" / f"download-{secrets.token_hex(8)}.h5ad"
            annotated(settings, member, sample, path)  # 1 temporary file at a time
            name = download_name(member["sample_name"], batch["task"], member["id"], "h5ad")
        else:
            path = settings.data_dir / "runs" / str(member["id"]) / f"output.{suffix}"
            name = download_name(member["sample_name"], batch["task"], member["id"], suffix)
        try:
            size = path.stat().st_size
            yield _tar_entry(name, size)
            with open(path, "rb") as file:
                while chunk := file.read(1 << 20):
                    yield chunk
            yield _padding(size)
        finally:
            if kind == "annotated":
                path.unlink(missing_ok=True)
    yield b"\0" * (2 * tarfile.BLOCKSIZE)  # the end of the archive
