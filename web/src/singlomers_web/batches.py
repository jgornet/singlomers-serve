"""Batch pre-flight checks and the estimate of the bytes that a batch writes (designs/batch-inference.org)."""

from __future__ import annotations

import asyncio
import json

from singlomers_web.clamps import resolve_clamps_for_sample
from singlomers_web.client import RunFailed
from singlomers_web.runs import TASK_ARGUMENTS, check_run_preflight, input_options, validate_arguments
from singlomers_web.samples import BadSample, used_bytes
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
