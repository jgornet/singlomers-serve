"""FastAPI application factory and HTTP routes."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import itertools
import json
import os
import secrets
import shutil
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import anndata
import h5py
import httpx
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.concurrency import iterate_in_threadpool

from singlomers_web.agent_format import (
    build_training_agent_digest,
    iter_run_records_jsonl,
    parse_record_query,
    render_run_markdown,
    run_block,
    write_run_agent_digest,
)
from singlomers_web.auth import (
    AuthError,
    api_auth_router,
    api_users_router,
    clear_cookie,
    is_secure_request,
    oauth_router,
    require_user,
    session_cookie_name,
)
from singlomers_web.batch_derive import (
    batch_clusters_again,
    batch_column,
    batch_members,
    compare_batch_classification_obs,
)
from singlomers_web.batches import (
    check_batch_preflight,
    download_name,
    format_batch,
    format_run,
    iter_batch_summary_csv,
    iter_batch_table_csv,
    iter_batch_tar,
)
from singlomers_web.clamps import resolve_clamps_for_sample, sample_genes
from singlomers_web.client import EndpointClient, RunFailed
from singlomers_web.derive import annotated, clusters_again, compare_classification_obs, run_column
from singlomers_web.runs import (
    ARGUMENTS,
    TASK_ARGUMENTS,
    RunQueue,
    check_run_preflight,
    input_options,
    validate_arguments,
)
from singlomers_web.samples import (
    ARCHIVE_TYPES,
    BadSample,
    DataFull,
    TooLarge,
    add_h5ad,
    format_sample,
    invalidate_used_bytes,
    preprocess_sample,
    receive,
    sample_column,
    used_bytes,
)
from singlomers_web.settings import BODY_LIMIT, Settings
from singlomers_web.store import END_STATES, Store
from singlomers_web.training import (
    RECIPES,
    TrainingError,
    TrainingManager,
    format_training_job,
    validate_skops_bytes,
)
from singlomers_web.vocab import resolve_model_vocabulary
from singlomers_web.xenium import add_xenium

api_router = APIRouter(dependencies=[Depends(require_user)])
BUSY_CLUSTERS: set[int] = set()  # the runs whose clusters are computed now
BATCH_READERS: dict[int, int] = {}  # open export streams of each batch (open question 37)
BUSY_BATCH_CLUSTERS: set[int] = set()  # the batches whose clusters are computed now
STATE_TYPES = ("application/json", "application/x-hdf5", "application/zip", "application/x-tar", "application/gzip")


def _actor_id(request: Request) -> int | None:
    user = getattr(request.state, "user", None)
    return int(user["id"]) if user is not None else None


def blocked(report) -> JSONResponse:
    """HTTP 400 for a pre-flight check with an error: the messages of the errors and each check."""
    errors = [c.message for c in report.checks if c.level == "error"]
    body = {"error": "; ".join(errors), "checks": [c.to_dict() for c in report.checks]}
    return JSONResponse(body, status_code=400)


def fail(status: int, message: str) -> JSONResponse:
    """An error in the form of the server: {"error": "<message>"}."""
    return JSONResponse({"error": message}, status_code=status)


class AccessGuard:
    """ASGI middleware. It adds no CORS header, so a page of another origin cannot read an answer (rule 1)."""

    def __init__(self, app, allowed_hosts: tuple[str, ...]):
        self.app = app
        self.allowed = {host.lower() for host in allowed_hosts}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {name.decode("latin-1").lower(): value.decode("latin-1") for name, value in scope["headers"]}
        host = headers.get("host", "").lower()
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host  # "[::1]:8080" and "[::1]"
        if name not in self.allowed and host not in self.allowed:
            return await fail(421, "the Host header is not a host of this application")(scope, receive, send)  # rule 3
        if scope["method"] == "OPTIONS":
            return await fail(403, "the application answers no preflight")(scope, receive, send)
        if scope["method"] not in ("GET", "HEAD"):
            kind = headers.get("content-type", "").split(";")[0].strip().lower()
            # Rule 2: a browser sends these types, or this header, to another origin only after a preflight.
            if kind not in STATE_TYPES and headers.get("x-singlomers-web") != "1":
                return await fail(
                    403,
                    "a request that changes state needs a JSON, h5ad or archive body, "
                    "or the header X-Singlomers-Web: 1",
                )(scope, receive, send)
        return await self.app(scope, receive, send)


@api_router.get("/config")
async def get_config(request: Request):
    settings: Settings = request.app.state.settings
    used = await asyncio.to_thread(used_bytes, settings.data_dir)
    return {
        "body_limit": BODY_LIMIT,
        "max_upload_bytes": settings.max_upload_bytes,
        "max_uri_bytes": settings.max_uri_bytes,
        "max_data_bytes": settings.max_data_bytes,
        "used_bytes": used,
        "uri": bool(settings.s3_bucket),
        "training_enabled": settings.training_enabled,
        "training_recipes": list(RECIPES),
        "max_gpu_seconds_cap": settings.max_gpu_seconds_cap,
        "preempt_mode": settings.preempt_mode,
        "tasks": list(TASK_ARGUMENTS.keys()),
        "arguments": {name: kind.__name__ for name, kind in ARGUMENTS.items()},
        "task_arguments": {
            task: {name: kind.__name__ for name, kind in args.items()} for task, args in TASK_ARGUMENTS.items()
        },
    }


@api_router.get("/models")
async def list_models(request: Request):
    client: EndpointClient = request.app.state.client
    if client.list_error == "the model list was not read yet":
        await client.models()
    states = await client.states()
    models = []
    for item in client.listed:
        merged = dict(item)
        state = states.get(item["name"])
        if state:
            merged.update(state)
        models.append(merged)
    return {
        "models": models,
        "list_error": client.list_error,
        "spoke_error": client.spoke_error,
    }


@api_router.put("/samples")
async def put_sample(request: Request, name: str, min_counts: int = 20, compact: int = 0):
    state = request.app.state
    settings, store = state.settings, state.store
    if await asyncio.to_thread(used_bytes, settings.data_dir) >= settings.max_data_bytes:
        return fail(507, f"the data directory is at its limit of {settings.max_data_bytes} bytes")
    kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if kind != "application/x-hdf5" and kind not in ARCHIVE_TYPES:
        return fail(415, "the upload is an h5ad file (application/x-hdf5) or a Xenium archive (zip, tar, tar.gz)")
    if not 0 <= min_counts <= 1_000_000:
        return fail(400, "min_counts is a whole number from 0 to 1,000,000")
    try:
        path, sha, _size = await receive(request.stream(), settings.data_dir / "tmp", settings.max_upload_bytes)
    except TooLarge as error:
        return fail(413, str(error))
    try:
        # The column store reads all of X: 1 whole-matrix operation at a time (open question 47).
        async with state.matrix_lock:
            if kind == "application/x-hdf5":
                row = await asyncio.to_thread(add_h5ad, settings, store, path, sha, name)
            else:
                row = await asyncio.to_thread(add_xenium, settings, store, path, sha, name, min_counts)
    except BadSample as error:
        return fail(400, str(error))
    except TooLarge as error:
        return fail(413, str(error))
    finally:
        path.unlink(missing_ok=True)  # add_h5ad moved the file when it kept it
    actor = _actor_id(request)
    if actor is not None:
        store.run(
            "UPDATE samples SET created_by_user_id = COALESCE(created_by_user_id, ?) WHERE id = ?", actor, row["id"]
        )
        store.record_action(actor, "upload_sample", str(row["id"]))
    if compact:  # an agent: no 320 KiB preview (designs/agent-mcp.org)
        return format_sample(store, store.one("SELECT * FROM samples WHERE id = ?", row["id"]), compact=True)
    return row


@api_router.get("/samples")
async def list_samples(request: Request, compact: int = 0):
    store: Store = request.app.state.store
    rows = store.all("SELECT * FROM samples ORDER BY created_at DESC, id DESC")
    return [format_sample(store, row, compact=bool(compact)) for row in rows]


@api_router.get("/samples/{sample_id}")
async def get_sample(request: Request, sample_id: str, compact: int = 0):
    store: Store = request.app.state.store
    row = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if row is None:
        return fail(404, f"unknown sample {sample_id!r}")
    return format_sample(store, row, compact=bool(compact))


@api_router.get("/samples/{sample_id}/genes")
async def get_sample_genes(request: Request, sample_id: str, gene_key: str | None = None):
    store: Store = request.app.state.store
    settings: Settings = request.app.state.settings
    row = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if row is None:
        return fail(404, f"unknown sample {sample_id!r}")
    summary = json.loads(row["summary"])
    chosen_key = gene_key or summary.get("gene_key") or "index"
    sample_h5ad = settings.data_dir / "samples" / sample_id / "sample.h5ad"
    try:
        genes = await asyncio.to_thread(sample_genes, sample_h5ad, chosen_key)
    except ValueError as error:
        return fail(400, str(error))
    return {"gene_key": chosen_key, "genes": genes}


@api_router.get("/samples/{sample_id}/columns/{name:path}")
async def get_sample_column(request: Request, sample_id: str, name: str, coordinates_key: str | None = None):
    store: Store = request.app.state.store
    settings: Settings = request.app.state.settings
    row = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if row is None:
        return fail(404, f"unknown sample {sample_id!r}")
    sample_dir = settings.data_dir / "samples" / sample_id
    try:
        data = await asyncio.to_thread(sample_column, sample_dir, name, coordinates_key)
    except (KeyError, ValueError, StopIteration):
        return fail(404, f"unknown column {name!r}")
    return Response(content=data, media_type="application/octet-stream")


@api_router.get("/samples/{sample_id}/file")
async def download_sample(request: Request, sample_id: str):
    store: Store = request.app.state.store
    settings: Settings = request.app.state.settings
    row = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if row is None:
        return fail(404, f"unknown sample {sample_id!r}")
    target = settings.data_dir / "samples" / sample_id / "sample.h5ad"
    if not target.is_file():
        return fail(404, "sample file is missing")
    filename = row["name"] if row["name"].endswith(".h5ad") else f"{row['name']}.h5ad"
    return FileResponse(target, media_type="application/x-hdf5", filename=filename)


@api_router.delete("/samples/{sample_id}")
async def delete_sample(request: Request, sample_id: str):
    store: Store = request.app.state.store
    settings: Settings = request.app.state.settings
    row = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if row is None:
        return fail(404, f"unknown sample {sample_id!r}")
    batch = store.one(
        "SELECT DISTINCT b.id, b.name FROM runs r JOIN batches b ON b.id = r.batch_id WHERE r.sample_id = ? LIMIT 1",
        sample_id,
    )
    if batch is not None:  # consideration 9
        return fail(409, f"sample {sample_id!r} is in batch #B{batch['id']} ({batch['name']}); delete the batch first")
    active = store.one(
        "SELECT id FROM runs WHERE sample_id = ? AND state IN ('running', 'waiting', 'deriving') LIMIT 1",
        sample_id,
    )
    if active is not None:
        return fail(409, f"sample {sample_id!r} has an active run ({active['id']})")
    if sample_id in request.app.state.preprocessing:
        return fail(409, f"sample {sample_id!r} is the input of a preprocess call")
    runs = store.all("SELECT id FROM runs WHERE sample_id = ?", sample_id)
    # The derived samples stay, with their provenance; they lose only the link (open question 23).
    store.run("UPDATE samples SET parent_sample_id = NULL WHERE parent_sample_id = ?", sample_id)
    store.run("DELETE FROM runs WHERE sample_id = ?", sample_id)
    store.run("DELETE FROM samples WHERE id = ?", sample_id)
    for run in runs:
        shutil.rmtree(settings.data_dir / "runs" / str(run["id"]), ignore_errors=True)
    shutil.rmtree(settings.data_dir / "samples" / sample_id, ignore_errors=True)
    invalidate_used_bytes(settings.data_dir)
    store.record_action(_actor_id(request), "delete_sample", f"{sample_id} ({row['name']})")
    return {"deleted": sample_id}


@api_router.post("/samples/{sample_id}/preprocess")
async def post_preprocess_sample(request: Request, sample_id: str):
    """Preprocess & QC of a raw sample: a dry run gives the report, a run stores a 1-hop derived sample."""
    state = request.app.state
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("the body is a JSON object")
        target_model = payload.get("target_model") or None
        target_vocab = await resolve_model_vocabulary(state.training, target_model)
    except ValueError as error:
        return fail(400, f"bad preprocess request: {error}")
    if target_model is not None and target_vocab is None:
        return fail(400, f"the gene vocabulary of {target_model!r} is not known; select a base model or no model")
    async with state.matrix_lock:  # 1 whole-matrix operation at a time (open question 33, open question 47)
        row = state.store.one("SELECT * FROM samples WHERE id = ?", sample_id)
        if row is None:
            return fail(404, f"unknown sample {sample_id!r}")
        state.preprocessing.add(sample_id)
        try:
            result = await asyncio.to_thread(preprocess_sample, state.settings, state.store, row, payload, target_vocab)
        except (BadSample, ValueError, KeyError, TypeError) as error:
            return fail(400, str(error))
        except TooLarge as error:
            return fail(413, str(error))
        except DataFull as error:
            return fail(507, str(error))
        finally:
            state.preprocessing.discard(sample_id)
    actor = _actor_id(request)
    if actor is not None and isinstance(result, dict) and isinstance(result.get("sample"), dict):
        derived_id = result["sample"].get("id")
        if derived_id:
            state.store.run(
                "UPDATE samples SET created_by_user_id = COALESCE(created_by_user_id, ?) WHERE id = ?",
                actor,
                derived_id,
            )
            state.store.record_action(actor, "preprocess_sample", str(derived_id))
    return result


async def callable_model_error(state, model: str) -> str | None:
    """The error of a model that the model list does not give as callable, or None."""
    if state.client.list_error == "the model list was not read yet":
        await state.client.models()
    listed = {entry["name"]: entry for entry in state.client.listed}
    if model not in listed or not listed[model]["callable"]:
        return f"the model list has no model {model!r} that the application can call"
    return None


@api_router.post("/runs")
async def post_run(request: Request):
    state = request.app.state
    try:
        payload = await request.json()
        sample_id, model, task = payload["sample_id"], payload["model"], payload["task"]
        given, options = payload.get("arguments", {}), payload["input"]
        classifier_id = payload.get("classifier_id") or None
        if task not in TASK_ARGUMENTS or not isinstance(given, dict) or not isinstance(options, dict):
            raise ValueError(
                "the task is embedding, simulation, or classification, and arguments and input are objects"
            )
        if classifier_id is not None and not isinstance(classifier_id, str):
            raise ValueError("classifier_id must be a string")
        arguments = validate_arguments(task, given)
    except (ValueError, KeyError, TypeError) as error:
        return fail(400, f"bad run: {error}")
    if task == "classification" and classifier_id:
        if state.store.get_classifier(classifier_id) is None:
            return fail(404, f"no classifier {classifier_id}")
    sample = state.store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if sample is None:
        return fail(404, f"no sample {sample_id}")
    summary = json.loads(sample["summary"])
    error = await callable_model_error(state, model)
    if error:
        return fail(400, error)
    try:
        chosen = input_options(summary, options)
        report = await check_run_preflight(state, payload)
    except (ValueError, BadSample) as error:
        return fail(400, f"bad input: {error}")
    if not report.passed:  # the run would fail on the GPU, or it would read raw counts (open question 29)
        return blocked(report)
    if task == "simulation" and "clamps" in arguments:
        sample_file = state.settings.data_dir / "samples" / sample["id"] / "sample.h5ad"
        try:
            canonical_clamps, _ = await asyncio.to_thread(
                resolve_clamps_for_sample, sample_file, chosen["gene_key"], arguments["clamps"]
            )
        except ValueError as error:
            return fail(400, f"bad clamps: {error}")
        arguments["clamps"] = canonical_clamps
    if await asyncio.to_thread(used_bytes, state.settings.data_dir) >= state.settings.max_data_bytes:
        return fail(507, f"the data directory is at its limit of {state.settings.max_data_bytes} bytes")
    arguments["gene_key"] = "index"  # the gene IDs are in the index of the body
    if chosen["sample_key"]:
        arguments["sample_key"] = chosen["sample_key"]
    now = datetime.now(UTC).isoformat(timespec="seconds")
    actor = _actor_id(request)
    run_id = state.store.run(
        "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at, classifier_id, "
        "sanity_report, created_by_user_id) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)",
        sample_id,
        model,
        task,
        json.dumps(arguments),
        json.dumps(chosen),
        now,
        classifier_id if task == "classification" else None,
        json.dumps(report.to_dict(include_stats=False)),
        actor,
    )
    state.store.join_ring(actor or 0, model)  # a user with no queued run joins the user ring at its tail
    state.store.record_action(actor, "start_run", f"#{run_id} ({task})")
    state.queue.submit(model)
    row = state.store.one("SELECT * FROM runs WHERE id = ?", run_id)
    assert row is not None
    return JSONResponse(format_run(row, sample["name"]), status_code=201)


@api_router.post("/runs/check")
async def post_run_check(request: Request):
    """The checks of a run form, before the run: no part of X is read and no model is woken."""
    try:
        payload = await request.json()
        if payload.get("task") not in TASK_ARGUMENTS:
            raise ValueError("the task is embedding, simulation, or classification")
        report = await check_run_preflight(request.app.state, payload)
    except LookupError as error:
        return fail(404, str(error))
    except (ValueError, KeyError, TypeError, AttributeError, BadSample) as error:
        return fail(400, f"bad run: {error}")
    return report.to_dict(include_stats=False)


@api_router.get("/runs")
async def list_runs(request: Request, sample: str | None = None, active: int = 0, standalone: int = 0):
    store: Store = request.app.state.store
    clauses: list[str] = []
    params: list[object] = []
    if sample:
        clauses.append("r.sample_id = ?")
        params.append(sample)
    if active:
        clauses.append("r.state NOT IN ('done', 'failed', 'cancelled')")
    if standalone:
        clauses.append("r.batch_id IS NULL")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = store.all(
        f"SELECT r.*, s.name AS sample_name FROM runs r "
        f"JOIN samples s ON s.id = r.sample_id {where} ORDER BY r.id DESC",
        *params,
    )
    # 1 runs_ahead_map() for each model with a queued run in the page
    ahead = {model: store.runs_ahead_map(model) for model in {r["model"] for r in rows if r["state"] == "queued"}}
    return [
        {
            **format_run({k: v for k, v in row.items() if k != "sample_name"}, row["sample_name"]),
            "runs_ahead": ahead.get(row["model"], {}).get(row["id"]),
        }
        for row in rows
    ]


@api_router.get("/runs/{run_id}")
async def get_run(request: Request, run_id: int):
    store: Store = request.app.state.store
    row = store.one(
        "SELECT r.*, s.name AS sample_name FROM runs r JOIN samples s ON s.id = r.sample_id WHERE r.id = ?",
        run_id,
    )
    if row is None:
        return fail(404, f"unknown run {run_id}")
    return format_run({k: v for k, v in row.items() if k != "sample_name"}, row["sample_name"])


@api_router.post("/runs/{run_id}/cancel")
async def cancel_run(request: Request, run_id: int):
    store: Store = request.app.state.store
    row = store.one("SELECT * FROM runs WHERE id = ?", run_id)
    if row is None:
        return fail(404, f"unknown run {run_id}")
    if not request.app.state.queue.cancel(run_id):
        return fail(409, f"run {run_id} is {row['state']} and cannot be cancelled")
    updated = store.one("SELECT * FROM runs WHERE id = ?", run_id)
    assert updated is not None
    return format_run(updated)


@api_router.delete("/runs/{run_id}")
async def delete_run(request: Request, run_id: int):
    store: Store = request.app.state.store
    settings: Settings = request.app.state.settings
    row = store.one("SELECT * FROM runs WHERE id = ?", run_id)
    if row is None:
        return fail(404, f"unknown run {run_id}")
    if row["batch_id"] is not None:  # batch membership does not change (open question 15)
        return fail(409, f"run {run_id} belongs to batch {row['batch_id']}; delete the batch or run it again")
    if row["state"] not in END_STATES:
        return fail(409, f"run {run_id} is {row['state']}; cancel it before deleting")
    store.run("DELETE FROM runs WHERE id = ?", run_id)
    shutil.rmtree(settings.data_dir / "runs" / str(run_id), ignore_errors=True)
    invalidate_used_bytes(settings.data_dir)
    store.record_action(_actor_id(request), "delete_run", f"#{run_id}")
    return {"deleted": run_id}


@api_router.get("/runs/{run_id}/view")
async def get_run_view(request: Request, run_id: int):
    store: Store = request.app.state.store
    settings: Settings = request.app.state.settings
    row = store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", run_id)
    if row is None:
        return fail(404, f"no run {run_id} in the state done")
    view_path = settings.data_dir / "runs" / str(run_id) / "view.json"
    if not view_path.is_file():
        return fail(404, f"view for run {run_id} is missing")
    return JSONResponse(json.loads(view_path.read_text()))


@api_router.get("/runs/{run_id}/columns/{name:path}")
async def get_run_column(request: Request, run_id: int, name: str):
    store: Store = request.app.state.store
    settings: Settings = request.app.state.settings
    row = store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", run_id)
    if row is None:
        return fail(404, f"no run {run_id} in the state done")
    try:
        data = await asyncio.to_thread(run_column, settings, row, name)
    except (KeyError, ValueError, StopIteration):
        return fail(404, f"unknown column {name!r}")
    return Response(content=data, media_type="application/octet-stream")


@api_router.post("/runs/{run_id}/clusters")
async def post_clusters(run_id: int, request: Request):
    state = request.app.state
    run = state.store.one("SELECT * FROM runs WHERE id = ?", run_id)
    try:
        resolution = float((await request.json())["resolution"])
    except (ValueError, KeyError, TypeError):
        return fail(400, 'the body is {"resolution": <number>}')
    if run is None or run["task"] != "embedding" or run["state"] != "done":
        return fail(404, f"no embedding run {run_id} in the state done")
    if not 0.1 <= resolution <= 5:
        return fail(400, "the resolution is a number from 0.1 to 5")
    if run_id in BUSY_CLUSTERS:
        return fail(409, "the clusters of this run are computed now")
    BUSY_CLUSTERS.add(run_id)
    try:
        folder = state.settings.data_dir / "runs" / str(run_id)
        return await asyncio.to_thread(clusters_again, folder, resolution, state.settings, state.store, run_id)
    except RunFailed as error:
        return fail(400, str(error))
    finally:
        BUSY_CLUSTERS.discard(run_id)


async def ensure_run_agent_digest(state, run_id: int) -> dict:
    agent_path = state.settings.data_dir / "runs" / str(run_id) / "agent.json"
    if agent_path.is_file():
        return json.loads(agent_path.read_text(encoding="utf-8"))
    lock = state.agent_locks.setdefault(run_id, asyncio.Lock())
    async with lock:
        if agent_path.is_file():
            return json.loads(agent_path.read_text(encoding="utf-8"))
        return await asyncio.to_thread(write_run_agent_digest, state.settings, state.store, run_id)


async def served_digest(state, run_id: int) -> dict | None:
    """The digest of a done run with the run block of now. None when the run is not done."""
    run = state.store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", run_id)
    if run is None:
        return None
    digest = await ensure_run_agent_digest(state, run_id)
    digest["run"] = {**digest.get("run", {}), **run_block(run)}
    return digest


@api_router.get("/runs/{run_id}/agent")
async def get_run_agent(run_id: int, request: Request):
    try:
        digest = await served_digest(request.app.state, run_id)
    except FileNotFoundError:
        return fail(404, "sample or view file is missing")
    return fail(404, f"no run {run_id} in the state done") if digest is None else JSONResponse(digest)


@api_router.get("/runs/{run_id}/report.md")
async def get_run_report_md(run_id: int, request: Request):
    try:
        digest = await served_digest(request.app.state, run_id)
    except FileNotFoundError:
        return fail(404, "sample or view file is missing")
    if digest is None:
        return fail(404, f"no run {run_id} in the state done")
    return Response(render_run_markdown(digest), media_type="text/markdown; charset=utf-8")


@api_router.get("/runs/{run_id}/records.jsonl")
async def get_run_records_jsonl(run_id: int, request: Request):
    state = request.app.state
    run = state.store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", run_id)
    if run is None:
        return fail(404, f"no run {run_id} in the state done")
    sample = state.store.one("SELECT * FROM samples WHERE id = ?", run["sample_id"])
    if sample is None:
        return fail(404, "sample file is missing")
    try:
        query = parse_record_query(request.query_params)
        gen = iter_run_records_jsonl(state.settings, run, sample, query)
        first = await asyncio.to_thread(next, gen)
    except ValueError as error:
        return fail(400, str(error))
    return StreamingResponse(itertools.chain([first], gen), media_type="application/x-ndjson")


@api_router.get("/runs/{run_id}/compare")
async def get_run_compare(run_id: int, request: Request, obs: str):
    state = request.app.state
    run = state.store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", run_id)
    if run is None or run["task"] != "classification":
        return fail(404, f"no classification run {run_id} in the state done")
    sample = state.store.one("SELECT * FROM samples WHERE id = ?", run["sample_id"])
    assert sample is not None
    try:
        return await asyncio.to_thread(compare_classification_obs, state.settings, run, sample, obs)
    except KeyError:
        return fail(404, f"unknown obs column {obs!r}")


@api_router.get("/runs/{run_id}/output")
async def get_run_output(run_id: int, request: Request):
    state = request.app.state
    run = state.store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", run_id)
    if run is None:
        return fail(404, f"no run {run_id} in the state done")
    sample = state.store.one("SELECT * FROM samples WHERE id = ?", run["sample_id"])
    assert sample is not None
    if run["task"] == "embedding":
        ext, media = "npy", "application/x-npy"
    elif run["task"] == "classification":
        ext, media = "npz", "application/octet-stream"
    else:
        ext, media = "h5ad", "application/x-hdf5"
    target = state.settings.data_dir / "runs" / str(run_id) / f"output.{ext}"
    if not target.is_file():
        return fail(404, f"output file for run {run_id} is missing")
    return FileResponse(target, media_type=media, filename=download_name(sample["name"], run["task"], run_id, ext))


@api_router.get("/runs/{run_id}/download")
async def get_download(run_id: int, request: Request):
    state = request.app.state
    run = state.store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", run_id)
    if run is None:
        return fail(404, f"no run {run_id} in the state done")
    sample = state.store.one("SELECT * FROM samples WHERE id = ?", run["sample_id"])
    assert sample is not None
    if run["batch_id"] is not None:  # annotated() reads the batch files only of a batch in the state done
        batch = state.store.one("SELECT state FROM batches WHERE id = ?", run["batch_id"])
        if batch is None or batch["state"] != "done":
            run = {**run, "batch_id": None}
    target = state.settings.data_dir / "tmp" / f"download-{secrets.token_hex(8)}.h5ad"
    try:
        await asyncio.to_thread(annotated, state.settings, run, sample, target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    name = download_name(sample["name"], run["task"], run_id, "h5ad")
    # The background task deletes the file after the last byte went.
    return FileResponse(
        target,
        media_type="application/x-hdf5",
        filename=name,
        background=BackgroundTask(target.unlink, missing_ok=True),
    )


def _iter_table_csv(settings: Settings, run: dict, sample: dict, *, step: int | None = None):
    folder = settings.data_dir / "runs" / str(run["id"])
    view = json.loads((folder / "view.json").read_text())
    buf = io.StringIO()
    writer = csv.writer(buf)
    if run["task"] == "embedding":
        with h5py.File(settings.data_dir / "samples" / sample["id"] / "sample.h5ad", "r") as h5:
            cell_ids = [str(v) for v in anndata.io.read_elem(h5["obs"]).index]
            coords_key = json.loads(run["input"])["coordinates_key"]
            xy = np.asarray(h5["obsm"][coords_key][:, :2], dtype="<f4")
        umap1 = np.fromfile(folder / "columns" / "umap_1.bin", dtype="<f4")
        umap2 = np.fromfile(folder / "columns" / "umap_2.bin", dtype="<f4")
        pca1 = np.fromfile(folder / "columns" / "pca_1.bin", dtype="<f4")
        pca2 = np.fromfile(folder / "columns" / "pca_2.bin", dtype="<f4")
        cluster = np.fromfile(folder / "columns" / "cluster.bin", dtype="<u2")
        writer.writerow(["cell_id", "x", "y", "cluster", "umap_1", "umap_2", "pca_1", "pca_2"])
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)
        for i, cid in enumerate(cell_ids):
            writer.writerow(
                [cid, f"{xy[i, 0]:.4f}", f"{xy[i, 1]:.4f}", int(cluster[i]), umap1[i], umap2[i], pca1[i], pca2[i]]
            )
            if (i + 1) % 2000 == 0:
                yield buf.getvalue()
                buf.seek(0)
                buf.truncate(0)
        if buf.tell():
            yield buf.getvalue()
    elif run["task"] == "classification":
        with h5py.File(settings.data_dir / "samples" / sample["id"] / "sample.h5ad", "r") as h5:
            cell_ids = [str(v) for v in anndata.io.read_elem(h5["obs"]).index]
            coords_key = json.loads(run["input"])["coordinates_key"]
            xy = np.asarray(h5["obsm"][coords_key][:, :2], dtype="<f4")
        labels = list(view["classification"]["labels"])
        pred = np.fromfile(folder / "columns" / "pred_class.bin", dtype="<u2")
        conf = np.fromfile(folder / "columns" / "confidence.bin", dtype="<f4")
        margin = np.fromfile(folder / "columns" / "margin.bin", dtype="<f4")
        probs = [np.fromfile(folder / "columns" / f"prob_{idx}.bin", dtype="<f4") for idx in range(len(labels))]
        writer.writerow(["cell_id", "x", "y", "pred_class", "confidence", "margin"] + [f"prob:{lbl}" for lbl in labels])
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)
        for i, cid in enumerate(cell_ids):
            writer.writerow(
                [cid, f"{xy[i, 0]:.4f}", f"{xy[i, 1]:.4f}", labels[int(pred[i])], f"{conf[i]:.6f}", f"{margin[i]:.6f}"]
                + [f"{p[i]:.6f}" for p in probs]
            )
            if (i + 1) % 2000 == 0:
                yield buf.getvalue()
                buf.seek(0)
                buf.truncate(0)
        if buf.tell():
            yield buf.getvalue()
    else:
        writer.writerow(["gene_id", "symbol", "r_model", "r_baseline", "mean"])
        genes = view["genes"]
        steps = view.get("steps") or []
        if step is not None and steps:
            model_r = steps[step - 1]["gene_r"]["model"]
        else:
            model_r = view["gene_r"]["model"]
        base_r = view["gene_r"]["baseline"]
        means = view["gene_r"].get("mean", [None] * len(genes))
        for g, mr, br, mn in zip(genes, model_r, base_r, means, strict=True):
            writer.writerow(
                [
                    g["id"],
                    g.get("symbol") or "",
                    "" if mr is None else mr,
                    "" if br is None else br,
                    "" if mn is None else mn,
                ]
            )
        yield buf.getvalue()


@api_router.get("/runs/{run_id}/table.csv")
async def get_table_csv(run_id: int, request: Request, step: int | None = None):
    state = request.app.state
    run = state.store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", run_id)
    if run is None:
        return fail(404, f"no run {run_id} in the state done")
    if step is not None and run["task"] == "simulation":
        view = json.loads((state.settings.data_dir / "runs" / str(run_id) / "view.json").read_text())
        num_steps = int(view.get("num_steps") or 1)
        if not 1 <= step <= num_steps:
            return fail(400, f"step must be from 1 to {num_steps}")
    sample = state.store.one("SELECT * FROM samples WHERE id = ?", run["sample_id"])
    assert sample is not None
    filename = download_name(sample["name"], run["task"], run_id, "csv")
    return StreamingResponse(
        _iter_table_csv(state.settings, run, sample, step=step),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@api_router.post("/batches/check")
async def post_batch_check(request: Request):
    """The checks of a batch form, before the batch: no part of X is read and no model is woken."""
    try:
        answer = await check_batch_preflight(request.app.state, await request.json())
    except LookupError as error:
        return fail(404, str(error))
    except (ValueError, KeyError, TypeError, AttributeError, BadSample) as error:
        return fail(400, f"bad batch: {error}")
    answer.pop("arguments")
    return answer


@api_router.post("/batches")
async def post_batch(request: Request):
    state = request.app.state
    if await asyncio.to_thread(used_bytes, state.settings.data_dir) >= state.settings.max_data_bytes:
        return fail(507, f"the data directory is at its limit of {state.settings.max_data_bytes} bytes")
    try:
        payload = await request.json()
        task, model = payload["task"], payload["model"]
        error = await callable_model_error(state, model)  # the check of POST /api/runs
        if error:
            return fail(400, error)
        answer = await check_batch_preflight(state, payload)
    except LookupError as error:
        return fail(404, str(error))
    except (ValueError, KeyError, TypeError, AttributeError, BadSample) as error:
        return fail(400, f"bad batch: {error}")
    if not answer["passed"]:
        answer.pop("arguments")
        return JSONResponse({"error": "the batch failed its checks", "checks": answer}, status_code=400)
    members = []
    for item in answer["items"]:
        arguments = {**answer["arguments"], "gene_key": "index"}  # the gene IDs are in the index of the body
        if item["resolved_input"]["sample_key"]:
            arguments["sample_key"] = item["resolved_input"]["sample_key"]
        if item["clamps"]:
            arguments["clamps"] = item["clamps"]  # the canonical clamps of this sample (open question 29)
        members.append(
            {
                "sample_id": item["sample_id"],
                "input": item["resolved_input"],
                "arguments": arguments,
                "sanity_report": {"passed": item["passed"], "checks": item["checks"]},
            }
        )
    actor = _actor_id(request)
    name = str(payload.get("name") or "").strip()[:120] or f"{task} · {len(members)} samples"
    batch_id = state.store.create_batch(
        {
            "name": name,
            "model": model,
            "task": task,
            "arguments": answer["arguments"],
            "classifier_id": payload.get("classifier_id") if task == "classification" else None,
            "input_policy": payload.get("input_policy") or {},
            "created_by_user_id": actor,
        },
        members,
    )
    state.store.record_action(actor, "start_batch", f"#B{batch_id} ({task}, {len(members)} samples)")
    state.queue.submit(model)
    return JSONResponse(format_batch(state.store, batch_id), status_code=201)


@api_router.get("/batches")
async def list_batches(request: Request, active: int = 0):
    store: Store = request.app.state.store
    where = "WHERE state NOT IN ('done', 'failed', 'cancelled') " if active else ""
    rows = store.all(f"SELECT id, model FROM batches {where}ORDER BY id DESC")
    ahead = {model: store.runs_ahead_map(model) for model in {row["model"] for row in rows}}
    return [format_batch(store, row["id"], ahead[row["model"]]) for row in rows]


@api_router.get("/batches/{batch_id}")
async def get_batch(request: Request, batch_id: int):
    batch = format_batch(request.app.state.store, batch_id)
    return fail(404, f"unknown batch {batch_id}") if batch is None else batch


def batch_in_use(batch_id: int) -> bool:
    return BATCH_READERS.get(batch_id, 0) > 0 or batch_id in BUSY_BATCH_CLUSTERS


@api_router.post("/batches/{batch_id}/cancel")
async def cancel_batch(request: Request, batch_id: int):
    state = request.app.state
    if state.store.one("SELECT id FROM batches WHERE id = ?", batch_id) is None:
        return fail(404, f"unknown batch {batch_id}")
    if not state.queue.cancel_batch(batch_id):
        return fail(409, f"batch {batch_id} is deriving or has ended, and cannot be cancelled")
    state.store.record_action(_actor_id(request), "cancel_batch", f"#B{batch_id}")
    return format_batch(state.store, batch_id)


@api_router.post("/batches/{batch_id}/retry")
async def retry_batch(request: Request, batch_id: int):
    state = request.app.state
    if state.store.one("SELECT id FROM batches WHERE id = ?", batch_id) is None:
        return fail(404, f"unknown batch {batch_id}")
    if batch_in_use(batch_id):
        return fail(409, f"a download or a cluster recompute of batch {batch_id} is open")
    if await asyncio.to_thread(used_bytes, state.settings.data_dir) >= state.settings.max_data_bytes:
        return fail(507, f"the data directory is at its limit of {state.settings.max_data_bytes} bytes")
    try:
        kind = state.queue.retry_batch(batch_id)
    except LookupError as error:
        return fail(409, str(error))
    state.store.record_action(_actor_id(request), "retry_batch", f"#B{batch_id} ({kind})")
    return format_batch(state.store, batch_id)


@api_router.delete("/batches/{batch_id}")
async def delete_batch(request: Request, batch_id: int):
    state = request.app.state
    batch = state.store.one("SELECT * FROM batches WHERE id = ?", batch_id)
    if batch is None:
        return fail(404, f"unknown batch {batch_id}")
    active = state.store.one(
        "SELECT id FROM runs WHERE batch_id = ? AND state NOT IN ('done', 'failed', 'cancelled') LIMIT 1", batch_id
    )
    if active or batch["state"] == "deriving" or batch_in_use(batch_id):
        return fail(409, f"batch {batch_id} is active, deriving, or open in a download")
    runs = state.store.all("SELECT id FROM runs WHERE batch_id = ?", batch_id)
    state.store.run("DELETE FROM runs WHERE batch_id = ?", batch_id)
    state.store.run("DELETE FROM batches WHERE id = ?", batch_id)
    for run in runs:
        shutil.rmtree(state.settings.data_dir / "runs" / str(run["id"]), ignore_errors=True)
    shutil.rmtree(state.settings.data_dir / "batches" / str(batch_id), ignore_errors=True)
    invalidate_used_bytes(state.settings.data_dir)
    state.store.record_action(_actor_id(request), "delete_batch", f"#B{batch_id} ({batch['name']})")
    return {"deleted": batch_id}


def done_batch(store: Store, batch_id: int, task: str | None = None) -> tuple[dict | None, JSONResponse | None]:
    batch = store.one("SELECT * FROM batches WHERE id = ?", batch_id)
    if batch is None or (task is not None and batch["task"] != task):
        return None, fail(404, f"no batch {batch_id}" + (f" of the task {task}" if task else ""))
    if batch["state"] != "done":
        return None, fail(409, f"batch {batch_id} is {batch['state']}; its cohort files are read in the state done")
    return batch, None


@api_router.get("/batches/{batch_id}/view")
async def get_batch_view(request: Request, batch_id: int):
    batch, error = done_batch(request.app.state.store, batch_id)
    if error:
        return error
    path = request.app.state.settings.data_dir / "batches" / str(batch_id) / "view.json"
    return Response(content=await asyncio.to_thread(path.read_bytes), media_type="application/json")


@api_router.get("/batches/{batch_id}/columns/{name:path}")
async def get_batch_column(request: Request, batch_id: int, name: str):
    state = request.app.state
    batch, error = done_batch(state.store, batch_id)
    if error:
        return error
    members = batch_members(state.store, batch_id)
    try:
        data = await asyncio.to_thread(batch_column, state.settings, batch_id, members, name)
    except (KeyError, ValueError):
        return fail(404, f"unknown column {name!r}")
    return Response(content=data, media_type="application/octet-stream")


@api_router.post("/batches/{batch_id}/clusters")
async def post_batch_clusters(request: Request, batch_id: int):
    state = request.app.state
    try:
        resolution = float((await request.json())["resolution"])
    except (ValueError, KeyError, TypeError):
        return fail(400, 'the body is {"resolution": <number>}')
    batch, error = done_batch(state.store, batch_id, "embedding")
    if error:
        return error
    if not 0.1 <= resolution <= 5:
        return fail(400, "the resolution is a number from 0.1 to 5")
    if batch_id in BUSY_BATCH_CLUSTERS:
        return fail(409, "the clusters of this batch are computed now")
    BUSY_BATCH_CLUSTERS.add(batch_id)
    try:
        folder = state.settings.data_dir / "batches" / str(batch_id)
        return await asyncio.to_thread(batch_clusters_again, folder, resolution)
    except RunFailed as error:
        return fail(400, str(error))
    finally:
        BUSY_BATCH_CLUSTERS.discard(batch_id)


@api_router.get("/batches/{batch_id}/compare")
async def get_batch_compare(request: Request, batch_id: int, obs: str):
    state = request.app.state
    batch, error = done_batch(state.store, batch_id, "classification")
    if error:
        return error
    members = batch_members(state.store, batch_id)
    try:
        return await asyncio.to_thread(compare_batch_classification_obs, state.settings, batch_id, members, obs)
    except KeyError:
        return fail(404, f"unknown obs column {obs!r}")


def counted_stream(batch_id: int, iterator) -> AsyncIterator[bytes | str]:
    """The route counts the reader before it returns. This generator gives the count back when the stream ends."""
    BATCH_READERS[batch_id] = BATCH_READERS.get(batch_id, 0) + 1

    async def stream():
        try:
            async for chunk in iterate_in_threadpool(iterator):
                yield chunk
        finally:
            BATCH_READERS[batch_id] -= 1
            if not BATCH_READERS[batch_id]:
                del BATCH_READERS[batch_id]

    return stream()


def batch_view(settings: Settings, batch_id: int) -> dict:
    return json.loads((settings.data_dir / "batches" / str(batch_id) / "view.json").read_text())


@api_router.get("/batches/{batch_id}/summary.csv")
async def get_batch_summary_csv(request: Request, batch_id: int):
    state = request.app.state
    batch, error = done_batch(state.store, batch_id)
    if error:
        return error
    view = batch_view(state.settings, batch_id)
    name = download_name(batch["name"], batch["task"], batch_id, "summary.csv")
    return StreamingResponse(
        counted_stream(batch_id, iter_batch_summary_csv(view)),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@api_router.get("/batches/{batch_id}/table.csv")
async def get_batch_table_csv(request: Request, batch_id: int, step: int | None = None):
    state = request.app.state
    batch, error = done_batch(state.store, batch_id)
    if error:
        return error
    view = batch_view(state.settings, batch_id)
    if step is not None and (batch["task"] != "simulation" or not 1 <= step <= int(view["num_steps"])):
        return fail(400, f"step must be from 1 to {view.get('num_steps', 1)} for a simulation batch")
    members = batch_members(state.store, batch_id)
    name = download_name(batch["name"], batch["task"], batch_id, "csv")
    return StreamingResponse(
        counted_stream(batch_id, iter_batch_table_csv(state.settings, batch, members, view, step=step)),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@api_router.get("/batches/{batch_id}/archive.tar")
async def get_batch_archive(request: Request, batch_id: int, kind: str = "output"):
    state = request.app.state
    if kind not in ("output", "annotated"):
        return fail(400, "kind is output or annotated")
    batch, error = done_batch(state.store, batch_id)
    if error:
        return error
    members = batch_members(state.store, batch_id)
    name = download_name(batch["name"], batch["task"], batch_id, "tar")
    return StreamingResponse(
        counted_stream(batch_id, iter_batch_tar(state.settings, batch, members, kind)),
        media_type="application/x-tar",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@api_router.get("/training")
async def list_training_jobs(request: Request):
    tm: TrainingManager = request.app.state.training
    return {"jobs": [format_training_job(r, tm.store) for r in tm.store.list_training_jobs()]}


@api_router.post("/training", status_code=201)
async def post_training_job(request: Request):
    tm: TrainingManager = request.app.state.training
    try:
        body = await request.json()
    except ValueError:
        return fail(400, "the body is not JSON")
    if not isinstance(body, dict):
        return fail(400, "the body must be a JSON object")
    try:
        created = await tm.create_job(body)
    except TrainingError as error:
        return fail(error.status, str(error))
    actor = _actor_id(request)
    if actor is not None and isinstance(created, dict) and created.get("id") is not None:
        tm.store.run("UPDATE training_jobs SET created_by_user_id = ? WHERE id = ?", actor, int(created["id"]))
        tm.store.record_action(actor, "start_training", f"#{created['id']} ({created.get('recipe', '')})")
    return created


@api_router.post("/training/check")
async def post_training_check(request: Request):
    """The checks of a training form, before the job: .h5ad samples, or the files of an NFS LMDB dataset."""
    tm: TrainingManager = request.app.state.training
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("the body must be a JSON object")
        report = await tm.check_preflight(body)
    except TrainingError as error:
        return fail(error.status, str(error))
    except (ValueError, KeyError, TypeError, BadSample) as error:
        return fail(400, f"bad training job: {error}")
    return report.to_dict(include_stats=False)


@api_router.get("/training/{job_id}/agent")
async def get_training_agent(job_id: int, request: Request):
    tm: TrainingManager = request.app.state.training
    row = tm.store.get_training_job(job_id)
    if not row:
        return fail(404, f"no training job {job_id}")
    return build_training_agent_digest(tm.store, row)


@api_router.get("/training/{job_id}")
async def get_training_job(job_id: int, request: Request):
    tm: TrainingManager = request.app.state.training
    row = tm.store.get_training_job(job_id)
    if not row:
        return fail(404, f"no training job {job_id}")
    return format_training_job(row, tm.store)


@api_router.post("/training/{job_id}/cancel")
async def cancel_training_job(job_id: int, request: Request):
    tm: TrainingManager = request.app.state.training
    try:
        return await tm.cancel(job_id)
    except TrainingError as error:
        return fail(error.status, str(error))


@api_router.delete("/training/{job_id}", status_code=204)
async def delete_training_job(job_id: int, request: Request):
    tm: TrainingManager = request.app.state.training
    try:
        await tm.delete(job_id)
    except TrainingError as error:
        return fail(error.status, str(error))
    tm.store.record_action(_actor_id(request), "delete_training", f"#{job_id}")
    return Response(status_code=204)


@api_router.post("/training/{job_id}/deploy")
async def deploy_training_job(job_id: int, request: Request):
    tm: TrainingManager = request.app.state.training
    alias = None
    raw = await request.body()
    if raw:
        try:
            body = json.loads(raw)
            if isinstance(body, dict) and body.get("alias"):
                alias = str(body["alias"])
        except ValueError:
            return fail(400, "the body is not JSON")
    try:
        return await tm.deploy_model(job_id, alias=alias)
    except TrainingError as error:
        return fail(error.status, str(error))


@api_router.delete("/training/{job_id}/deploy")
async def undeploy_training_job(job_id: int, request: Request):
    tm: TrainingManager = request.app.state.training
    try:
        return await tm.undeploy_model(job_id)
    except TrainingError as error:
        return fail(error.status, str(error))


@api_router.get("/training/{job_id}/download")
async def download_training_job(job_id: int, request: Request):
    tm: TrainingManager = request.app.state.training
    try:
        path, filename = await asyncio.to_thread(tm.build_download_tarball, job_id)
    except TrainingError as error:
        return fail(error.status, str(error))
    return FileResponse(
        path,
        media_type="application/gzip",
        filename=filename,
        background=BackgroundTask(path.unlink, missing_ok=True),
    )


@api_router.get("/datasets")
async def list_datasets(request: Request):
    store: Store = request.app.state.store
    return {"datasets": store.list_datasets()}


@api_router.post("/datasets", status_code=201)
async def register_dataset(request: Request):
    state = request.app.state
    settings: Settings = state.settings
    try:
        body = await request.json()
    except ValueError:
        return fail(400, "the body is not JSON")
    ds_id = str(body.get("id") or "").strip()
    name = str(body.get("name") or ds_id).strip()
    s3_uri = str(body.get("s3_uri") or "").strip()
    if not ds_id or not s3_uri.startswith("s3://"):
        return fail(400, "id and s3:// s3_uri are required")
    nfs_path = str(body.get("nfs_path") or f"/mnt/datasets/{ds_id}")
    ready = bool(body.get("ready", False))
    if settings.datasets_nfs_dir and (settings.datasets_nfs_dir / ds_id / ".ready").is_file():
        ready = True
    state.store.upsert_dataset(
        id=ds_id,
        name=name,
        s3_uri=s3_uri,
        nfs_path=nfs_path,
        has_manifest=1 if body.get("has_manifest") else 0,
        has_weights=1 if body.get("has_weights") else 0,
        state="ready" if ready else "staging",
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return state.store.get_dataset(ds_id)


@api_router.get("/classifiers")
async def list_classifiers(request: Request):
    store: Store = request.app.state.store
    rows = []
    for r in store.list_classifiers():
        item = dict(r)
        item["classes"] = json.loads(r["classes"])
        rows.append(item)
    return {"classifiers": rows}


@api_router.put("/classifiers", status_code=201)
async def upload_classifier(request: Request, name: str, base_model: str | None = None):
    state = request.app.state
    tm: TrainingManager = state.training
    raw = await request.body()
    if not raw or len(raw) > 100 * 1024 * 1024:
        return fail(400, "skops classifier file must be between 1 byte and 100 MiB")
    try:
        hidden_size, classes, sha256 = await asyncio.to_thread(validate_skops_bytes, raw)
    except TrainingError as error:
        return fail(error.status, str(error))
    cid = sha256[:16]
    key = f"{state.settings.classifiers_s3_prefix}/{cid}/classifier.skops"
    if tm.objects is not None:
        s3_uri = await asyncio.to_thread(tm.objects.put_bytes, key, raw, "application/octet-stream")
    else:
        local = state.settings.data_dir / "classifiers" / f"{cid}.skops"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(raw)
        s3_uri = f"file://{local}"
    actor = _actor_id(request)
    state.store.upsert_classifier(
        id=cid,
        name=name.strip() or cid,
        source="upload",
        job_id=None,
        base_model=base_model,
        hidden_size=hidden_size,
        classes=json.dumps(classes),
        s3_uri=s3_uri,
        sha256=sha256,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        created_by_user_id=actor,
    )
    state.store.record_action(actor, "upload_classifier", cid)
    row = dict(state.store.get_classifier(cid))
    row["classes"] = classes
    return row


@api_router.delete("/classifiers/{classifier_id}", status_code=204)
async def delete_classifier(classifier_id: str, request: Request):
    state = request.app.state
    row = state.store.get_classifier(classifier_id)
    if not row:
        return fail(404, f"no classifier {classifier_id}")
    active = state.store.one(
        "SELECT id FROM runs WHERE classifier_id = ? AND state NOT IN ('done','failed','cancelled') LIMIT 1",
        classifier_id,
    )
    if active:
        return fail(409, "a classification run using this classifier is still active")
    state.store.run("DELETE FROM classifiers WHERE id = ?", classifier_id)
    state.store.record_action(_actor_id(request), "delete_classifier", f"{classifier_id} ({row['name']})")
    return Response(status_code=204)


def create_app(settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        data = settings.data_dir
        for name in ("samples", "runs", "tmp", "batches"):
            (data / name).mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(data, 0o700)
        for item in (data / "tmp").iterdir():  # uploads and downloads that a stopped process left
            shutil.rmtree(item) if item.is_dir() else item.unlink()
        for item in (data / "batches").iterdir():  # a stage or an old copy of derive_batch() that a stop left
            if ".stage-" in item.name or ".old-" in item.name:
                shutil.rmtree(item, ignore_errors=True)
        app.state.settings = settings
        app.state.store = Store(data / "web.db")
        app.state.matrix_lock = asyncio.Lock()  # Preprocess & QC, its dry run, and the storing of an upload
        app.state.agent_locks = {}  # 1 asyncio.Lock for each run whose agent.json is built on a read
        app.state.preprocessing = set()  # the samples that a preprocess call reads
        app.state.http = httpx.AsyncClient(transport=transport, follow_redirects=False)
        app.state.client = EndpointClient(settings, app.state.http)
        app.state.queue = RunQueue(settings, app.state.store, app.state.client)
        app.state.training = TrainingManager(
            settings, app.state.store, app.state.client, derive_gate=app.state.queue.derive_gate
        )
        await app.state.queue.recover()
        await app.state.training.recover_on_startup()
        refresh = asyncio.create_task(app.state.client.refresh_forever())
        train_poll = asyncio.create_task(app.state.training.poll_forever())
        try:
            yield
        finally:
            refresh.cancel()
            train_poll.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await refresh
            with contextlib.suppress(asyncio.CancelledError):
                await train_poll
            await app.state.training.stop()
            await app.state.queue.stop()
            await app.state.http.aclose()
            app.state.store.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(AccessGuard, allowed_hosts=settings.allowed_hosts)

    @app.exception_handler(AuthError)
    async def handle_auth_error(request: Request, exc: AuthError) -> JSONResponse:
        resp = fail(exc.status, exc.message)
        if exc.clear_cookie:
            secure = is_secure_request(request, settings)
            clear_cookie(resp, session_cookie_name(secure), secure=secure)
        if exc.revoked:
            resp.headers["X-Singlomers-User"] = "revoked"
        return resp

    @app.get("/live")
    async def live() -> dict[str, str]:
        return {"status": "live"}

    app.include_router(oauth_router, prefix="/auth")
    app.include_router(api_auth_router, prefix="/api/auth")
    app.include_router(api_router, prefix="/api")
    app.include_router(api_users_router, prefix="/api", dependencies=[Depends(require_user)])
    static = Path(__file__).parent / "static"
    if not static.is_dir():
        alt = Path(__file__).resolve().parents[3] / "server" / "internal" / "ui" / "assets"
        if alt.is_dir():
            static = alt
    if static.is_dir():  # the bundle of web/ui, from npm run build
        app.mount("/", StaticFiles(directory=static, html=True), name="ui")
    return app
