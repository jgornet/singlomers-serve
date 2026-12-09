"""FastAPI application factory and HTTP routes."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import httpx
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from singlomers_web.client import EndpointClient, RunFailed
from singlomers_web.derive import clusters_again, run_column
from singlomers_web.runs import ARGUMENTS, TASK_ARGUMENTS, RunQueue, input_options, validate_arguments
from singlomers_web.samples import (
    ARCHIVE_TYPES,
    BadSample,
    TooLarge,
    add_h5ad,
    format_sample,
    invalidate_used_bytes,
    receive,
    sample_column,
    used_bytes,
)
from singlomers_web.settings import BODY_LIMIT, Settings
from singlomers_web.store import END_STATES, Store
from singlomers_web.xenium import add_xenium

api_router = APIRouter()
BUSY_CLUSTERS: set[int] = set()  # the runs whose clusters are computed now


def fail(status: int, message: str) -> JSONResponse:
    """An error in the form of the server: {"error": "<message>"}."""
    return JSONResponse({"error": message}, status_code=status)


def format_run(row: dict, sample_name: str | None = None) -> dict:
    out = dict(row)
    out["arguments"] = json.loads(row["arguments"])
    out["input"] = json.loads(row["input"])
    if sample_name is not None:
        out["sample_name"] = sample_name
    return out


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
async def put_sample(request: Request, name: str, min_counts: int = 20):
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
    return row


@api_router.get("/samples")
async def list_samples(request: Request):
    store: Store = request.app.state.store
    rows = store.all("SELECT * FROM samples ORDER BY created_at DESC, id DESC")
    return [format_sample(store, row) for row in rows]


@api_router.get("/samples/{sample_id}")
async def get_sample(request: Request, sample_id: str):
    store: Store = request.app.state.store
    row = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if row is None:
        return fail(404, f"unknown sample {sample_id!r}")
    return format_sample(store, row)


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
    active = store.one(
        "SELECT id FROM runs WHERE sample_id = ? AND state IN ('running', 'waiting', 'deriving') LIMIT 1",
        sample_id,
    )
    if active is not None:
        return fail(409, f"sample {sample_id!r} has an active run ({active['id']})")
    runs = store.all("SELECT id FROM runs WHERE sample_id = ?", sample_id)
    store.run("DELETE FROM runs WHERE sample_id = ?", sample_id)
    store.run("DELETE FROM samples WHERE id = ?", sample_id)
    for run in runs:
        shutil.rmtree(settings.data_dir / "runs" / str(run["id"]), ignore_errors=True)
    shutil.rmtree(settings.data_dir / "samples" / sample_id, ignore_errors=True)
    invalidate_used_bytes(settings.data_dir)
    return {"deleted": sample_id}


@api_router.post("/runs")
async def post_run(request: Request):
    state = request.app.state
    try:
        payload = await request.json()
        sample_id, model, task = payload["sample_id"], payload["model"], payload["task"]
        given, options = payload.get("arguments", {}), payload["input"]
        if task not in TASK_ARGUMENTS or not isinstance(given, dict) or not isinstance(options, dict):
            raise ValueError("the task is embedding or simulation, and arguments and input are objects")
        arguments = validate_arguments(task, given)
    except (ValueError, KeyError, TypeError) as error:
        return fail(400, f"bad run: {error}")
    sample = state.store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if sample is None:
        return fail(404, f"no sample {sample_id}")
    summary = json.loads(sample["summary"])
    if any(check["level"] == "error" for check in summary["checks"]):
        return fail(400, "the sample has a check with an error, so it cannot start a run")
    if state.client.list_error == "the model list was not read yet":
        await state.client.models()
    listed = {entry["name"]: entry for entry in state.client.listed}
    if model not in listed or not listed[model]["callable"]:
        return fail(400, f"the model list has no model {model!r} that the application can call")
    try:
        chosen = input_options(summary, options)
    except ValueError as error:
        return fail(400, f"bad input: {error}")
    if await asyncio.to_thread(used_bytes, state.settings.data_dir) >= state.settings.max_data_bytes:
        return fail(507, f"the data directory is at its limit of {state.settings.max_data_bytes} bytes")
    arguments["gene_key"] = "index"  # the gene IDs are in the index of the body
    if chosen["sample_key"]:
        arguments["sample_key"] = chosen["sample_key"]
    now = datetime.now(UTC).isoformat(timespec="seconds")
    run_id = state.store.run(
        "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
        "VALUES (?, ?, ?, ?, ?, 'queued', ?)",
        sample_id,
        model,
        task,
        json.dumps(arguments),
        json.dumps(chosen),
        now,
    )
    state.queue.submit(model)
    row = state.store.one("SELECT * FROM runs WHERE id = ?", run_id)
    assert row is not None
    return JSONResponse(format_run(row, sample["name"]), status_code=201)


@api_router.get("/runs")
async def list_runs(request: Request, sample: str | None = None, active: int = 0):
    store: Store = request.app.state.store
    clauses: list[str] = []
    params: list[object] = []
    if sample:
        clauses.append("r.sample_id = ?")
        params.append(sample)
    if active:
        clauses.append("r.state NOT IN ('done', 'failed', 'cancelled')")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = store.all(
        f"SELECT r.*, s.name AS sample_name FROM runs r "
        f"JOIN samples s ON s.id = r.sample_id {where} ORDER BY r.id DESC",
        *params,
    )
    return [format_run({k: v for k, v in row.items() if k != "sample_name"}, row["sample_name"]) for row in rows]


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
    if row["state"] not in END_STATES:
        return fail(409, f"run {run_id} is {row['state']}; cancel it before deleting")
    store.run("DELETE FROM runs WHERE id = ?", run_id)
    shutil.rmtree(settings.data_dir / "runs" / str(run_id), ignore_errors=True)
    invalidate_used_bytes(settings.data_dir)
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
        return await asyncio.to_thread(clusters_again, folder, resolution)
    except RunFailed as error:
        return fail(400, str(error))
    finally:
        BUSY_CLUSTERS.discard(run_id)


def create_app(settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        data = settings.data_dir
        for name in ("samples", "runs", "tmp"):
            (data / name).mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(data, 0o700)
        for item in (data / "tmp").iterdir():  # uploads and downloads that a stopped process left
            shutil.rmtree(item) if item.is_dir() else item.unlink()
        app.state.settings = settings
        app.state.store = Store(data / "web.db")
        app.state.http = httpx.AsyncClient(transport=transport, follow_redirects=False)
        app.state.client = EndpointClient(settings, app.state.http)
        app.state.queue = RunQueue(settings, app.state.store, app.state.client)
        await app.state.queue.recover()
        refresh = asyncio.create_task(app.state.client.refresh_forever())
        try:
            yield
        finally:
            refresh.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await refresh
            await app.state.queue.stop()
            await app.state.http.aclose()
            app.state.store.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/live")
    async def live() -> dict[str, str]:
        return {"status": "live"}

    app.include_router(api_router, prefix="/api")
    static = Path(__file__).parent / "static"
    if static.is_dir():  # the bundle of web/ui, from npm run build
        app.mount("/", StaticFiles(directory=static, html=True), name="ui")
    return app
