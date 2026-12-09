"""FastAPI application factory and HTTP routes."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
from pathlib import Path

import httpx
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from singlomers_web.client import EndpointClient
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
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from singlomers_web.xenium import add_xenium

api_router = APIRouter()


def fail(status: int, message: str) -> JSONResponse:
    """An error in the form of the server: {"error": "<message>"}."""
    return JSONResponse({"error": message}, status_code=status)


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
        refresh = asyncio.create_task(app.state.client.refresh_forever())
        try:
            yield
        finally:
            refresh.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await refresh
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
