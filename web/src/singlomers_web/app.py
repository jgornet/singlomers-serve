"""FastAPI application factory."""

from __future__ import annotations

import contextlib
import os
import shutil
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from singlomers_web.settings import Settings


def fail(status: int, message: str) -> JSONResponse:
    """An error in the form of the server: {"error": "<message>"}."""
    return JSONResponse({"error": message}, status_code=status)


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
        app.state.http = httpx.AsyncClient(transport=transport, follow_redirects=False)
        try:
            yield
        finally:
            await app.state.http.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/live")
    async def live() -> dict[str, str]:
        return {"status": "live"}

    static = Path(__file__).parent / "static"
    if static.is_dir():  # the bundle of web/ui, from npm run build
        app.mount("/", StaticFiles(directory=static, html=True), name="ui")
    return app
