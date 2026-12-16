"""The HTTP paths of the server.

`GET /v1/models` has the OpenAI list shape, because the Cedana controller reads that shape to decide that a
server is ready. The server starts to listen only after the warm-up pass, so a listed model is a warm model.
"""

import asyncio
import json

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from . import tissue
from .server import TASKS, Server, TaskError, parse_arguments, timed
from .storage import S3Settings, run_uri

CELLS_HEADER = "x-singlomers-cells"


def create_app(server: Server, s3: S3Settings | None = None) -> FastAPI:
    s3 = s3 or S3Settings()
    app = FastAPI(title="singlomers-serve", docs_url=None, redoc_url=None, openapi_url=None)
    # The pipeline needs batch_size=1, and 1 GPU has 1 model: 1 request at a time.
    lock = asyncio.Lock()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": server.model_id, "object": "model", "owned_by": "singlomers"}]}

    @app.get("/v1/vocabulary")
    def vocabulary():
        """The gene vocabulary of the model, so a client can check its genes before a run."""
        return {"model": server.model_id, "gene_vocabulary": server.model.config.gene_vocabulary or []}

    @app.get("/live")
    def live():
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(server.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.post("/v1/tissue/{task}")
    async def run_task(task: str, request: Request):
        if task not in TASKS:
            return _error(404, f"unknown task {task!r}. The tasks are {sorted(TASKS)}")
        with server.metrics.lock:
            server.metrics.in_flight += 1
        try:
            arguments = parse_arguments(task, dict(request.query_params))
            content_type = request.headers.get("content-type", "").split(";")[0].strip()
            data = await request.body()
            if content_type == tissue.H5AD:
                function = lambda: server.run(task, data, arguments)  # noqa: E731
            elif content_type == "application/json":
                payload = _json(data)
                function = lambda: run_uri(server, task, payload, arguments, s3)  # noqa: E731
            else:
                raise TaskError(415, f"the content type must be {tissue.H5AD} or application/json")
            async with lock:
                result = await run_in_threadpool(timed, server.metrics, task, function)
        except TaskError as error:
            return _error(error.status, str(error), error.checks)
        finally:
            with server.metrics.lock:
                server.metrics.in_flight -= 1
        return Response(result.body, media_type=result.media_type, headers={CELLS_HEADER: str(result.cells)})

    return app


def _json(data: bytes):
    try:
        return json.loads(data)
    except ValueError as error:
        raise TaskError(400, f"the body is not JSON: {error}") from error


def _error(status: int, message: str, checks: list[dict] | None = None) -> JSONResponse:
    body = {"error": message, "checks": checks} if checks else {"error": message}
    return JSONResponse(body, status_code=status)
