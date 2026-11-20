"""The HTTP paths of the server.

`GET /v1/models` has the OpenAI list shape, because the Cedana controller reads that shape to decide that a
server is ready. The server starts to listen only after the warm-up pass, so a listed model is a warm model.
"""

import asyncio

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from . import tissue
from .server import TASKS, Server, TaskError, parse_arguments, timed

CELLS_HEADER = "x-singlomers-cells"


def create_app(server: Server) -> FastAPI:
    app = FastAPI(title="singlomers-serve", docs_url=None, redoc_url=None, openapi_url=None)
    # The pipeline needs batch_size=1, and 1 GPU has 1 model: 1 request at a time.
    lock = asyncio.Lock()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": server.model_id, "object": "model", "owned_by": "singlomers"}]}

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
            if content_type != tissue.H5AD:
                raise TaskError(415, f"the content type must be {tissue.H5AD}")
            data = await request.body()
            async with lock:
                result = await run_in_threadpool(
                    timed, server.metrics, task, lambda: server.run(task, data, arguments)
                )
        except TaskError as error:
            return _error(error.status, str(error))
        finally:
            with server.metrics.lock:
                server.metrics.in_flight -= 1
        return Response(result.body, media_type=result.media_type, headers={CELLS_HEADER: str(result.cells)})

    return app


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)
