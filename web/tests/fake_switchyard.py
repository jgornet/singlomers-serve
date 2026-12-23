"""Stand-in ASGI apps for Switchyard and the Token Factory spoke API."""

from __future__ import annotations

import io
import json

import anndata
import h5py
import numpy as np
import scipy.sparse
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from singlomers_web.clamps import parse_clamps


def make_fake(
    key: str = "test-key",
    aliases: tuple[str, ...] = ("cifm-test",),
    extra_models: tuple[str, ...] = (),
    namespace: str = "cedana-inference",
    hidden: int = 8,
    spoke_token: str | None = "spoke-secret",
    spoke_models: list[dict] | None = None,
) -> FastAPI:
    """Stand-in for Switchyard and optionally the spoke API. `app.state.script` scripts refusals."""
    app = FastAPI()
    app.state.script = []  # e.g. [(503, {"retry-after": "1"}), (429, {})]
    app.state.fail_with = None  # (status, JSON body): the error of singlomers-serve for the next task call
    app.state.requests = []  # what each pass-through request had: path, query, content type, size
    app.state.model_auth_headers = []
    app.state.spoke_token = spoke_token
    app.state.spoke_models = (
        spoke_models
        if spoke_models is not None
        else [
            {"key": f"{namespace}/{aliases[0]}", "state": "parked", "queued": 0, "lastRequestAt": None},
            {"key": "other-ns/other-model", "state": "serving", "queued": 1, "lastRequestAt": None},
        ]
    )
    app.state.uri_handler = None

    def refusal(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
        return JSONResponse({"error": {"message": message, "type": "error", "code": code}}, status, headers=headers)

    def owner(request: Request) -> str | None:
        return namespace if request.headers.get("authorization") == f"Bearer {key}" else None

    @app.get("/v1/models")
    async def models(request: Request):
        auth = request.headers.get("authorization")
        app.state.model_auth_headers.append(auth)
        # If the caller hits the spoke path (different host or explicit spoke header/port), handle spoke route
        if request.headers.get("host", "").startswith("spoke"):
            if app.state.spoke_token and auth != f"Bearer {app.state.spoke_token}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            return app.state.spoke_models
        # With the key: bare names + any cross-namespace extra models. Without key: full names.
        names = (aliases + extra_models) if owner(request) else tuple(f"{namespace}/{alias}" for alias in aliases)
        return {"object": "list", "data": [{"id": name, "object": "model", "api_kind": "http"} for name in names]}

    @app.post("/v1/models/{model}/{path:path}")
    async def pass_through(model: str, path: str, request: Request):
        body = await request.body()
        if owner(request) is None:
            return refusal(401, "invalid_api_key", "an API key is required")
        if model not in aliases:
            return refusal(403, "model_not_allowed", f"the workload may not call {model}")
        if not path.startswith("v1/tissue/"):  # singlomers-serve has no other task route
            return JSONResponse({"detail": "Not Found"}, 404)
        if app.state.script:
            status, headers = app.state.script.pop(0)
            code = "capacity_unavailable" if status == 503 else "rate_limit_exceeded" if status == 429 else "error"
            return refusal(status, code, "refused", headers)
        if app.state.fail_with is not None:
            status, error_body = app.state.fail_with
            app.state.fail_with = None
            return Response(json.dumps(error_body), status_code=status, media_type="application/json")
        return _run_task(app, body, path, request)

    @app.post("/v1/tissue/{task}")
    async def direct_tissue(task: str, request: Request):
        body = await request.body()
        return _run_task(app, body, f"v1/tissue/{task}", request)

    return app


def _run_task(app: FastAPI, body: bytes, path: str, request: Request):
    kind = request.headers.get("content-type", "")
    app.state.requests.append({"path": path, "query": dict(request.query_params), "type": kind, "bytes": len(body)})
    task = path.rsplit("/", 1)[-1]
    if kind == "application/json":
        payload = json.loads(body)
        cells = app.state.uri_handler(payload, task)
        return {"output_uri": payload["output_uri"], "cells": cells}
    with h5py.File(io.BytesIO(body), "r") as file:
        adata = anndata.io.read_elem(file["/"])
    if task == "embedding":
        # A fixed output: 3 groups by the x position, so a test knows the clusters.
        group = np.digitize(adata.obsm["spatial"][:, 0], np.quantile(adata.obsm["spatial"][:, 0], [1 / 3, 2 / 3]))
        centres = np.random.default_rng(0).normal(0, 4, (3, 8)).astype(np.float32)
        output = centres[group] + np.random.default_rng(1).normal(0, 1, (adata.n_obs, 8)).astype(np.float32)
        buffer = io.BytesIO()
        np.save(buffer, output)
        media = "application/x-npy"
    else:
        query = dict(request.query_params)
        num_steps = int(query.get("num_steps", "1"))
        clamps_spec = query.get("clamps")
        out_adata = adata.copy()
        if num_steps > 1 or clamps_spec:
            base = (adata.X.toarray() if scipy.sparse.issparse(adata.X) else np.asarray(adata.X)).astype(
                np.float32, copy=True
            )
            gene_ids = [str(g) for g in adata.var_names]
            clamp_cols: list[tuple[int, float]] = []
            if clamps_spec:
                for clamp in parse_clamps(clamps_spec):
                    clamp_cols.append((gene_ids.index(clamp.gene), float(clamp.value)))
            mean_col = base.mean(axis=0, keepdims=True)
            steps_mats = []
            for step in range(1, num_steps + 1):
                alpha = min(0.8, 0.1 * step) if num_steps > 1 else 0.0
                mat = (1.0 - alpha) * base + alpha * mean_col
                for col_idx, val in clamp_cols:
                    mat[:, col_idx] = val
                steps_mats.append(scipy.sparse.csr_matrix(mat.astype(np.float32)))
            out_adata.X = steps_mats[-1]
            if num_steps > 1:
                for idx, mat in enumerate(steps_mats, start=1):
                    out_adata.layers[f"step_{idx}"] = mat
            out_adata.uns["singlomers_simulation"] = {
                "num_steps": num_steps,
                "clamps": clamps_spec or "",
            }
        buffer = io.BytesIO()
        with h5py.File(buffer, "w") as file:
            anndata.io.write_elem(file, "/", out_adata)
        media = "application/x-hdf5"
    return Response(buffer.getvalue(), media_type=media, headers={"x-singlomers-cells": str(adata.n_obs)})
