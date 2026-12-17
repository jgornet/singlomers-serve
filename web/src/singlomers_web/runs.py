"""Run queue, argument validation, body/URI dispatch, cancel, and crash recovery."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path

from singlomers.data.sanity import SanityCheckItem, SanityReport, check_inference_inputs

from singlomers_web.clamps import MAX_SIMULATION_STEPS, format_clamps, parse_clamps, resolve_clamps_for_sample
from singlomers_web.client import CallResult, EndpointClient, RunFailed
from singlomers_web.derive import derive as default_derive
from singlomers_web.objects import ObjectStore
from singlomers_web.samples import BadSample, request_body, stats_for_chosen_keys
from singlomers_web.settings import BODY_LIMIT, Settings
from singlomers_web.store import Store
from singlomers_web.vocab import resolve_model_hidden_size, resolve_model_vocabulary

ARGUMENTS: dict[str, type] = {
    "radius": float,
    "knn": int,
    "knn_radius": int,
    "min_cells_per_sample": int,
    "num_hops": int,
    "cells_per_batch": int,
}
TASK_ARGUMENTS: dict[str, dict[str, type]] = {
    "embedding": {"with_centre_cells": bool},
    "simulation": {"num_steps": int, "clamps": str},
    "classification": {},
}

DeriveFn = Callable[[Settings, Store, int, Path], None]


def validate_arguments(task: str, given: dict) -> dict[str, str]:
    """The query string of a request from the arguments of the form. ValueError for a wrong name or type."""
    types = {**ARGUMENTS, **TASK_ARGUMENTS[task]}
    unknown = sorted(set(given) - set(types))
    if unknown:
        raise ValueError(f"unknown arguments {unknown}. The arguments are {sorted(types)}")
    out: dict[str, str] = {}
    for name, value in given.items():
        if value is None or value == "":
            continue  # an empty field: the server uses the default of the pipeline
        kind = types[name]
        if kind is bool and isinstance(value, bool):
            out[name] = "true" if value else "false"
        elif kind is int and isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            if name == "num_steps" and not 1 <= value <= MAX_SIMULATION_STEPS:
                raise ValueError(f"bad argument num_steps: must be from 1 to {MAX_SIMULATION_STEPS}, got {value!r}")
            out[name] = str(value)
        elif (
            kind is float
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
        ):
            out[name] = repr(float(value))
        elif kind is str and isinstance(value, str):
            if name == "clamps":
                out[name] = format_clamps(parse_clamps(value))
            else:
                out[name] = value
        else:
            raise ValueError(f"bad argument {name}: {value!r} is not a {kind.__name__} that the pipeline takes")
    return out


def input_options(summary: dict, options: dict) -> dict:
    """Validate coordinates_key, gene_key and sample_key against the sample summary. "auto" resolves per sample.

    A new run has `normalize: False`: Preprocess & QC replaces the per-run toggle. A run that was queued before keeps
    its flag, and the derive step still reads it.
    """
    coords = summary.get("coordinates") or []
    coordinates_key = options.get("coordinates_key") or "auto"
    if coordinates_key == "auto":  # a stored sample from before C1 can still list "X_umap" first
        coordinates_key = "spatial" if "spatial" in coords else (coords[0] if coords else None)
    if coordinates_key not in coords:
        raise ValueError(f"unknown coordinates_key {coordinates_key!r}; valid: {coords}")

    var_names = [entry["name"] for entry in summary.get("var") or []]
    gene_key = options.get("gene_key") or "auto"
    if gene_key == "auto":
        gene_key = summary.get("gene_key") or "index"
    if gene_key not in var_names:
        raise ValueError(f"unknown gene_key {gene_key!r}; valid: {var_names}")

    sample_key = options.get("sample_key") or None
    if sample_key is not None:
        obs_names = {entry["name"] for entry in summary.get("obs") or []}
        if sample_key not in obs_names:
            raise ValueError(f"unknown sample_key {sample_key!r}")

    return {"coordinates_key": coordinates_key, "gene_key": gene_key, "sample_key": sample_key, "normalize": False}


async def classifier_checks(state, payload: dict, width: int | None) -> list[SanityCheckItem]:
    """The checks of the classifier of a classification run against the width of the model."""
    if payload["task"] != "classification" or not payload.get("classifier_id"):
        return []
    clf = state.store.get_classifier(payload["classifier_id"])
    if clf is None:
        return [
            SanityCheckItem(
                code="classifier_missing",
                level="error",
                scope="inference",
                message=f"no classifier {payload['classifier_id']}",
            )
        ]
    if width is None:
        return [
            SanityCheckItem(
                code="classifier_dim_unverified",
                level="info",
                scope="inference",
                message=f"the width of {payload.get('model')} is not known before its first "
                f"embedding run; the classifier takes {clf['hidden_size']} values",
            )
        ]
    if int(clf["hidden_size"]) != width:
        return [
            SanityCheckItem(
                code="classifier_dim_mismatch",
                level="error",
                scope="inference",
                message=f"the classifier takes {clf['hidden_size']} values, and {payload.get('model')} gives {width}",
                metric={"model_hidden_size": width, "classifier_hidden_size": clf["hidden_size"]},
            )
        ]
    if clf.get("base_model") and clf["base_model"] != payload.get("model"):
        return [
            SanityCheckItem(
                code="classifier_model_mismatch",
                level="warning",
                scope="inference",
                message=f"the classifier was fit on {clf['base_model']}",
            )
        ]
    return []


async def check_run_preflight(state, payload: dict) -> SanityReport:
    """The checks of a run before it is queued. It reads the stored scan and no part of X, and wakes no model."""
    sample = state.store.one("SELECT * FROM samples WHERE id = ?", payload["sample_id"])
    if sample is None:
        raise LookupError(f"unknown sample {payload['sample_id']!r}")
    chosen = input_options(json.loads(sample["summary"]), payload.get("input") or {})
    stats = await asyncio.to_thread(stats_for_chosen_keys, state.settings, state.store, sample, chosen)
    model = payload.get("model") or None
    vocabulary = await resolve_model_vocabulary(state.training, model)
    arguments = validate_arguments(payload["task"], payload.get("arguments") or {})
    report = check_inference_inputs(
        stats,
        target_vocabulary=vocabulary,
        vocabulary_known=vocabulary is not None,
        target_model=model,
        min_cells_per_sample=int(arguments.get("min_cells_per_sample", 100)),
        radius=None if arguments.get("knn") or arguments.get("knn_radius") else float(arguments.get("radius", 20.0)),
        strict_scale=True,  # the web blocks a run on a scale that is not CP10K log1p (open question 29)
    )
    # `_width` is a key that only check_sample_for_batch() sets, so a batch resolves the width 1 time.
    width = payload["_width"] if "_width" in payload else await resolve_model_hidden_size(state.training, model)
    checks = list(report.checks)
    if payload["task"] in ("embedding", "classification"):  # the derive step needs each cell (consideration 5)
        checks = [dataclasses.replace(c, level="error") if c.code == "sample_min_cells" else c for c in checks]
    checks += await classifier_checks(state, payload, width)
    report = dataclasses.replace(report, passed=all(c.level != "error" for c in checks), checks=checks)
    if payload["task"] == "simulation" and "clamps" in arguments:
        sample_file = state.settings.data_dir / "samples" / sample["id"] / "sample.h5ad"
        try:
            await asyncio.to_thread(resolve_clamps_for_sample, sample_file, chosen["gene_key"], arguments["clamps"])
        except ValueError as error:
            item = SanityCheckItem(
                code="clamp_gene_invalid",
                level="error",
                scope="inference",
                message=str(error),
            )
            report = dataclasses.replace(report, passed=False, checks=[*report.checks, item])
    return report


def write_body(settings: Settings, store: Store, run: dict, out: Path) -> int:
    """Write the stripped h5ad request body for `run` to `out`."""
    sample = store.one("SELECT id FROM samples WHERE id = ?", run["sample_id"])
    if sample is None:
        raise RunFailed(None, f"sample {run['sample_id']!r} is gone")
    opts = json.loads(run["input"])
    sample_file = settings.data_dir / "samples" / sample["id"] / "sample.h5ad"
    try:
        return request_body(
            sample_file,
            out,
            opts["coordinates_key"],
            opts["gene_key"],
            opts.get("sample_key"),
            bool(opts.get("normalize", False)),
        )
    except BadSample as error:
        raise RunFailed(None, str(error)) from error


class RunQueue:
    """Per-model worker queue with atomic claiming, cancel, URI cleanup, and startup recovery."""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        client: EndpointClient,
        objects: ObjectStore | None = None,
        derive_fn: DeriveFn | None = None,
    ):
        self.settings = settings
        self.store = store
        self.client = client
        self.objects = objects if objects is not None else (ObjectStore(settings) if settings.s3_bucket else None)
        self.derive_fn = default_derive if derive_fn is None else derive_fn
        self.wake: dict[str, asyncio.Event] = {}
        self.workers: dict[str, asyncio.Task] = {}
        self.current: dict[int, asyncio.Task] = {}  # the task of each run that is not in an end state
        self.stopping = False

    def form(self, size: int, *, task: str = "", classifier_id: str | None = None) -> str:
        """The form of a run from its task, classifier_id, and body size. RunFailed if no form accepts it."""
        force_uri = task == "classification" and bool(classifier_id)
        if not force_uri and size <= BODY_LIMIT:
            return "body"
        if self.objects is None:
            if force_uri:
                raise RunFailed(
                    None,
                    "classification with a selected classifier requires the URI form. "
                    "Start the backend with --s3-bucket for the URI form",
                )
            raise RunFailed(
                None,
                f"the request body has {size} bytes. The limit of the body form is {BODY_LIMIT} bytes. "
                "Start the backend with --s3-bucket for the URI form",
            )
        if size > self.settings.max_uri_bytes:
            raise RunFailed(
                None,
                f"the request body has {size} bytes. The limit of the URI form is {self.settings.max_uri_bytes} bytes",
            )
        return "uri"

    def build_uri_payload(self, run: dict, input_uri: str, output_uri: str) -> dict:
        payload: dict[str, object] = {"input_uri": input_uri, "output_uri": output_uri}
        if run["task"] == "classification" and run.get("classifier_id"):
            clf = self.store.one("SELECT s3_uri, sha256 FROM classifiers WHERE id = ?", run["classifier_id"])
            if not clf:
                raise RunFailed(404, "the selected classifier no longer exists")
            payload["classifier_uri"] = clf["s3_uri"]
            payload["classifier_sha256"] = clf["sha256"]
        return payload

    async def send(self, run: dict, form: str, body: Path, out: Path, deadline: float, on_wait) -> CallResult:
        arguments = json.loads(run["arguments"])
        if form == "body":
            return await self.client.call(
                run["model"],
                run["task"],
                arguments,
                body,
                "application/x-hdf5",
                out,
                deadline,
                on_wait,
            )
        assert self.objects is not None
        prefix, input_uri, output_uri = self.objects.uris(run["id"], run["task"])
        self.store.set_run(run["id"], object_prefix=prefix)  # recover() deletes the objects of a stopped backend
        try:
            await asyncio.to_thread(self.objects.put, body, f"{prefix}/request.h5ad")
            payload = json.dumps(self.build_uri_payload(run, input_uri, output_uri)).encode()
            answer = await self.client.call(
                run["model"],
                run["task"],
                arguments,
                payload,
                "application/json",
                None,
                deadline,
                on_wait,
            )
            await asyncio.to_thread(self.objects.get, output_uri.split("/", 3)[3], out)
            cells = (answer.json or {}).get("cells")
            return CallResult(cells if isinstance(cells, int) else None, out.stat().st_size)
        finally:
            # shield: a cancel of the run must not stop the delete.
            await asyncio.shield(asyncio.to_thread(self.objects.delete, prefix))
            self.store.set_run(run["id"], object_prefix=None)

    def submit(self, model: str) -> None:
        if model not in self.workers or self.workers[model].done():
            self.wake[model] = asyncio.Event()
            self.workers[model] = asyncio.create_task(self.worker(model))
        self.wake[model].set()

    async def worker(self, model: str) -> None:
        while True:
            self.wake[model].clear()
            run = self.store.next_run(model)
            if run is None:
                await self.wake[model].wait()
                continue
            task = self.current[run["id"]] = asyncio.create_task(self.run_one(run))
            await asyncio.wait({task})  # a cancel of the run does not stop the worker
            self.current.pop(run["id"], None)

    async def run_one(self, run: dict) -> None:
        rid = run["id"]
        folder = self.settings.data_dir / "runs" / str(rid)
        body = folder / "request.h5ad"
        out_name = (
            "output.npy"
            if run["task"] == "embedding"
            else ("output.npz" if run["task"] == "classification" else "output.h5ad")
        )
        out = folder / out_name
        waited = 0.0

        async def on_wait(seconds: float) -> None:
            nonlocal waited
            self.store.set_run(rid, state="waiting")
            await asyncio.sleep(seconds)
            waited += seconds
            self.store.set_run(rid, state="running", wait_seconds=waited)

        # The claim is 1 statement: a cancel that came after next_run() wins, and the run does not start.
        if not self.store.claim(rid, run["attempts"] + 1):
            return
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            deadline = time.monotonic() + self.settings.request_timeout
            size = await asyncio.to_thread(write_body, self.settings, self.store, run, body)
            form = self.form(size, task=run["task"], classifier_id=run.get("classifier_id"))
            self.store.set_run(rid, form=form, request_bytes=size)
            sent = time.monotonic()
            result = await self.send(run, form, body, out, deadline, on_wait)
            self.store.set_run(
                rid,
                state="deriving",
                status=200,
                cells=result.cells,
                output_bytes=result.output_bytes,
                request_seconds=max(0.0, time.monotonic() - sent - waited),
            )
            if self.derive_fn is not None:
                started = time.monotonic()
                await asyncio.to_thread(self.derive_fn, self.settings, self.store, rid, body)
                self.store.set_run(rid, state="done", derive_seconds=time.monotonic() - started)
        except RunFailed as error:
            extra = {"sanity_report": json.dumps({"passed": False, "checks": error.checks})} if error.checks else {}
            self.store.set_run(rid, state="failed", status=error.status, error=str(error)[:500], **extra)
        except asyncio.CancelledError:
            if not self.stopping:  # a stop of the backend leaves the state for recover()
                self.store.set_run(rid, state="cancelled")
            raise
        except Exception as error:  # a fault of this package: the run must not stay active
            logging.getLogger(__name__).exception("run %s failed", rid)
            self.store.set_run(rid, state="failed", error=f"{type(error).__name__}: {error}"[:500])
        finally:
            if not self.stopping and self.derive_fn is not None:
                body.unlink(missing_ok=True)

    async def recover(self) -> None:
        """Read the runs that a stopped backend left active. Called 1 time, before the first request."""
        active = self.store.all("SELECT * FROM runs WHERE state NOT IN ('done', 'failed', 'cancelled') ORDER BY id")
        for run in active:
            if run["object_prefix"] and self.objects is not None:
                await asyncio.to_thread(self.objects.delete, run["object_prefix"])
                self.store.set_run(run["id"], object_prefix=None)
            if run["state"] == "deriving":
                if self.derive_fn is not None:
                    self.current[run["id"]] = asyncio.create_task(self.derive_again(run))
                continue
            if run["state"] in ("running", "waiting"):
                if run["attempts"] >= 2:
                    self.store.set_run(run["id"], state="failed", error="the backend stopped 2 times during this run")
                    continue
                self.store.set_run(run["id"], state="queued")
            self.submit(run["model"])

    async def derive_again(self, run: dict) -> None:
        """The derive step of a run whose output is on the disk. The body is written again when it is gone."""
        assert self.derive_fn is not None
        rid = run["id"]
        body = self.settings.data_dir / "runs" / str(rid) / "request.h5ad"
        try:
            if not body.exists():
                await asyncio.to_thread(write_body, self.settings, self.store, run, body)
            started = time.monotonic()
            await asyncio.to_thread(self.derive_fn, self.settings, self.store, rid, body)
            self.store.set_run(rid, state="done", derive_seconds=time.monotonic() - started)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.store.set_run(rid, state="failed", error=f"{type(error).__name__}: {error}"[:500])
        finally:
            self.current.pop(rid, None)
            if not self.stopping:
                body.unlink(missing_ok=True)

    def cancel(self, run_id: int) -> bool:
        """Cancel a run that is queued, running or waiting. False for each other state."""
        run = self.store.one("SELECT state FROM runs WHERE id = ?", run_id)
        if run is None or run["state"] not in ("queued", "running", "waiting"):
            return False
        if self.store.cancel_queued(run_id):  # 1 statement: UPDATE ... WHERE id = ? AND state = 'queued'
            return True
        task = self.current.get(run_id)
        if task is not None:
            task.cancel()  # run_one writes `cancelled` and closes the connection
        return task is not None

    async def stop(self) -> None:
        self.stopping = True
        tasks = [*self.workers.values(), *self.current.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
