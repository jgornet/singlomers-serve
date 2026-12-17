"""Run queue, argument validation, body/URI dispatch, cancel, and crash recovery."""

from __future__ import annotations

import asyncio
import collections
import contextlib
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
from singlomers_web.store import END_STATES, Store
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

DeriveFn = Callable[[Settings, Store, int], None]
DeriveBatchFn = Callable[[Settings, Store, int], None]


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


class DeriveGate:
    """1 permit for the CPU derivations of the process. A waiter of class "run" goes before a waiter of class "bulk".

    The gate does not stop the holder. Inside 1 class the waiters go in the order of arrival.
    """

    KINDS = ("run", "bulk")

    def __init__(self) -> None:
        self.busy = False
        self.waiters: dict[str, collections.deque[asyncio.Future]] = {kind: collections.deque() for kind in self.KINDS}

    @contextlib.asynccontextmanager
    async def slot(self, kind: str):
        if kind not in self.waiters:
            raise ValueError(f"unknown kind {kind!r}")
        if self.busy:
            future = asyncio.get_running_loop().create_future()
            self.waiters[kind].append(future)
            try:
                await future
            except asyncio.CancelledError:
                if future.done() and not future.cancelled():
                    self._release()  # the permit came to this waiter as it was cancelled: give it to the next
                else:
                    self.waiters[kind].remove(future)
                raise
        else:
            self.busy = True
        try:
            yield
        finally:
            self._release()

    def _release(self) -> None:
        for kind in self.KINDS:
            while self.waiters[kind]:
                future = self.waiters[kind].popleft()
                if not future.done():
                    future.set_result(None)  # busy stays True: the permit goes to this waiter
                    return
        self.busy = False


class RunQueue:
    """Per-model worker queue with atomic claiming, cancel, URI cleanup, and startup recovery."""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        client: EndpointClient,
        objects: ObjectStore | None = None,
        derive_fn: DeriveFn | None = None,
        derive_batch_fn: DeriveBatchFn | None = None,
    ):
        self.settings = settings
        self.store = store
        self.client = client
        self.objects = objects if objects is not None else (ObjectStore(settings) if settings.s3_bucket else None)
        self.derive_fn = default_derive if derive_fn is None else derive_fn
        self.derive_batch_fn = derive_batch_fn
        self.wake: dict[str, asyncio.Event] = {}
        self.workers: dict[str, asyncio.Task] = {}
        self.current: dict[int, asyncio.Task] = {}  # the GPU task of each run that is queued, running or waiting
        self.derive_gate = DeriveGate()
        self.derive_tasks: dict[int, asyncio.Task] = {}  # the derive step of each run in state deriving
        self.batch_tasks: dict[int, asyncio.Task] = {}  # derive_batch() of each batch in state deriving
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
        out = folder / {"embedding": "output.npy", "classification": "output.npz"}.get(run["task"], "output.h5ad")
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
            try:
                result = await self.send(run, form, body, out, deadline, on_wait)
            finally:
                if not self.stopping and self.derive_fn is not None:
                    body.unlink(missing_ok=True)  # derive() reads sample.h5ad (open question 30)
            self.store.set_run(
                rid,
                state="deriving",
                status=200,
                cells=result.cells,
                output_bytes=result.output_bytes,
                request_seconds=max(0.0, time.monotonic() - sent - waited),
            )
        except RunFailed as error:
            extra = {"sanity_report": json.dumps({"passed": False, "checks": error.checks})} if error.checks else {}
            self._end_run(rid, "failed", status=error.status, error=str(error)[:500], **extra)
            return
        except asyncio.CancelledError:
            if not self.stopping:  # a stop of the backend leaves the state for recover()
                self._end_run(rid, "cancelled")
            raise
        except Exception as error:  # a fault of this package: the run must not stay active
            logging.getLogger(__name__).exception("run %s failed", rid)
            self._end_run(rid, "failed", error=f"{type(error).__name__}: {error}"[:500])
            return
        if self.derive_fn is not None:  # the worker claims the next run now (open question 4)
            self.derive_tasks[rid] = asyncio.create_task(self._derive(run))

    async def _derive(self, run: dict) -> None:
        """The derive step of a run whose output is on the disk, as a "run" waiter of the gate."""
        assert self.derive_fn is not None
        rid = run["id"]
        body = self.settings.data_dir / "runs" / str(rid) / "request.h5ad"
        try:
            async with self.derive_gate.slot("run"):
                if json.loads(run["input"]).get("normalize") and not body.exists():
                    # A run of before open question 30 derives from its normalized body: write it again.
                    await asyncio.to_thread(write_body, self.settings, self.store, run, body)
                started = time.monotonic()
                await asyncio.to_thread(self.derive_fn, self.settings, self.store, rid)
                seconds = time.monotonic() - started
            self._end_run(rid, "done", derive_seconds=seconds)
        except asyncio.CancelledError:
            raise  # only stop() cancels it: recover() derives the run again
        except RunFailed as error:
            self._end_run(rid, "failed", status=error.status, error=str(error)[:500])
        except Exception as error:
            logging.getLogger(__name__).exception("derive of run %s failed", rid)
            self._end_run(rid, "failed", error=f"{type(error).__name__}: {error}"[:500])
        finally:
            self.derive_tasks.pop(rid, None)
            if not self.stopping:
                body.unlink(missing_ok=True)

    def _end_run(self, run_id: int, state: str, **fields) -> None:
        """The 1 writer of an end state of a run (open question 31). It moves the batch of the run on."""
        self.store.set_run(run_id, state=state, **fields)
        self._run_ended(run_id)

    def _run_ended(self, run_id: int) -> None:
        row = self.store.one("SELECT batch_id FROM runs WHERE id = ?", run_id)
        if row is not None and row["batch_id"] is not None:
            self._on_member_ended(int(row["batch_id"]))

    def _on_member_ended(self, batch_id: int) -> None:
        """Move a batch whose member runs are all in an end state to cancelled, failed, or deriving."""
        counts = self.store.one(
            "SELECT COUNT(*) AS total, SUM(state = 'done') AS done, SUM(state = 'failed') AS failed, "
            "SUM(state NOT IN ('done', 'failed', 'cancelled')) AS active FROM runs WHERE batch_id = ?",
            batch_id,
        )
        if counts is None or not counts["total"] or counts["active"]:
            return  # a sibling is still active: the batch stays running
        if not counts["done"]:
            first = self.store.one(
                "SELECT batch_order, error FROM runs WHERE batch_id = ? AND state = 'failed' "
                "ORDER BY batch_order LIMIT 1",
                batch_id,
            )
            state = "failed" if counts["failed"] else "cancelled"
            error = f"member {first['batch_order']}: {first['error']}"[:500] if first else None
            self.store.end_batch(batch_id, state, error)  # WHERE state IN ('queued', 'running')
            return
        if self.store.cas_batch(batch_id, "running", "deriving"):  # 1 statement: 1 caller wins
            self._schedule_batch_derive(batch_id)

    def _schedule_batch_derive(self, batch_id: int) -> None:
        """Start derive_batch() of a batch in state deriving. 1 task for each batch."""
        if batch_id in self.batch_tasks:
            return

        async def go() -> None:
            try:
                async with self.derive_gate.slot("bulk"):
                    started = time.monotonic()
                    fn = self.derive_batch_fn or _default_derive_batch
                    await asyncio.to_thread(fn, self.settings, self.store, batch_id)
                    seconds = time.monotonic() - started
                self.store.set_batch(batch_id, state="done", error=None, derive_seconds=seconds)
            except asyncio.CancelledError:
                raise  # stop(): the batch stays deriving, and recover() starts it again
            except RunFailed as error:
                self.store.set_batch(batch_id, state="failed", error=str(error)[:500])
            except Exception as error:
                logging.getLogger(__name__).exception("derive of batch %s failed", batch_id)
                self.store.set_batch(batch_id, state="failed", error=f"{type(error).__name__}: {error}"[:500])
            finally:
                self.batch_tasks.pop(batch_id, None)

        self.batch_tasks[batch_id] = asyncio.create_task(go())

    async def recover(self) -> None:
        """Read the runs and batches that a stopped backend left active. Called 1 time, before the first request."""
        active = self.store.all("SELECT * FROM runs WHERE state NOT IN ('done', 'failed', 'cancelled') ORDER BY id")
        for run in active:
            if run["object_prefix"] and self.objects is not None:
                await asyncio.to_thread(self.objects.delete, run["object_prefix"])
                self.store.set_run(run["id"], object_prefix=None)
            if run["state"] == "deriving":
                if self.derive_fn is not None:
                    self.derive_tasks[run["id"]] = asyncio.create_task(self._derive(run))
                continue
            if run["state"] in ("running", "waiting"):
                if run["attempts"] >= 2:
                    self._end_run(run["id"], "failed", error="the backend stopped 2 times during this run")
                    continue
                self.store.set_run(run["id"], state="queued")
            self.submit(run["model"])
        for batch in self.store.all("SELECT id, state FROM batches WHERE state IN ('queued', 'running', 'deriving')"):
            if batch["state"] == "deriving":
                self._schedule_batch_derive(batch["id"])  # no second task: it checks batch_tasks
            else:
                self._on_member_ended(batch["id"])

    def cancel(self, run_id: int) -> bool:
        """Cancel a run that is queued, running or waiting. False for each other state."""
        run = self.store.one("SELECT state FROM runs WHERE id = ?", run_id)
        if run is None or run["state"] not in ("queued", "running", "waiting"):
            return False
        if self.store.cancel_queued(run_id):  # 1 statement: UPDATE ... WHERE id = ? AND state = 'queued'
            self._run_ended(run_id)  # the 3rd end path of consideration 22
            return True
        task = self.current.get(run_id)
        if task is not None:
            task.cancel()  # run_one writes `cancelled` through _end_run()
        return task is not None

    def cancel_batch(self, batch_id: int) -> bool:
        """Cancel the active member runs. False for a batch in deriving or in an end state (open question 31)."""
        batch = self.store.one("SELECT state FROM batches WHERE id = ?", batch_id)
        if batch is None or batch["state"] not in ("queued", "running"):
            return False
        # No await in this loop: the worker cannot claim a member run between 2 cancels.
        for run in self.store.all(
            "SELECT id FROM runs WHERE batch_id = ? AND state IN ('queued', 'running', 'waiting') ORDER BY batch_order",
            batch_id,
        ):
            self.cancel(run["id"])
        return True

    def retry_batch(self, batch_id: int) -> str:
        """Start a retry: "gpu" re-queues failed and cancelled runs, "cpu" derives the batch again. LookupError."""
        batch = self.store.one("SELECT * FROM batches WHERE id = ?", batch_id)
        if batch is None:
            raise LookupError(f"no batch {batch_id}")
        counts = self.store.one(
            "SELECT SUM(state = 'done') AS done, SUM(state IN ('failed', 'cancelled')) AS again "
            "FROM runs WHERE batch_id = ?",
            batch_id,
        )
        if batch["state"] in END_STATES and counts["again"]:
            self.store.retry_members(batch_id)  # 1 transaction, with a new turn key for the batch
            self.submit(batch["model"])
            return "gpu"
        if batch["state"] == "failed" and counts["done"] and not counts["again"]:
            if self.store.cas_batch(batch_id, "failed", "deriving"):
                self.store.set_batch(batch_id, error=None, finished_at=None)
                self._schedule_batch_derive(batch_id)
                return "cpu"
        raise LookupError(f"batch {batch_id} is {batch['state']} and has nothing to retry")

    async def stop(self) -> None:
        self.stopping = True
        tasks = [
            *self.workers.values(),
            *self.current.values(),
            *self.derive_tasks.values(),
            *self.batch_tasks.values(),
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _default_derive_batch(settings: Settings, store: Store, batch_id: int) -> None:
    from singlomers_web.batch_derive import derive_batch  # step 3; a late import keeps step 2 importable

    derive_batch(settings, store, batch_id)
