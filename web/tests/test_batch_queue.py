"""The derive gate, the GPU/CPU overlap of RunQueue, and the batch transitions (T5, T6, T7, T25, T27)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.responses import JSONResponse

from singlomers_web.client import EndpointClient, RunFailed
from singlomers_web.runs import DeriveGate, RunQueue
from singlomers_web.samples import store_sample_file
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake

MODEL = "cifm-test"
INPUT = {"coordinates_key": "spatial", "gene_key": "index", "sample_key": None, "normalize": False}
ARGUMENTS = {"min_cells_per_sample": "1", "gene_key": "index"}


class FailCalls:
    """The fake Switchyard, with a 502 answer for the task calls of the given numbers (1 is the first call)."""

    def __init__(self, app, fail: tuple[int, ...] = ()):
        self.app, self.fail, self.calls = app, set(fail), 0

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and "/v1/tissue/" in scope["path"]:
            self.calls += 1
            if self.calls in self.fail:
                answer = JSONResponse({"error": {"message": "bad gateway", "code": "error"}}, status_code=502)
                return await answer(scope, receive, send)
        return await self.app(scope, receive, send)


class Recorder:
    """A derive_fn and a derive_batch_fn that write nothing. They record the calls."""

    def __init__(self, store: Store):
        self.store = store
        self.runs: list[int] = []
        self.batches: list[tuple[int, list[int]]] = []
        self.fail_batch = False
        self.fail_run = False

    def derive(self, settings: Settings, store: Store, run_id: int) -> None:
        self.runs.append(run_id)
        if self.fail_run:
            raise RuntimeError("a fault of the package")

    def derive_batch(self, settings: Settings, store: Store, batch_id: int) -> None:
        done = store.all("SELECT batch_order FROM runs WHERE batch_id = ? AND state = 'done' ORDER BY 1", batch_id)
        self.batches.append((batch_id, [r["batch_order"] for r in done]))
        if self.fail_batch:
            raise RunFailed(None, "the cohort derive failed")


@contextlib.asynccontextmanager
async def harness(tmp_path: Path, *, fail: tuple[int, ...] = (), samples: int = 3, derive_fn=None):
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    settings = Settings(data_dir=data, switchyard_url="https://switchyard.test", key="wk-key", request_timeout=120)
    store = Store(data / "web.db")
    for i in range(samples):
        path = make_h5ad(tmp_path / f"s{i}.h5ad", seed=i)
        store_sample_file(settings, store, f"sample{i}", path, f"s{i}.h5ad", "h5ad")
    fake = make_fake(key="wk-key", aliases=(MODEL,))
    wrapper = FailCalls(fake, fail)
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=wrapper))
    recorder = Recorder(store)
    queue = RunQueue(
        settings,
        store,
        EndpointClient(settings, http, retry_delay=0.01),
        derive_fn=derive_fn or recorder.derive,
        derive_batch_fn=recorder.derive_batch,
    )
    try:
        yield queue, store, wrapper, fake, recorder
    finally:
        await queue.stop()
        await http.aclose()
        store.close()


def make_batch(store: Store, members: int, *, user: int | None = None) -> int:
    batch = {"name": "b", "model": MODEL, "task": "embedding", "arguments": ARGUMENTS, "input_policy": {}}
    member = {"input": INPUT, "arguments": ARGUMENTS, "sanity_report": {"passed": True, "checks": []}}
    return store.create_batch(
        {**batch, "created_by_user_id": user}, [{**member, "sample_id": f"sample{i}"} for i in range(members)]
    )


def single_run(store: Store, sample: str = "sample0", input_: dict | None = None) -> int:
    run_id = store.run(
        "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
        "VALUES (?, ?, 'embedding', ?, ?, 'queued', '2026-12-17T00:00:00+00:00')",
        sample,
        MODEL,
        json.dumps(ARGUMENTS),
        json.dumps(input_ or INPUT),
    )
    store.join_ring(0, MODEL)
    return run_id


def members(store: Store, batch_id: int) -> list[dict]:
    return store.all("SELECT * FROM runs WHERE batch_id = ? ORDER BY batch_order", batch_id)


def batch_state(store: Store, batch_id: int) -> str:
    return store.one("SELECT state FROM batches WHERE id = ?", batch_id)["state"]


async def until(condition, timeout: float = 10.0) -> None:
    for _ in range(int(timeout / 0.02)):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("the condition did not become true")


async def test_derive_gate_gives_run_before_bulk() -> None:
    """T27: a run waiter goes before a bulk waiter, each class in order of arrival, and the holder is not stopped."""
    gate = DeriveGate()
    order: list[str] = []
    release = asyncio.Event()

    async def holder() -> None:
        async with gate.slot("bulk"):
            order.append("holder")
            await release.wait()

    async def waiter(kind: str, name: str) -> None:
        async with gate.slot(kind):
            order.append(name)
            await asyncio.sleep(0)

    first = asyncio.create_task(holder())
    await asyncio.sleep(0)
    tasks = [
        asyncio.create_task(waiter(kind, name))
        for kind, name in (("bulk", "b1"), ("run", "r1"), ("bulk", "b2"), ("run", "r2"))
    ]
    gone = asyncio.create_task(waiter("run", "cancelled"))
    await asyncio.sleep(0.05)
    assert order == ["holder"] and gate.busy  # a run waiter does not stop the bulk holder
    gone.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gone
    release.set()
    await asyncio.gather(first, *tasks)
    assert order == ["holder", "r1", "r2", "b1", "b2"]
    assert not gate.busy and not any(gate.waiters.values())
    with pytest.raises(ValueError):
        async with gate.slot("other"):
            pass


async def test_gpu_drains_while_the_gate_derives_one_run(tmp_path: Path) -> None:
    """T5: the GPU calls go on unthrottled, 1 derive at a time, and request.h5ad goes right after send()."""
    release = threading.Event()
    lock = threading.Lock()
    active, peak, bodies = 0, 0, []

    def slow_derive(settings: Settings, store: Store, run_id: int) -> None:
        nonlocal active, peak
        bodies.append((settings.data_dir / "runs" / str(run_id) / "request.h5ad").exists())
        with lock:
            active += 1
            peak = max(peak, active)
        release.wait(10)
        with lock:
            active -= 1

    async with harness(tmp_path, derive_fn=slow_derive) as (queue, store, wrapper, fake, _):
        try:
            ids = [single_run(store, f"sample{i}") for i in range(3)]
            queue.submit(MODEL)
            await until(lambda: wrapper.calls == 3 and len(queue.derive_tasks) == 3)
            states = [store.one("SELECT state FROM runs WHERE id = ?", i)["state"] for i in ids]
            assert states == ["deriving"] * 3  # all 3 GPU calls ended while the first derive holds the gate
            assert not any((queue.settings.data_dir / "runs" / str(i) / "request.h5ad").exists() for i in ids)
        finally:
            release.set()
        await until(lambda: all(store.one("SELECT state FROM runs WHERE id = ?", i)["state"] == "done" for i in ids))
        assert peak == 1
        assert bodies == [False, False, False]
        assert [r["form"] for r in store.all("SELECT form FROM runs ORDER BY id")] == ["body"] * 3


async def test_partial_failure_and_retry(tmp_path: Path) -> None:
    """T6: run 2 fails with 502, the batch derives over runs 1 and 3, and a retry runs only run 2 again."""
    async with harness(tmp_path, fail=(2,)) as (queue, store, wrapper, _, recorder):
        bid = make_batch(store, 3)
        queue.submit(MODEL)
        await until(lambda: batch_state(store, bid) == "done")
        rows = members(store, bid)
        assert [r["state"] for r in rows] == ["done", "failed", "done"]
        assert rows[1]["status"] == 502
        assert recorder.batches == [(bid, [0, 2])]
        assert wrapper.calls == 3

        assert queue.retry_batch(bid) == "gpu"
        assert batch_state(store, bid) == "running"
        await until(lambda: batch_state(store, bid) == "done")
        assert wrapper.calls == 4  # only run 2 went to the GPU again
        assert [r["state"] for r in members(store, bid)] == ["done"] * 3
        assert recorder.batches[-1] == (bid, [0, 1, 2])
        with pytest.raises(LookupError):
            queue.retry_batch(bid)  # done, and no member to run again
        with pytest.raises(LookupError):
            queue.retry_batch(9999)

        # A batch that failed in the CPU step with 0 failed members derives again with 0 GPU calls.
        recorder.fail_batch = True
        second = make_batch(store, 2)
        queue.submit(MODEL)
        await until(lambda: batch_state(store, second) == "failed")
        assert "cohort derive failed" in store.one("SELECT error FROM batches WHERE id = ?", second)["error"]
        calls = wrapper.calls
        recorder.fail_batch = False
        assert queue.retry_batch(second) == "cpu"
        await until(lambda: batch_state(store, second) == "done")
        assert wrapper.calls == calls
        row = store.one("SELECT error, finished_at FROM batches WHERE id = ?", second)
        assert row["error"] is None and row["finished_at"] is not None


async def test_six_end_paths_move_the_batch(tmp_path: Path) -> None:
    """T25: each path that ends the last member run of a batch moves the batch on."""
    async with harness(tmp_path, fail=(3, 4, 5)) as (queue, store, wrapper, fake, recorder):
        # 1. The derive step of the last member ends: deriving, then done.
        derived = make_batch(store, 1)
        queue.submit(MODEL)
        await until(lambda: batch_state(store, derived) == "done")
        assert recorder.batches == [(derived, [0])]

        # 2. send() fails for the last member (call 3), and a sibling is done: deriving, then done.
        sent = make_batch(store, 2)
        queue.submit(MODEL)
        await until(lambda: batch_state(store, sent) == "done")
        assert [r["state"] for r in members(store, sent)] == ["done", "failed"]
        assert recorder.batches[-1] == (sent, [0])
        # send() fails for each member (calls 4 and 5): failed, with the error of the first member.
        all_failed = make_batch(store, 1)
        all_failed_2 = make_batch(store, 1)
        queue.submit(MODEL)
        await until(lambda: batch_state(store, all_failed) == "failed" and batch_state(store, all_failed_2) == "failed")
        assert store.one("SELECT error FROM batches WHERE id = ?", all_failed)["error"].startswith("member 0: ")

        # 3. A cancel of a queued member: the batch is cancelled; with a done sibling it derives.
        queued = make_batch(store, 2)
        store.set_run(members(store, queued)[0]["id"], state="done")
        store.cas_batch(queued, "queued", "running")
        assert queue.cancel(members(store, queued)[1]["id"])
        await until(lambda: batch_state(store, queued) == "done")
        only_queued = make_batch(store, 1)
        assert queue.cancel(members(store, only_queued)[0]["id"])
        assert batch_state(store, only_queued) == "cancelled"

        # 4. A cancel of a running member (it waits on a 503): cancelled.
        fake.state.script = [(503, {"retry-after": "30"})]
        running = make_batch(store, 1)
        queue.submit(MODEL)
        rid = members(store, running)[0]["id"]
        await until(lambda: store.one("SELECT state FROM runs WHERE id = ?", rid)["state"] == "waiting")
        assert batch_state(store, running) == "running"
        assert queue.cancel(rid)
        await until(lambda: batch_state(store, running) == "cancelled")

        # 5. recover() fails a member that the backend stopped 2 times: failed.
        recovered = make_batch(store, 1)
        store.run("UPDATE runs SET state = 'running', attempts = 2 WHERE batch_id = ?", recovered)
        store.cas_batch(recovered, "queued", "running")
        await queue.recover()
        assert batch_state(store, recovered) == "failed"
        assert "stopped 2 times" in store.one("SELECT error FROM batches WHERE id = ?", recovered)["error"]

        # 6. A fault of the package in the derive step: failed.
        recorder.fail_run = True
        fault = make_batch(store, 1)
        queue.submit(MODEL)
        await until(lambda: batch_state(store, fault) == "failed")
        assert "RuntimeError" in store.one("SELECT error FROM batches WHERE id = ?", fault)["error"]
        finished = store.all("SELECT finished_at FROM batches WHERE state IN ('done', 'failed', 'cancelled')")
        assert all(row["finished_at"] for row in finished)


async def test_cancel_batch_and_recover(tmp_path: Path) -> None:
    """T7: cancel_batch() cancels queued and running members, and recover() waits on the gate with no duplicate."""
    async with harness(tmp_path) as (queue, store, wrapper, fake, recorder):
        fake.state.script = [(503, {"retry-after": "30"})]
        bid = make_batch(store, 3)
        queue.submit(MODEL)
        first = members(store, bid)[0]["id"]
        await until(lambda: store.one("SELECT state FROM runs WHERE id = ?", first)["state"] == "waiting")
        assert [r["state"] for r in members(store, bid)] == ["waiting", "queued", "queued"]
        assert queue.cancel_batch(bid)
        await until(lambda: batch_state(store, bid) == "cancelled")
        assert [r["state"] for r in members(store, bid)] == ["cancelled"] * 3
        assert not queue.cancel_batch(bid)  # an end state
        assert not queue.cancel_batch(9999)
        assert queue.retry_batch(bid) == "gpu"  # a cancelled batch runs its members again
        await until(lambda: batch_state(store, bid) == "done")
        assert wrapper.calls == 4  # the 503 of member 0, then 3 calls of the retry
        store.cas_batch(bid, "done", "deriving")
        assert not queue.cancel_batch(bid)  # deriving: the route answers 409
        store.cas_batch(bid, "deriving", "done")

    # A stopped backend left: a run in deriving, a batch in deriving, and a running batch whose members ended.
    async with harness(tmp_path / "again") as (queue, store, wrapper, fake, recorder):
        deriving = single_run(store)
        store.run("UPDATE runs SET state = 'deriving' WHERE id = ?", deriving)
        left = make_batch(store, 2)
        store.run("UPDATE runs SET state = 'done' WHERE batch_id = ?", left)
        store.cas_batch(left, "queued", "deriving")
        ended = make_batch(store, 2)
        store.run("UPDATE runs SET state = 'done' WHERE batch_id = ?", ended)
        store.cas_batch(ended, "queued", "running")
        stopped = make_batch(store, 2)
        rows = members(store, stopped)
        store.set_run(rows[0]["id"], state="done")
        store.run("UPDATE runs SET state = 'running', attempts = 2 WHERE id = ?", rows[1]["id"])
        store.cas_batch(stopped, "queued", "running")

        release = asyncio.Event()

        async def hold() -> None:
            async with queue.derive_gate.slot("bulk"):
                await release.wait()

        holder = asyncio.create_task(hold())
        await asyncio.sleep(0)
        await queue.recover()
        await asyncio.sleep(0.05)
        assert recorder.runs == [] and recorder.batches == []  # all wait on the gate
        assert batch_state(store, ended) == "deriving" and batch_state(store, stopped) == "deriving"
        queue._schedule_batch_derive(left)  # a second call starts no second task
        queue._on_member_ended(ended)
        release.set()
        await holder
        await until(lambda: all(batch_state(store, b) == "done" for b in (left, ended, stopped)))
        assert recorder.runs == [deriving]  # the run waiter went first
        assert sorted(b for b, _ in recorder.batches) == sorted([left, ended, stopped])
        assert store.one("SELECT state FROM runs WHERE id = ?", deriving)["state"] == "done"
        assert members(store, stopped)[1]["state"] == "failed"
        assert wrapper.calls == 0
