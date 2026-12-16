"""Tests for EndpointClient, Workload key scoping, spoke states, and streaming (T5, T23, T25)."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pytest

from singlomers_web.app import create_app
from singlomers_web.client import EndpointClient, RunFailed
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake


async def test_models_workload_key_and_spoke_token_file(tmp_path: Path) -> None:
    fake = make_fake(
        key="wk-key",
        aliases=("cifm-test",),
        extra_models=("other-ns/foreign-model",),
        spoke_token="tok-1",
    )
    tok_file = tmp_path / "spoke.token"
    tok_file.write_text("bad-token\n")
    settings = Settings(
        data_dir=tmp_path / "data",
        switchyard_url="https://switchyard.test",
        key="wk-key",
        spoke_url="https://spoke.test",
        spoke_token_file=tok_file,
    )
    app = create_app(settings, transport=httpx.ASGITransport(app=fake))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            r1 = await api.get("/api/models")
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["list_error"] is None
            assert body1["spoke_error"] is not None
            by_name = {m["name"]: m for m in body1["models"]}
            assert by_name["cifm-test"]["callable"] is True
            assert "state" not in by_name["cifm-test"]
            assert by_name["other-ns/foreign-model"]["callable"] is False
            assert "Bearer wk-key" in fake.state.model_auth_headers

            # Rotate token file on disk with no restart -> spoke succeeds and joins by namespace/alias
            tok_file.write_text("tok-1\n")
            states = await app.state.client.states(force=True)
            assert states == {"cifm-test": {"state": "parked", "queued": 0, "lastRequestAt": None}}
            assert app.state.client.spoke_error is None
            r2 = await api.get("/api/models")
            assert r2.json()["models"][0]["state"] == "parked"


async def test_call_success_retries_refusals_and_deadline(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "in.h5ad")
    fake = make_fake(key="wk-key", aliases=("cifm-test",))
    settings = Settings(data_dir=tmp_path, switchyard_url="https://switchyard.test", key="wk-key", request_timeout=10.0)
    waits: list[int] = []

    async def on_wait(seconds: int) -> None:
        waits.append(seconds)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fake)) as http:
        client = EndpointClient(settings, http, retry_delay=0.01)

        # 503 Retry-After + 429 Retry-After -> waits then succeeds
        fake.state.script = [(503, {"retry-after": "1"}), (429, {"retry-after": "2"})]
        out = tmp_path / "out.npy"
        res = await client.call(
            "cifm-test",
            "embedding",
            {"radius": 20},
            h5ad,
            "application/x-hdf5",
            out,
            time.monotonic() + 30.0,
            on_wait,
        )
        assert waits == [1, 2]
        assert res.cells == 24
        assert out.exists() and res.output_bytes == out.stat().st_size

        # 403 not in Workload aliases
        with pytest.raises(RunFailed) as exc403:
            await client.call(
                "forbidden-model",
                "embedding",
                {},
                h5ad,
                "application/x-hdf5",
                tmp_path / "out403.npy",
                time.monotonic() + 30.0,
                on_wait,
            )
        assert exc403.value.status == 403
        assert "singlomers-web.yaml" in str(exc403.value)

        # 429 without Retry-After -> quota error
        fake.state.script = [(429, {})]
        with pytest.raises(RunFailed) as exc429:
            await client.call(
                "cifm-test",
                "embedding",
                {},
                h5ad,
                "application/x-hdf5",
                tmp_path / "out429.npy",
                time.monotonic() + 30.0,
                on_wait,
            )
        assert exc429.value.status == 429
        assert "quota" in str(exc429.value).lower()

        # 504 -> Gateway timeout message
        fake.state.script = [(504, {})]
        with pytest.raises(RunFailed) as exc504:
            await client.call(
                "cifm-test",
                "embedding",
                {},
                h5ad,
                "application/x-hdf5",
                tmp_path / "out504.npy",
                time.monotonic() + 30.0,
                on_wait,
            )
        assert exc504.value.status == 504
        assert "300 s" in str(exc504.value)

        # 422 -> pipeline refused
        fake.state.script = [(422, {})]
        with pytest.raises(RunFailed) as exc422:
            await client.call(
                "cifm-test",
                "embedding",
                {},
                h5ad,
                "application/x-hdf5",
                tmp_path / "out422.npy",
                time.monotonic() + 30.0,
                on_wait,
            )
        assert exc422.value.status == 422

        # 401 -> bad key
        bad_client = EndpointClient(
            Settings(data_dir=tmp_path, switchyard_url="https://switchyard.test", key="wrong"),
            http,
        )
        with pytest.raises(RunFailed) as exc401:
            await bad_client.call(
                "cifm-test",
                "embedding",
                {},
                h5ad,
                "application/x-hdf5",
                tmp_path / "out401.npy",
                time.monotonic() + 30.0,
                on_wait,
            )
        assert exc401.value.status == 401

        # Wait exceeding deadline fails with timeout message
        fake.state.script = [(503, {"retry-after": "60"})]
        with pytest.raises(RunFailed, match="did not wake"):
            await client.call(
                "cifm-test",
                "embedding",
                {},
                h5ad,
                "application/x-hdf5",
                tmp_path / "out_dead.npy",
                time.monotonic() + 5.0,
                on_wait,
            )


async def test_connect_error_midstream_drop_and_300mb_stream(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "in.h5ad")
    settings = Settings(data_dir=tmp_path, switchyard_url="https://switchyard.test", key="wk-key")

    async def noop_wait(_: int) -> None:
        pass

    # 3 refused connections
    attempts = 0

    def connect_fail(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(connect_fail)) as http:
        client = EndpointClient(settings, http, retry_delay=0.01)
        with pytest.raises(RunFailed, match="refused the connection 3 times"):
            await client.call(
                "cifm-test",
                "embedding",
                {},
                h5ad,
                "application/x-hdf5",
                tmp_path / "fail.npy",
                time.monotonic() + 30.0,
                noop_wait,
            )
        assert attempts == 3

    # Mid-stream drop deletes partial output file
    class DroppingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"partial-bytes"
            raise httpx.ReadError("stream cut off at 300 s")

    def drop_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=DroppingStream(), headers={"x-singlomers-cells": "24"})

    partial_out = tmp_path / "partial.npy"
    async with httpx.AsyncClient(transport=httpx.MockTransport(drop_handler)) as http:
        client = EndpointClient(settings, http)
        with pytest.raises(RunFailed, match="ReadError"):
            await client.call(
                "cifm-test",
                "embedding",
                {},
                h5ad,
                "application/x-hdf5",
                partial_out,
                time.monotonic() + 30.0,
                noop_wait,
            )
    assert not partial_out.exists()

    # 300 MB stream to disk (300 chunks of 1 MiB) without holding 300 MB in memory
    chunk_1mb = b"x" * (1 << 20)

    class BigStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(300):
                yield chunk_1mb

    def big_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=BigStream(), headers={"x-singlomers-cells": "500000"})

    big_out = tmp_path / "big.npy"
    async with httpx.AsyncClient(transport=httpx.MockTransport(big_handler)) as http:
        client = EndpointClient(settings, http)
        res = await client.call(
            "cifm-test",
            "embedding",
            {},
            h5ad,
            "application/x-hdf5",
            big_out,
            time.monotonic() + 60.0,
            noop_wait,
        )
    assert res.cells == 500000
    assert res.output_bytes == 300 * (1 << 20)
    assert big_out.stat().st_size == 300 * (1 << 20)
    big_out.unlink()
