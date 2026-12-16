"""Tests for ObjectStore and URI-form runs against moto S3 and fake Switchyard (T6, T7)."""

from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path

import anndata
import boto3
import h5py
import httpx
import numpy as np
import pytest
from moto import mock_aws

from singlomers_web.client import EndpointClient, RunFailed
from singlomers_web.objects import ObjectStore, read_credentials
from singlomers_web.runs import RunQueue
from singlomers_web.settings import BODY_LIMIT, Settings
from singlomers_web.store import Store
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake


def _write_creds(path: Path) -> Path:
    path.write_text("[default]\naws_access_key_id = test-ak\naws_secret_access_key = test-sk\n")
    return path


def test_read_credentials_and_form_table(tmp_path: Path) -> None:
    with pytest.raises(RunFailed, match="--s3-credentials"):
        read_credentials(None)
    creds_path = _write_creds(tmp_path / "creds")
    assert read_credentials(creds_path) == {"aws_access_key_id": "test-ak", "aws_secret_access_key": "test-sk"}

    store = Store(tmp_path / "web.db")
    try:
        # No bucket configured
        s_no = Settings(data_dir=tmp_path)
        q_no = RunQueue(s_no, store, EndpointClient(s_no, httpx.AsyncClient()))
        assert q_no.form(BODY_LIMIT) == "body"
        with pytest.raises(RunFailed, match="--s3-bucket"):
            q_no.form(BODY_LIMIT + 1)

        # Bucket configured
        s_s3 = Settings(data_dir=tmp_path, s3_bucket="bkt", s3_credentials=creds_path, max_uri_bytes=BODY_LIMIT + 100)
        q_s3 = RunQueue(s_s3, store, EndpointClient(s_s3, httpx.AsyncClient()))
        assert q_s3.form(BODY_LIMIT) == "body"
        assert q_s3.form(BODY_LIMIT + 1) == "uri"
        with pytest.raises(RunFailed, match="URI form"):
            q_s3.form(BODY_LIMIT + 101)
    finally:
        store.close()


async def test_uri_form_roundtrip_failure_and_cancel_cleanup(tmp_path: Path) -> None:
    with mock_aws():
        await _run_uri_form_test(tmp_path)


async def _run_uri_form_test(tmp_path: Path) -> None:
    creds = _write_creds(tmp_path / "creds")
    s3 = boto3.client("s3", region_name="us-west-2", aws_access_key_id="test-ak", aws_secret_access_key="test-sk")
    s3.create_bucket(Bucket="singlomers-test", CreateBucketConfiguration={"LocationConstraint": "us-west-2"})

    body = make_h5ad(tmp_path / "request.h5ad")
    fake = make_fake(key="wk-key", aliases=("cifm-test",))

    def uri_handler(payload: dict, task: str) -> int:
        in_key = payload["input_uri"].split("/", 3)[3]
        out_key = payload["output_uri"].split("/", 3)[3]
        obj = s3.get_object(Bucket="singlomers-test", Key=in_key)["Body"].read()
        with h5py.File(io.BytesIO(obj), "r") as f:
            adata = anndata.io.read_elem(f["/"])
        buf = io.BytesIO()
        np.save(buf, np.zeros((adata.n_obs, 8), dtype=np.float32))
        s3.put_object(Bucket="singlomers-test", Key=out_key, Body=buf.getvalue())
        return int(adata.n_obs)

    fake.state.uri_handler = uri_handler

    settings = Settings(
        data_dir=tmp_path,
        switchyard_url="https://switchyard.test",
        key="wk-key",
        s3_bucket="singlomers-test",
        s3_prefix="runs",
        s3_region="us-west-2",
        s3_credentials=creds,
    )
    store = Store(tmp_path / "web.db")
    store.run(
        "INSERT INTO samples (id, name, source, conversion, bytes, cells, genes, summary, created_at) "
        "VALUES ('s1', 'a.h5ad', 'h5ad', NULL, 100, 24, 8, '{}', '2026-12-09T00:00:00+00:00')"
    )
    run_id = store.run(
        "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) "
        "VALUES ('s1', 'cifm-test', 'embedding', '{}', '{}', 'running', '2026-12-09T00:00:00+00:00')"
    )
    run = store.one("SELECT * FROM runs WHERE id = ?", run_id)
    assert run is not None

    async def noop_wait(_: int) -> None:
        pass

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fake)) as http:
        objects = ObjectStore(settings, retry_delay=0.01)
        queue = RunQueue(settings, store, EndpointClient(settings, http), objects)

        # Success: writes output.npy and cleans up S3 objects
        out = tmp_path / "out.npy"
        res = await queue.send(run, "uri", body, out, time.monotonic() + 30.0, noop_wait)
        assert res.cells == 24
        assert out.exists() and res.output_bytes == out.stat().st_size
        assert s3.list_objects_v2(Bucket="singlomers-test").get("Contents", []) == []
        assert store.one("SELECT object_prefix FROM runs WHERE id = ?", run_id)["object_prefix"] is None

        # Failed Switchyard call still cleans up uploaded request.h5ad
        fake.state.script = [(422, {})]
        with pytest.raises(RunFailed):
            await queue.send(run, "uri", body, tmp_path / "fail.npy", time.monotonic() + 30.0, noop_wait)
        assert s3.list_objects_v2(Bucket="singlomers-test").get("Contents", []) == []

        # Cancelled task mid-wait still deletes S3 objects via asyncio.shield
        fake.state.script = [(503, {"retry-after": "5"})]

        async def cancel_wait(_: int) -> None:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await queue.send(run, "uri", body, tmp_path / "cancel.npy", time.monotonic() + 30.0, cancel_wait)
        assert s3.list_objects_v2(Bucket="singlomers-test").get("Contents", []) == []

        # Refused put (non-existent bucket) raises RunFailed
        bad_settings = Settings(
            data_dir=tmp_path,
            s3_bucket="no-such-bucket",
            s3_region="us-west-2",
            s3_credentials=creds,
        )
        with pytest.raises(RunFailed, match="S3 refused the put"):
            ObjectStore(bad_settings, retry_delay=0.01).put(body, "runs/1/request.h5ad")

    store.close()
