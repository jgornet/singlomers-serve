"""Unit tests T18 and spoke/S3 client helpers for singlomers-web Step 8."""

from __future__ import annotations

import sqlite3

import boto3
import httpx
import pytest
from moto import mock_aws

from singlomers_web.client import EndpointClient
from singlomers_web.objects import ObjectStore
from singlomers_web.settings import Settings
from singlomers_web.store import Store


def test_t18_sqlite_migration_on_existing_db(tmp_path):
    db_path = tmp_path / "web.db"
    # Create an older web.db with only samples and runs (no classifier_id, no training tables).
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE samples (
          id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, conversion TEXT,
          bytes INTEGER NOT NULL, cells INTEGER NOT NULL, genes INTEGER NOT NULL,
          summary TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE runs (
          id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL REFERENCES samples(id),
          model TEXT NOT NULL, task TEXT NOT NULL, arguments TEXT NOT NULL, input TEXT NOT NULL,
          form TEXT, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, status INTEGER, error TEXT,
          cells INTEGER, request_bytes INTEGER, output_bytes INTEGER, object_prefix TEXT,
          wait_seconds REAL NOT NULL DEFAULT 0, request_seconds REAL, derive_seconds REAL,
          created_at TEXT NOT NULL, finished_at TEXT);
        INSERT INTO samples VALUES ('s1', 'breast.h5ad', 'h5ad', NULL, 100, 50, 20, '{}', '2026-12-01T00:00:00Z');
        INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at)
          VALUES ('s1', 'cifm-v1', 'embedding', '{}', '{}', 'done', '2026-12-01T00:01:00Z');
        """
    )
    con.close()

    store = Store(db_path)
    try:
        # Existing rows preserved.
        assert store.one("SELECT name FROM samples WHERE id = 's1'")["name"] == "breast.h5ad"
        assert store.one("SELECT model, classifier_id FROM runs WHERE id = 1") == {
            "model": "cifm-v1",
            "classifier_id": None,
        }
        # New tables usable.
        store.upsert_dataset(
            id="als-v1",
            name="ALS 244-slide Visium",
            s3_uri="s3://singlomers-gke/datasets/als-v1",
            nfs_path="/mnt/datasets/als-v1",
            has_manifest=1,
            has_weights=1,
            state="ready",
            created_at="2026-12-14T00:00:00Z",
        )
        assert store.get_dataset("als-v1")["has_manifest"] == 1
        store.upsert_classifier(
            id="abcdef0123456789",
            name="breast-cls",
            source="upload",
            job_id=None,
            base_model="cifm-v2-100m-data-v1-23m",
            hidden_size=512,
            classes='["tumour", "stroma"]',
            s3_uri="s3://singlomers-gke/classifiers/abcdef0123456789/classifier.skops",
            sha256="a" * 64,
            created_at="2026-12-14T00:00:00Z",
        )
        assert store.get_classifier("abcdef0123456789")["hidden_size"] == 512
        jid = store.run(
            "INSERT INTO training_jobs (name, recipe, base_model, base_image, dataset_id, sample_ids, hyperparams, "
            "state, s3_prefix, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            "als-run-1",
            "als-finetune",
            "cifm-v2-100m-data-v1-23m",
            "img@sha256:" + "0" * 64,
            "als-v1",
            "[]",
            "{}",
            "queued",
            "training/1",
            "2026-12-14T00:00:00Z",
        )
        store.set_training_job(jid, state="done", preemptions=2)
        row = store.get_training_job(jid)
        assert row["state"] == "done"
        assert row["preemptions"] == 2
        assert row["finished_at"] is not None
    finally:
        store.close()


@mock_aws
def test_object_store_training_and_classification_uris(tmp_path):
    creds = tmp_path / "creds"
    creds.write_text("[default]\naws_access_key_id = test\naws_secret_access_key = test\n")
    boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test").create_bucket(
        Bucket="bkt"
    )
    settings = Settings(data_dir=tmp_path, s3_bucket="bkt", s3_region="us-east-1", s3_credentials=creds)
    obj = ObjectStore(settings, retry_delay=0.0)

    prefix, in_uri, out_uri = obj.uris(7, "classification")
    assert out_uri.endswith("/output.npz")
    assert prefix.startswith("runs/7-")

    uri = obj.put_bytes("training/3/progress.json", b'{"epoch": 2}', "application/json")
    assert uri == "s3://bkt/training/3/progress.json"
    assert obj.read_json_optional("training/3/progress.json") == {"epoch": 2}
    assert obj.read_json_optional("training/3/missing.json") is None
    obj.delete("training/3")
    assert obj.read_json_optional("training/3/progress.json") is None


@pytest.mark.asyncio
async def test_endpoint_client_spoke_scavenger_and_model_crud(tmp_path):
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "POST" and "/v1/scavengers/" in request.url.path:
            return httpx.Response(200, json={"metadata": {"name": "train-1"}})
        if request.method == "GET" and "/v1/scavengers/" in request.url.path:
            return httpx.Response(200, json={"state": "running", "preemptions": 1})
        if request.method == "DELETE" and "/v1/scavengers/" in request.url.path:
            return httpx.Response(204)
        if request.method == "POST" and "/v1/models/" in request.url.path:
            return httpx.Response(200, json={"metadata": {"name": "ft-als-1"}})
        if request.method == "DELETE" and "/v1/models/" in request.url.path:
            return httpx.Response(204)
        return httpx.Response(404)

    settings = Settings(data_dir=tmp_path, spoke_url="http://127.0.0.1:8090", spoke_token="tok")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = EndpointClient(settings, http)
        await client.create_scavenger("train-1", {"priority": 0})
        sc = await client.get_scavenger("train-1")
        assert sc == {"state": "running", "preemptions": 1}
        await client.delete_scavenger("train-1")
        await client.create_model("ft-als-1", {"engine": "singlomers"}, start=True)
        await client.delete_model("ft-als-1")

    assert len(calls) == 5
    assert "?start=1" in calls[3][1]
