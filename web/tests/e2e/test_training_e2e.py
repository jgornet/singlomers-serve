"""End-to-end integration test for ALS training, preemption, deploy, CPU classifier-fit, and classification (T26)."""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
from pathlib import Path

import anndata
import boto3
import httpx
import numpy as np
import pandas as pd
from moto import mock_aws

from singlomers_web.app import create_app
from singlomers_web.settings import Settings

H = {"X-Singlomers-Web": "1"}


class _FakeCluster:
    """In-process fake Token Factory spoke + Switchyard for full E2E testing."""

    def __init__(self, s3_client):
        self.s3 = s3_client
        self.scavengers: dict[str, dict] = {}
        self.models: dict[str, dict] = {
            "cifm-v2-100m-data-v1-23m": {
                "name": "cifm-v2-100m-data-v1-23m",
                "state": "parked",
                "spec": {"image": "cr.example/singlomers@sha256:" + "a" * 64},
            }
        }

    def transport(self) -> httpx.MockTransport:
        cluster = self

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v1/models":
                if request.url.host == "spoke.test":
                    return httpx.Response(
                        200,
                        json=[
                            {"key": f"cedana-inference/{k}", "state": v.get("state", "parked")}
                            for k, v in cluster.models.items()
                        ],
                    )
                return httpx.Response(
                    200,
                    json={"data": [{"id": k, "api_kind": "http"} for k in cluster.models]},
                )

            if path.startswith("/v1/scavengers/cedana-inference/"):
                name = path.rsplit("/", 1)[-1]
                if request.method == "POST":
                    spec = json.loads(request.content.decode())
                    cluster.scavengers[name] = {
                        "key": f"cedana-inference/{name}",
                        "state": "running",
                        "preemptions": 0,
                        "spec": spec,
                    }
                    return httpx.Response(201, json=cluster.scavengers[name])
                if request.method == "GET":
                    if name not in cluster.scavengers:
                        return httpx.Response(404)
                    return httpx.Response(200, json=cluster.scavengers[name])
                if request.method == "DELETE":
                    cluster.scavengers.pop(name, None)
                    return httpx.Response(204)

            if path.startswith("/v1/models/cedana-inference/"):
                name = path.rsplit("/", 1)[-1]
                if request.method == "GET":
                    if name not in cluster.models:
                        return httpx.Response(404)
                    return httpx.Response(200, json=cluster.models[name])
                if request.method == "POST":
                    spec = json.loads(request.content.decode())
                    cluster.models[name] = {"name": name, "state": "parked", "spec": spec}
                    return httpx.Response(201, json=cluster.models[name])
                if request.method == "DELETE":
                    cluster.models.pop(name, None)
                    return httpx.Response(204)

            if "/v1/tissue/embedding" in path:
                # Return deterministic linearly separable embeddings for 60 cells (dim 8).
                rng = np.random.default_rng(11)
                emb = rng.normal(0, 0.05, size=(60, 8)).astype(np.float32)
                for i in range(60):
                    emb[i, i % 3] += 4.0
                buf = io.BytesIO()
                np.save(buf, emb)
                return httpx.Response(200, content=buf.getvalue(), headers={"content-type": "application/x-npy"})

            if "/v1/tissue/classification" in path:
                body = json.loads(request.content.decode())
                out_uri = body["output_uri"]
                out_key = out_uri.split("/", 3)[3]
                labels = np.array(["immune", "stroma", "tumour"])
                scores = np.full((60, 3), 0.05, dtype=np.float32)
                for i in range(60):
                    cls = i % 3
                    scores[i, cls] = 0.9
                buf = io.BytesIO()
                np.savez(buf, scores=scores, labels=labels)
                cluster.s3.put_object(Bucket="bkt", Key=out_key, Body=buf.getvalue())
                return httpx.Response(200, json={"output_uri": out_uri, "cells": 60, "classes": 3})

            return httpx.Response(404)

        return httpx.MockTransport(handler)


def _make_sample_bytes(n_cells: int = 60) -> bytes:
    rng = np.random.default_rng(42)
    linear = rng.exponential(1.0, size=(n_cells, 12))
    x = np.log1p(linear / linear.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)  # CP10K log1p
    labels = [["immune", "stroma", "tumour"][i % 3] for i in range(n_cells)]
    adata = anndata.AnnData(
        X=x,
        obs=pd.DataFrame({"cell_type": labels}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"ENSG{i:06d}" for i in range(12)]),
    )
    adata.obsm["spatial"] = rng.uniform(0, 100, size=(n_cells, 2)).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".h5ad") as f:
        adata.write_h5ad(f.name)
        return Path(f.name).read_bytes()


async def test_t26_end_to_end_training_deploy_classifier_and_classification(tmp_path: Path) -> None:
    with mock_aws():
        await _run_t26(tmp_path)


async def _run_t26(tmp_path: Path) -> None:
    s3 = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    s3.create_bucket(Bucket="bkt")
    cluster = _FakeCluster(s3)

    creds = tmp_path / "creds"
    creds.write_text("[default]\naws_access_key_id = test\naws_secret_access_key = test\n")
    settings = Settings(
        data_dir=tmp_path / "data",
        switchyard_url="https://switchyard.test",
        key="wk-key",
        spoke_url="https://spoke.test",
        spoke_token="tok",
        s3_bucket="bkt",
        s3_region="us-east-1",
        s3_credentials=creds,
        default_train_image="cr.example/singlomers@sha256:" + "a" * 64,
    )
    app = create_app(settings, transport=cluster.transport())
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            # Verify built SPA bundle serves cleanly at /.
            index = await api.get("/")
            assert index.status_code == 200
            assert "<!doctype html>" in index.text.lower()

            # 1. Register staged ALS dataset.
            ds = await api.post(
                "/api/datasets",
                json={
                    "id": "als-244",
                    "name": "ALS 244-slide LMDB",
                    "s3_uri": "s3://bkt/datasets/als-244",
                    "slides": 244,
                    "has_manifest": True,
                    "ready": True,
                },
                headers=H,
            )
            assert ds.status_code == 201

            # 2. Submit ALS fine-tuning job and simulate preemption + als_eval completion.
            job_res = await api.post(
                "/api/training",
                json={
                    "name": "als-e2e",
                    "recipe": "als-finetune",
                    "base_model": "cifm-v2-100m-data-v1-23m",
                    "dataset_id": "als-244",
                },
                headers=H,
            )
            assert job_res.status_code == 201, job_res.text
            jid = job_res.json()["id"]
            for _ in range(40):
                if f"train-{jid}" in cluster.scavengers:
                    break
                await asyncio.sleep(0.05)
            assert f"train-{jid}" in cluster.scavengers

            cluster.scavengers[f"train-{jid}"]["state"] = "suspended"
            cluster.scavengers[f"train-{jid}"]["preemptions"] = 1
            await app.state.training.poll_once()
            mid = (await api.get(f"/api/training/{jid}")).json()
            assert mid["state"] == "preempted"
            assert mid["preemptions"] == 1

            sha = "c" * 64
            metrics = {
                "model_sha256": sha,
                "best_spearman": 0.6812,
                "history": [
                    {"epoch": 1, "val_loss": 1.4, "val_spearman": 0.55},
                    {"epoch": 2, "val_loss": 1.1, "val_spearman": 0.6812, "preempted": True},
                ],
                "als_eval": {
                    "reconstruction": {
                        "overall": {"base_spearman": 0.61, "trained_spearman": 0.6812},
                        "targetals": {"base_spearman": 0.59, "trained_spearman": 0.67},
                        "spinal_cord": {"base_spearman": 0.63, "trained_spearman": 0.69},
                    },
                    "donor_probe": {
                        "spot_overall": {
                            "base_f1": 0.72,
                            "trained_f1": 0.81,
                            "base_auroc": 0.79,
                            "trained_auroc": 0.88,
                        },
                        "capture_area_pooled": {
                            "base_f1": 0.78,
                            "trained_f1": 0.86,
                            "base_auroc": 0.84,
                            "trained_auroc": 0.91,
                        },
                    },
                },
            }
            s3.put_object(Bucket="bkt", Key=f"training/{jid}/metrics.json", Body=json.dumps(metrics).encode())
            cluster.scavengers[f"train-{jid}"]["state"] = "completed"
            await app.state.training.poll_once()
            done_job = (await api.get(f"/api/training/{jid}")).json()
            assert done_job["state"] == "done"
            assert done_job["metrics"]["als_eval"]["reconstruction"]["overall"]["trained_spearman"] == 0.6812

            # 3. Deploy ft-als-e2e and verify 409 delete guard.
            dep = await api.post(f"/api/training/{jid}/deploy", json={}, headers=H)
            assert dep.status_code == 200
            alias = dep.json()["deployed_model"]
            assert alias == "ft-als-e2e"
            assert (await api.delete(f"/api/training/{jid}", headers=H)).status_code == 409

            # Refresh Switchyard model list so ft-als-e2e is callable.
            await app.state.client.models()

            # 4. Upload sample, run embedding (with_centre_cells=False), then CPU classifier-fit.
            up = await api.put(
                "/api/samples?name=als-slide.h5ad",
                content=_make_sample_bytes(60),
                headers={"content-type": "application/x-hdf5", **H},
            )
            assert up.status_code in (200, 201)
            sid = up.json()["id"]

            emb_run = await api.post(
                "/api/runs",
                json={
                    "sample_id": sid,
                    "model": alias,
                    "task": "embedding",
                    "arguments": {"with_centre_cells": False, "min_cells_per_sample": 1},
                    "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
                },
                headers=H,
            )
            assert emb_run.status_code == 201, emb_run.text
            emb_id = emb_run.json()["id"]
            for _ in range(120):
                cur = (await api.get(f"/api/runs/{emb_id}")).json()
                if cur["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert cur["state"] == "done", cur.get("error")

            clf_job = await api.post(
                "/api/training",
                json={
                    "name": "als-celltype-head",
                    "recipe": "classifier-fit",
                    "base_model": alias,
                    "hyperparams": {"embedding_run_id": emb_id, "label_key": "cell_type"},
                },
                headers=H,
            )
            assert clf_job.status_code == 201, clf_job.text
            cjid = clf_job.json()["id"]
            for _ in range(100):
                cj = (await api.get(f"/api/training/{cjid}")).json()
                if cj["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert cj["state"] == "done", cj.get("error")
            clfs = (await api.get("/api/classifiers")).json()["classifiers"]
            trained_clf = next(c for c in clfs if c["job_id"] == cjid)
            cid = trained_clf["id"]
            assert cid

            # 5. Run classification on ft-als-e2e with the fitted classifier & inspect confusion matrix.
            cls_run = await api.post(
                "/api/runs",
                json={
                    "sample_id": sid,
                    "model": alias,
                    "task": "classification",
                    "classifier_id": cid,
                    "arguments": {"min_cells_per_sample": 1},
                    "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
                },
                headers=H,
            )
            assert cls_run.status_code == 201, cls_run.text
            cls_id = cls_run.json()["id"]
            for _ in range(120):
                cur = (await api.get(f"/api/runs/{cls_id}")).json()
                if cur["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert cur["state"] == "done", cur.get("error")
            assert cur["form"] == "uri"

            cmp = await api.get(f"/api/runs/{cls_id}/compare?obs=cell_type")
            assert cmp.status_code == 200
            assert cmp.json()["accuracy"] == 1.0
            assert cmp.json()["macro_f1"] == 1.0

            # 6. Undeploy and delete training job cleanly.
            assert (await api.delete(f"/api/training/{jid}/deploy", headers=H)).status_code == 200
            assert (await api.delete(f"/api/training/{jid}", headers=H)).status_code == 204
