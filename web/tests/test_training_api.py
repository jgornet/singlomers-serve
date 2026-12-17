"""Unit tests T19-T22 for TrainingManager and /api/training*, /api/datasets*, /api/classifiers*."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import anndata
import boto3
import httpx
import numpy as np
import pandas as pd
import skops.io as sio
from fastapi.testclient import TestClient
from moto import mock_aws
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from singlomers_web.app import create_app
from singlomers_web.settings import Settings

H = {"X-Singlomers-Web": "1"}


class _FakeSpoke:
    def __init__(self):
        self.scavengers: dict[str, dict] = {}
        self.models: dict[str, dict] = {}
        self.deleted_scavengers: list[str] = []

    def transport(self) -> httpx.MockTransport:
        spoke = self

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v1/models" and request.method == "GET":
                if request.url.port == 8090:
                    return httpx.Response(
                        200,
                        json=[
                            {
                                "key": "cedana-inference/cifm-v2-100m-data-v1-23m",
                                "state": "parked",
                                "spec": {"image": "cr.example/singlomers@sha256:" + "a" * 64},
                            }
                        ],
                    )
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": "cifm-v2-100m-data-v1-23m", "api_kind": "http"},
                            {"id": "cifm-v2-1b-data-v2-33m", "api_kind": "http"},
                        ]
                    },
                )
            if "/v1/scavengers/" in path:
                name = path.rsplit("/", 1)[-1]
                if request.method == "POST":
                    spec = json.loads(request.content)
                    spoke.scavengers[name] = {"scavenger": {"spec": spec}, "state": "running", "preemptions": 0}
                    return httpx.Response(200, json={"metadata": {"name": name}})
                if request.method == "GET":
                    if name not in spoke.scavengers:
                        return httpx.Response(404)
                    return httpx.Response(200, json=spoke.scavengers[name])
                if request.method == "DELETE":
                    spoke.deleted_scavengers.append(name)
                    spoke.scavengers.pop(name, None)
                    return httpx.Response(204)
            if "/v1/models/" in path:
                name = path.rsplit("/", 1)[-1]
                if request.method == "POST":
                    spoke.models[name] = json.loads(request.content)
                    return httpx.Response(200, json={"metadata": {"name": name}})
                if request.method == "DELETE":
                    spoke.models.pop(name, None)
                    return httpx.Response(204)
            return httpx.Response(404)

        return httpx.MockTransport(handler)


def _sample_h5ad_bytes(n_cells: int = 80) -> bytes:
    rng = np.random.default_rng(1)
    x = rng.exponential(1.0, size=(n_cells, 20)).astype(np.float32)
    adata = anndata.AnnData(
        X=x,
        obs=pd.DataFrame(
            {"cell_type": ["tumour" if i % 2 == 0 else "stroma" for i in range(n_cells)]},
            index=[f"c{i}" for i in range(n_cells)],
        ),
        var=pd.DataFrame(index=[f"ENSG{i:06d}" for i in range(20)]),
    )
    adata.obsm["spatial"] = rng.uniform(0, 100, size=(n_cells, 2)).astype(np.float32)
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".h5ad") as f:
        adata.write_h5ad(f.name)
        return Path(f.name).read_bytes()


def _make_settings(tmp_path: Path) -> Settings:
    creds = tmp_path / "creds"
    creds.write_text("[default]\naws_access_key_id = test\naws_secret_access_key = test\n")
    return Settings(
        data_dir=tmp_path / "data",
        switchyard_url="http://127.0.0.1:4000",
        spoke_url="http://127.0.0.1:8090",
        spoke_token="tok",
        s3_bucket="bkt",
        s3_region="us-east-1",
        s3_credentials=creds,
        default_train_image="cr.example/singlomers@sha256:" + "a" * 64,
    )


@mock_aws
def test_t19_t20_t21_t22_training_lifecycle_preemption_recovery_deploy_and_cpu_cls(tmp_path):
    s3 = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    s3.create_bucket(Bucket="bkt")
    spoke = _FakeSpoke()
    settings = _make_settings(tmp_path)

    with TestClient(create_app(settings, transport=spoke.transport()), base_url="http://localhost") as client:
        # T20: AccessGuard CSRF rejects missing X-Singlomers-Web on text/plain.
        assert client.post("/api/training", content="{}", headers={"content-type": "text/plain"}).status_code == 403

        # Upload sample.
        up = client.put(
            "/api/samples?name=breast.h5ad",
            content=_sample_h5ad_bytes(),
            headers={"content-type": "application/x-hdf5", **H},
        )
        assert up.status_code in (200, 201), up.text
        sid = up.json()["id"]

        # T20: 1B model rejected.
        bad_1b = client.post(
            "/api/training",
            json={"name": "bad1b", "recipe": "fine-tune", "base_model": "cifm-v2-1b-data-v2-33m", "sample_ids": [sid]},
            headers=H,
        )
        assert bad_1b.status_code == 400

        # T20: budget cap enforced (>43200 rejected).
        bad_budget = client.post(
            "/api/training",
            json={
                "name": "badbudget",
                "recipe": "als-finetune",
                "base_model": "cifm-v2-100m-data-v1-23m",
                "sample_ids": [sid],
                "hyperparams": {"max_gpu_seconds": 99999},
            },
            headers=H,
        )
        assert bad_budget.status_code == 400

        # T20: unstaged dataset returns 409.
        ds_body = {
            "id": "als-v1",
            "name": "ALS 244",
            "s3_uri": "s3://bkt/datasets/als-v1",
            "has_manifest": True,
            "ready": False,
        }
        ds = client.post("/api/datasets", json=ds_body, headers=H)
        assert ds.status_code == 201
        unstaged = client.post(
            "/api/training",
            json={
                "name": "als1",
                "recipe": "als-finetune",
                "base_model": "cifm-v2-100m-data-v1-23m",
                "dataset_id": "als-v1",
            },
            headers=H,
        )
        assert unstaged.status_code == 409

        # Mark dataset ready and submit ALS job -> T19 checks RO mount & Scavenger creation.
        client.post("/api/datasets", json={**ds_body, "ready": True}, headers=H)
        res = client.post(
            "/api/training",
            json={
                "name": "als-muon-v1",
                "recipe": "als-finetune",
                "base_model": "cifm-v2-100m-data-v1-23m",
                "dataset_id": "als-v1",
            },
            headers=H,
        )
        assert res.status_code == 201, res.text
        jid = res.json()["id"]
        # Wait briefly for async submit task.
        for _ in range(30):
            if f"train-{jid}" in spoke.scavengers:
                break
            import time

            time.sleep(0.05)
        assert f"train-{jid}" in spoke.scavengers
        sc_spec = spoke.scavengers[f"train-{jid}"]["scavenger"]["spec"]
        assert sc_spec["preemptIdleModels"] is True
        assert sc_spec["wakeGPUPool"] is True
        mounts = sc_spec["podTemplate"]["containers"][0]["volumeMounts"]
        assert any(m["mountPath"] == "/mnt/datasets/als-v1" and m["readOnly"] is True for m in mounts)

        # T21: simulate preemption + S3 progress + restore failure recovery.
        s3.put_object(Bucket="bkt", Key=f"training/{jid}/progress.json", Body=b'{"epoch": 4, "status": "running"}')
        s3.put_object(
            Bucket="bkt",
            Key=f"training/{jid}/checkpoints/latest.json",
            Body=json.dumps({"epoch": 4, "prefix": f"s3://bkt/training/{jid}/checkpoints/epoch-4"}).encode(),
        )
        spoke.scavengers[f"train-{jid}"]["state"] = "suspended"
        spoke.scavengers[f"train-{jid}"]["preemptions"] = 1
        asyncio.run(client.app.state.training.poll_once())
        row = client.get(f"/api/training/{jid}").json()
        assert row["state"] == "preempted"
        assert row["preemptions"] == 1
        assert row["progress"]["epoch"] == 4

        # Simulate CRIU restore failure -> auto-recovery submits train-<jid>-r1 with --resume-from-uri.
        spoke.scavengers[f"train-{jid}"]["state"] = "failed"
        spoke.scavengers[f"train-{jid}"]["errorMessage"] = "restore failure: node replaced"
        asyncio.run(client.app.state.training.poll_once())
        assert f"train-{jid}-r1" in spoke.scavengers
        rec_args = spoke.scavengers[f"train-{jid}-r1"]["scavenger"]["spec"]["podTemplate"]["containers"][0]["args"]
        assert "--resume-from-uri" in rec_args

        # Complete recovery job and test T22 deploy + 409 delete guard + undeploy + delete.
        sha = "b" * 64
        s3.put_object(
            Bucket="bkt",
            Key=f"training/{jid}/metrics.json",
            Body=json.dumps({"model_sha256": sha, "best_spearman": 0.65}).encode(),
        )
        spoke.scavengers[f"train-{jid}-r1"]["state"] = "completed"
        asyncio.run(client.app.state.training.poll_once())
        done_row = client.get(f"/api/training/{jid}").json()
        assert done_row["state"] == "done"
        assert done_row["model_sha256"] == sha

        dep = client.post(f"/api/training/{jid}/deploy", json={}, headers=H)
        assert dep.status_code == 200, dep.text
        alias = dep.json()["deployed_model"]
        assert alias == "ft-als-muon-v1"
        m_spec = spoke.models[alias]["spec"]
        assert m_spec["repo"] == f"trained/{alias}"
        assert m_spec["revision"] == sha[:40]
        assert "@sha256:" in m_spec["image"]

        # Delete blocked with 409 while deployed.
        assert client.delete(f"/api/training/{jid}", headers=H).status_code == 409
        # Undeploy, then delete succeeds.
        assert client.delete(f"/api/training/{jid}/deploy", headers=H).status_code == 200
        assert client.delete(f"/api/training/{jid}", headers=H).status_code == 204

        # T20: CPU embedding-reuse classifier-fit (rejects with_centre_cells=True, succeeds for False).
        store = client.app.state.store
        bad_run_id = store.run(
            "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) VALUES (?,?,?,?,?,?,?)",
            sid,
            "cifm-v2-100m-data-v1-23m",
            "embedding",
            json.dumps({"with_centre_cells": True}),
            "{}",
            "done",
            "2026-12-14T00:00:00Z",
        )
        bad_cpu = client.post(
            "/api/training",
            json={
                "name": "bad-cls",
                "recipe": "classifier-fit",
                "base_model": "cifm-v2-100m-data-v1-23m",
                "hyperparams": {"embedding_run_id": bad_run_id, "label_key": "cell_type"},
            },
            headers=H,
        )
        assert bad_cpu.status_code == 400

        good_run_id = store.run(
            "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) VALUES (?,?,?,?,?,?,?)",
            sid,
            "cifm-v2-100m-data-v1-23m",
            "embedding",
            json.dumps({"with_centre_cells": False}),
            "{}",
            "done",
            "2026-12-14T00:00:00Z",
        )
        run_dir = settings.data_dir / "runs" / str(good_run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)
        emb = np.zeros((80, 16), dtype=np.float32)
        emb[0::2] = rng.normal(-2.0, 0.3, (40, 16))
        emb[1::2] = rng.normal(2.0, 0.3, (40, 16))
        np.save(run_dir / "output.npy", emb)

        cls_res = client.post(
            "/api/training",
            json={
                "name": "breast-cls",
                "recipe": "classifier-fit",
                "base_model": "cifm-v2-100m-data-v1-23m",
                "hyperparams": {"embedding_run_id": good_run_id, "label_key": "cell_type"},
            },
            headers=H,
        )
        assert cls_res.status_code == 201, cls_res.text
        cls_jid = cls_res.json()["id"]
        for _ in range(50):
            cur = client.get(f"/api/training/{cls_jid}").json()
            if cur["state"] in ("done", "failed"):
                break
            import time

            time.sleep(0.05)
        assert cur["state"] == "done", cur
        assert cur["metrics"]["accuracy"] >= 0.9
        clfs = client.get("/api/classifiers").json()["classifiers"]
        assert any(c["name"] == "breast-cls" and c["hidden_size"] == 16 for c in clfs)
        # agent-mcp T6: the classifier of the job, and the training digest
        made = next(c for c in clfs if c["name"] == "breast-cls")
        assert cur["classifier_id"] == made["id"]
        assert any(j["classifier_id"] == made["id"] for j in client.get("/api/training").json()["jobs"])
        agent = client.get(f"/api/training/{cls_jid}/agent")
        assert agent.status_code == 200, agent.text
        tdig = agent.json()
        assert tdig["schema"] == "singlomers.agent_training.v1" and tdig["classifier_id"] == made["id"]
        assert tdig["eval_summary"]["accuracy"] >= 0.9
        assert len(agent.content) <= 8192
        assert client.get("/api/training/99999/agent").status_code == 404

        # Upload a valid .skops classifier and verify untrusted/corrupt rejection.
        pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(emb, ["a", "b"] * 40)
        buf = io.BytesIO()
        sio.dump(pipe, buf)
        up_cls = client.put("/api/classifiers?name=uploaded-cls", content=buf.getvalue(), headers=H)
        assert up_cls.status_code == 201, up_cls.text
        assert up_cls.json()["hidden_size"] == 16
        assert client.put("/api/classifiers?name=bad", content=b"not-a-skops-zip", headers=H).status_code == 400


def _labeled_cohort(
    app, tmp_path: Path, slides: int, *, unlabeled: int = 0, cells: int = 60, prefix: str = "cohort"
) -> int:
    """A done embedding batch (with_centre_cells false) of `slides` labeled slides and `unlabeled` slides.

    Cell i of a slide has the type i % 3; slide 0 also has 4 cells of the class "rare".
    """
    from singlomers_web.samples import store_sample_file
    from tests.conftest import make_h5ad

    settings, store = app.state.settings, app.state.store
    centres = np.random.default_rng(0).normal(0, 3, (4, 12))
    sample_ids = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for slide in range(slides + unlabeled):
        path = make_h5ad(tmp_path / f"{prefix}{slide}.h5ad", cells=cells, seed=slide)
        adata = anndata.read_h5ad(path)
        labels = [f"type_{i % 3}" for i in range(cells)]
        if slide == 0:
            labels[:4] = ["rare"] * 4
        if slide < slides:
            adata.obs["label"] = labels
        adata.write_h5ad(path)
        store_sample_file(settings, store, f"{prefix}{slide}", path, f"{prefix}{slide}.h5ad", "h5ad")
        sample_ids.append(f"{prefix}{slide}")
    member = {"input": {}, "arguments": {"with_centre_cells": "false"}, "sanity_report": {}}
    batch = {
        "name": "cohort",
        "model": "cifm-v2-100m-data-v1-23m",
        "task": "embedding",
        "arguments": {"with_centre_cells": "false"},
        "input_policy": {},
    }
    batch_id = store.create_batch(batch, [{**member, "sample_id": sid} for sid in sample_ids])
    store.run("UPDATE runs SET state = 'done' WHERE batch_id = ?", batch_id)
    store.run("UPDATE batches SET state = 'done' WHERE id = ?", batch_id)
    runs = store.all("SELECT id FROM runs WHERE batch_id = ? ORDER BY batch_order", batch_id)
    for slide, run in enumerate(runs):
        kinds = np.arange(cells) % 3
        if slide == 0:
            kinds[:4] = 3
        rng = np.random.default_rng(100 + slide)
        output = centres[kinds] + rng.normal(0, 0.3, 12) + rng.normal(0, 0.5, (cells, 12))
        folder = settings.data_dir / "runs" / str(run["id"])
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "output.npy", output.astype(np.float32))
    return batch_id


async def _wait_job(api: httpx.AsyncClient, job_id: int) -> dict:
    for _ in range(600):
        job = (await api.get(f"/api/training/{job_id}")).json()
        if job["state"] in ("done", "failed"):
            return job
        await asyncio.sleep(0.05)
    raise AssertionError(job)


def _fit_body(batch_id: int, name: str = "cohort-cls") -> dict:
    return {
        "name": name,
        "recipe": "classifier-fit",
        "base_model": "cifm-v2-100m-data-v1-23m",  # create_job() requires it before it reads the batch
        "hyperparams": {"embedding_batch_id": batch_id, "label_key": "label"},
    }


async def test_t14_cpu_classifier_fit_from_an_embedding_batch(tmp_path: Path, monkeypatch) -> None:
    """T14: slide-grouped validation on memory maps, the fallback, a 100 % refit, and max_cpu_fit_cells."""
    loads: list[str | None] = []
    original = np.load

    def spy(path, *args, **kwargs):
        if str(path).endswith("output.npy"):
            loads.append(kwargs.get("mmap_mode"))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", spy)
    app = create_app(Settings(data_dir=tmp_path / "data", max_cpu_fit_cells=400))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            batch_id = _labeled_cohort(app, tmp_path, 4, unlabeled=1)
            # The fit waits for the derive gate as a bulk waiter: the job stays queued.
            release = asyncio.Event()

            async def hold() -> None:
                async with app.state.queue.derive_gate.slot("run"):
                    await release.wait()

            holder = asyncio.create_task(hold())
            await asyncio.sleep(0)
            created = await api.post("/api/training", json=_fit_body(batch_id), headers=H)
            assert created.status_code == 201, created.text
            job_id = created.json()["id"]
            assert created.json()["base_model"] == "cifm-v2-100m-data-v1-23m"
            await asyncio.sleep(0.2)
            assert (await api.get(f"/api/training/{job_id}")).json()["state"] == "queued"
            release.set()
            await holder
            job = await _wait_job(api, job_id)
            assert job["state"] == "done", job.get("error")
            metrics = job["metrics"]
            assert metrics["val_split_mode"] == "slide_grouped"
            assert metrics["embedding_batch_id"] == batch_id
            assert metrics["skipped_samples"] == ["cohort4.h5ad"]
            assert [s["sample_id"] for s in metrics["per_sample_val"]] == [f"cohort{i}" for i in range(4)]
            assert all({"sample_name", "cells", "accuracy", "macro_f1"} <= set(s) for s in metrics["per_sample_val"])
            assert metrics["single_slide_classes"] == ["rare"]
            assert metrics["accuracy"] > 0.8 and metrics["macro_f1"] > 0.8
            assert sum(map(sum, metrics["confusion_matrix"])) == 240  # out of fold: each labeled cell 1 time
            assert loads and set(loads) == {"r"}  # the outputs are read through memory maps
            classifier = next(
                c for c in (await api.get("/api/classifiers")).json()["classifiers"] if c["name"] == "cohort-cls"
            )
            assert classifier["classes"] == ["rare", "type_0", "type_1", "type_2"]  # the refit has each class
            assert classifier["hidden_size"] == 12 and job["classifier_id"] == classifier["id"]
            assert job["sample_ids"] == [f"cohort{i}" for i in range(5)]

            # 2 labeled slides: the cell-stratified fallback.
            small = _labeled_cohort(app, tmp_path / "small", 2, prefix="small")
            job = await _wait_job(
                api, (await api.post("/api/training", json=_fit_body(small, "two"), headers=H)).json()["id"]
            )
            assert job["state"] == "done", job.get("error")
            assert job["metrics"]["val_split_mode"] == "cell_stratified"
            assert "per_sample_val" not in job["metrics"]

            # More cells than max_cpu_fit_cells (400), a batch that is not done, and with_centre_cells true: 400.
            large = _labeled_cohort(app, tmp_path / "large", 7, prefix="large")
            refused = await api.post("/api/training", json=_fit_body(large, "large"), headers=H)
            assert refused.status_code == 400 and "at most 400" in refused.json()["error"]
            app.state.store.run("UPDATE batches SET state = 'failed' WHERE id = ?", small)
            assert (await api.post("/api/training", json=_fit_body(small, "x"), headers=H)).status_code == 400
            app.state.store.run(
                "UPDATE batches SET state = 'done', arguments = '{\"with_centre_cells\": \"true\"}' WHERE id = ?", small
            )
            assert (await api.post("/api/training", json=_fit_body(small, "y"), headers=H)).status_code == 400
            no_label = {**_fit_body(batch_id, "z"), "hyperparams": {"embedding_batch_id": batch_id}}
            assert (await api.post("/api/training", json=no_label, headers=H)).status_code == 400
