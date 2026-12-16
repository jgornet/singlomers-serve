"""Pre-flight checks of runs and training jobs, and the training fixes (T18, T19, T22, T31, T33-T35, T37)."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from unittest import mock

import anndata
import h5py
import httpx
import numpy as np
import pytest

from singlomers_web import samples as samples_module
from singlomers_web.app import create_app
from singlomers_web.client import RunFailed, parse_error_body
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from singlomers_web.training import TrainingError, TrainingManager, default_hyperparams
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake

H5AD = {"content-type": "application/x-hdf5"}
H = {"X-Singlomers-Web": "1"}
BASE = "cifm-v2-100m-data-v1-23m"  # a model with a bundled vocabulary
INPUT = {"coordinates_key": "spatial", "gene_key": "index"}


def run_form(sid: str, model: str = "cifm-test", **arguments) -> dict:
    return {"sample_id": sid, "model": model, "task": "embedding", "arguments": arguments, "input": INPUT}


def codes(body: dict) -> dict[str, str]:
    return {c["code"]: c["level"] for c in body["checks"]}


@pytest.fixture
def harness(tmp_path: Path):
    fake = make_fake(key="wk-key", aliases=("cifm-test",))
    settings = Settings(
        data_dir=tmp_path / "data", switchyard_url="https://switchyard.test", key="wk-key", request_timeout=30
    )
    app = create_app(settings, transport=httpx.ASGITransport(app=fake))
    return app, fake


async def upload(api: httpx.AsyncClient, path: Path) -> dict:
    response = await api.put(f"/api/samples?name={path.name}", content=path.read_bytes(), headers=H5AD)
    assert response.status_code == 200, response.text
    return response.json()


def subset_sample(path: Path) -> Path:
    """A CP10K log1p sample with half of its genes: the scale log1p_cp10k_subset."""
    full = anndata.read_h5ad(make_h5ad(path, cells=40, genes=40))
    full[:, :20].copy().write_h5ad(path)
    return path


async def test_run_check_blocks_raw_counts_and_allows_a_subset(harness, tmp_path: Path) -> None:
    """T34 and T18: the check reads no X, wakes no model, and the run route blocks the same sample."""
    app, fake = harness
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            raw = await upload(api, make_h5ad(tmp_path / "raw.h5ad", raw_counts=True, cells=30))
            started = time.monotonic()
            check = await api.post("/api/runs/check", json=run_form(raw["id"], min_cells_per_sample=1))
            elapsed = time.monotonic() - started
            assert check.status_code == 200, check.text
            body = check.json()
            assert body["passed"] is False
            item = next(c for c in body["checks"] if c["code"] == "normalization_scale")
            assert (item["level"], item["action"]) == ("error", "run_qc")
            assert codes(body)["gene_vocab_unknown"] == "warning"  # cifm-test has no known vocabulary
            assert elapsed < 0.5
            blocked = await api.post("/api/runs", json=run_form(raw["id"], min_cells_per_sample=1))
            assert blocked.status_code == 400
            assert "normalization_scale" in codes(blocked.json())

            subset = await upload(api, subset_sample(tmp_path / "subset.h5ad"))
            assert subset["summary"]["detected_scale"] == "log1p_cp10k_subset"
            ok = await api.post("/api/runs/check", json=run_form(subset["id"], min_cells_per_sample=1))
            assert ok.json()["passed"] is True
            assert codes(ok.json())["normalization_scale"] == "warning"
            created = await api.post("/api/runs", json=run_form(subset["id"], min_cells_per_sample=1))
            assert created.status_code == 201, created.text
            assert created.json()["sanity_report"]["passed"] is True
            for request in fake.state.requests:  # no check reached the model; only the run did
                assert request["path"].endswith("/v1/tissue/embedding")


async def test_known_vocabulary_and_cross_model_provenance(harness, tmp_path: Path) -> None:
    """T18: a bundled vocabulary is known, and a sample normalized for another model gets a warning."""
    app, _ = harness
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            sample = await upload(api, make_h5ad(tmp_path / "s.h5ad", raw_counts=True, cells=30))
            body = {"preset": "minimal", "target_model": "cifm-v2-100m-data-v1-23m-finetuned-ibd"}
            response = await api.post(f"/api/samples/{sample['id']}/preprocess", json=body)
            assert response.status_code == 400  # the 8 genes of the fixture are not in the IBD vocabulary
            derived = (await api.post(f"/api/samples/{sample['id']}/preprocess", json={"preset": "minimal"})).json()
            check = await api.post("/api/runs/check", json=run_form(derived["id"], BASE, min_cells_per_sample=1))
            found = codes(check.json())
            assert found["gene_vocab_mismatch_provenance"] == "warning"  # normalized with no model
            # 2 of the 8 fixture IDs, ENSG00000000003 and ENSG00000000005, are genes of the model
            assert found["gene_vocab_low"] == "warning"
            assert "gene_vocab_unknown" not in found


async def test_old_sample_row_is_scanned_one_time(harness, tmp_path: Path) -> None:
    """T31."""
    app, _ = harness
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            sample = await upload(api, make_h5ad(tmp_path / "s.h5ad", cells=30))
            store: Store = app.state.store
            old = {k: v for k, v in sample["summary"].items() if k not in ("stats", "detected_scale", "raw_layers")}
            old["checks"] = [{"check": "gene_ids", "level": "warning", "message": "old"}]
            store.run("UPDATE samples SET summary = ? WHERE id = ?", json.dumps(old), sample["id"])
            listed = (await api.get("/api/samples")).json()
            assert listed[0]["summary"]["checks"][0]["code"] == "gene_ids"
            with mock.patch.object(samples_module, "scan_summary", wraps=samples_module.scan_summary) as scan:
                for _ in range(2):
                    check = await api.post("/api/runs/check", json=run_form(sample["id"], min_cells_per_sample=1))
                    assert check.status_code == 200
                assert scan.call_count == 1
            row = store.one("SELECT summary FROM samples WHERE id = ?", sample["id"])
            assert "stats" in json.loads(row["summary"])


async def test_endpoint_checks_reach_the_run(harness, tmp_path: Path) -> None:
    """T35: a 422 of the server with 3 checks and a long body gives a failed run with the 3 checks."""
    app, fake = harness
    checks = [{"code": f"c{i}", "level": "error", "message": "x" * 300} for i in range(3)]
    fake.state.fail_with = (422, {"error": "y" * 600, "checks": checks})
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            sample = await upload(api, make_h5ad(tmp_path / "s.h5ad", cells=30))
            run = (await api.post("/api/runs", json=run_form(sample["id"], min_cells_per_sample=1))).json()
            for _ in range(200):
                current = (await api.get(f"/api/runs/{run['id']}")).json()
                if current["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert current["state"] == "failed"
            assert current["status"] == 422
            assert [c["code"] for c in current["sanity_report"]["checks"]] == ["c0", "c1", "c2"]


def test_parse_error_body() -> None:
    message, checks = parse_error_body(json.dumps({"error": "bad", "checks": [{"code": "a"}]}).encode())
    assert (message, checks) == ("bad", [{"code": "a"}])
    assert parse_error_body(b"plain text") == ("plain text", None)
    assert parse_error_body(b'{"detail": 1}')[1] is None
    error = RunFailed(422, "m", [{"code": "a"}])
    assert error.checks == [{"code": "a"}]


class _Objects:
    def __init__(self, root: Path):
        self.root = root
        self.put_keys: list[str] = []

    def uri_for(self, key: str) -> str:
        return f"s3://bkt/{key}"

    def put(self, path: Path, key: str) -> None:
        self.put_keys.append(key)
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)


def make_manager(tmp_path: Path, **settings) -> tuple[TrainingManager, Store, Settings]:
    data = tmp_path / "data"
    data.mkdir()
    settings = Settings(data_dir=data, **settings)
    store = Store(data / "web.db")
    manager = TrainingManager(settings, store, client=mock.MagicMock(), objects=_Objects(tmp_path / "s3"))
    return manager, store, settings


def store_sample(settings: Settings, store: Store, path: Path, sample_id: str = "s1") -> str:
    from singlomers_web.samples import store_sample_file

    store_sample_file(settings, store, sample_id, path, path.name, "h5ad")
    return sample_id


async def test_upload_inputs_uses_request_body_for_both_recipes(tmp_path: Path) -> None:
    """T19: 6 arguments for fine-tune and classifier-fit, and the label column for classifier-fit."""
    manager, store, settings = make_manager(tmp_path)
    path = make_h5ad(tmp_path / "s.h5ad", cells=30)
    adata = anndata.read_h5ad(path)
    adata.obs["label"] = ["a", "b", "c"] * 10
    adata.write_h5ad(path)
    sid = store_sample(settings, store, path)
    for recipe, expect_label in (("fine-tune", False), ("classifier-fit", True)):
        job = {
            "id": 1,
            "dataset_id": None,
            "recipe": recipe,
            "sample_ids": json.dumps([sid]),
            "hyperparams": json.dumps({"label_key": "label"}),
            "s3_prefix": f"training/{recipe}",
        }
        uris = await manager._upload_inputs(job)
        assert uris == [f"s3://bkt/training/{recipe}/inputs/{sid}.h5ad"]
        body = anndata.read_h5ad(tmp_path / "s3" / f"training/{recipe}/inputs/{sid}.h5ad")
        assert ("label" in body.obs.columns) is expect_label
        assert list(body.obsm.keys()) == ["spatial"]


def write_cache(directory: Path, gene_ids: list[str], scale: str = "log1p_cp10k") -> None:
    directory.mkdir(parents=True)
    (directory / "data.lmdb").mkdir()
    for name in ("indices.npy", "indptr.npy"):
        np.save(directory / name, np.zeros(1, dtype=np.int64))
    np.save(directory / "shape.npy", np.array([10, len(gene_ids)]))
    for name in ("coordinates.pt", "sample_batch.pt", "gene_masks.pt", "gene_stds.pt", "edge_ptr.pt", "edge_dst.pt"):
        (directory / name).write_bytes(b"x")
    meta = {"sample_names": ["s0", "s1"], "gene_ids": gene_ids, "detected_scale": scale, "radius": 20.0}
    (directory / "tissue_graph.json").write_text(json.dumps(meta))


async def test_training_check_of_datasets_and_samples(tmp_path: Path) -> None:
    """T22 and T37: an NFS LMDB dataset is checked with its weights; als-pretrain has no vocabulary item."""
    from singlomers.data.vocabularies import resolve_known_vocabulary

    manager, store, settings = make_manager(tmp_path, datasets_nfs_dir=tmp_path / "nfs")
    genes = [entry[0] for entry in resolve_known_vocabulary(BASE)[:60]]
    write_cache(tmp_path / "nfs" / "als-v1" / "train", genes)
    store.upsert_dataset(
        id="als-v1",
        name="als",
        s3_uri="s3://bkt/d",
        nfs_path="/mnt/datasets/als-v1",
        has_manifest=1,
        has_weights=0,
        state="ready",
        created_at="2026-12-16T00:00:00+00:00",
    )
    assert default_hyperparams("als-finetune", {})["sampler_mode"] == "weighted"
    assert default_hyperparams("fine-tune", {})["sampler_mode"] == "shuffled"
    payload = {"recipe": "als-finetune", "base_model": BASE, "dataset_id": "als-v1"}
    report = await manager.check_preflight(payload)
    assert not report.passed
    assert [c.code for c in report.checks if c.level == "error"] == ["sample_weights"]
    (tmp_path / "nfs" / "als-v1" / "train_sample_weights.json").write_text(json.dumps({"s0": 1.0, "s1": 1.0}))
    report = await manager.check_preflight(payload)
    assert report.passed, report.checks
    assert report.stats["matched_genes"] == 60

    store.upsert_dataset(
        id="remote",
        name="r",
        s3_uri="s3://bkt/r",
        nfs_path="/mnt/datasets/remote",
        has_manifest=0,
        has_weights=0,
        state="ready",
        created_at="2026-12-16T00:00:00+00:00",
    )
    unseen = await manager.check_preflight({"recipe": "als-finetune", "base_model": BASE, "dataset_id": "remote"})
    assert unseen.passed
    assert [c.code for c in unseen.checks] == ["dataset_unchecked"]

    sid = store_sample(settings, store, make_h5ad(tmp_path / "s.h5ad", cells=30))
    pretrain = await manager.check_preflight(
        {"recipe": "als-pretrain", "sample_ids": [sid], "hyperparams": {"min_cells_per_sample": 10}}
    )
    found = {c.code for c in pretrain.checks}
    assert not found & {"gene_vocab_unknown", "gene_vocab_overlap", "gene_vocab_low"}
    assert pretrain.passed, pretrain.checks
    with pytest.raises(TrainingError):
        await manager.check_preflight({"recipe": "nope"})


def test_cpu_classifier_fit_labels_and_row_count(tmp_path: Path) -> None:
    """T33: empty and whitespace labels are dropped, and an embedding with fewer rows is HTTP 400."""
    manager, store, settings = make_manager(tmp_path, s3_bucket=None)
    path = make_h5ad(tmp_path / "s.h5ad", cells=40)
    adata = anndata.read_h5ad(path)
    adata.obs["label"] = (["a", "b", "", "  "] * 10)[:40]
    adata.write_h5ad(path)
    sid = store_sample(settings, store, path)

    def embedding_run(rows: int) -> int:
        rid = store.run(
            "INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at) VALUES (?,?,?,?,?,?,?)",
            sid,
            "cifm-test",
            "embedding",
            json.dumps({"with_centre_cells": "false"}),
            "{}",
            "done",
            "2026-12-16T00:00:00+00:00",
        )
        out = settings.data_dir / "runs" / str(rid)
        out.mkdir(parents=True)
        np.save(out / "output.npy", np.random.default_rng(0).normal(size=(rows, 4)).astype(np.float32))
        return rid

    def job(rid: int) -> int:
        return store.run(
            "INSERT INTO training_jobs (name, recipe, base_model, base_image, sample_ids, hyperparams, state, "
            "s3_prefix, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            "cls",
            "classifier-fit",
            "cifm-test",
            "img",
            json.dumps([sid]),
            json.dumps({"embedding_run_id": rid, "label_key": "label"}),
            "queued",
            "training/1",
            "2026-12-16T00:00:00+00:00",
        )

    with pytest.raises(TrainingError) as error:
        manager.fit_classifier_cpu(job(embedding_run(30)))
    assert error.value.status == 400
    assert "30 rows" in str(error.value)
    fitted = {}

    def capture(classifier, _buffer):
        fitted["classes"] = sorted(str(c) for c in classifier.classes_)
        raise RuntimeError("stop after the fit")

    with mock.patch("skops.io.dump", side_effect=capture), pytest.raises(RuntimeError, match="stop after the fit"):
        manager.fit_classifier_cpu(job(embedding_run(40)))
    assert fitted["classes"] == ["a", "b"]  # "" and "  " are not classes
    with h5py.File(settings.data_dir / "samples" / sid / "sample.h5ad", "r") as handle:
        assert "label" in handle["obs"]
