"""Unit tests T10-T14 for singlomers-train (Flax ALS, ad-hoc fine-tune, epoch checkpoints, evaluate_als, classifier-fit)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

from singlomers_serve import storage, train


class _MemoryS3Store:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def patch(self, monkeypatch):
        store = self

        class FakeSession:
            def __init__(self, settings):
                self.settings = settings
                self.client = object()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.client = None

            def read(self, uri: str) -> bytes:
                if uri not in store.objects:
                    raise KeyError(f"missing {uri}")
                return store.objects[uri]

            def write(self, uri: str, data: bytes, media_type: str) -> None:
                store.objects[uri] = bytes(data)

            def delete_prefix(self, uri: str) -> int:
                prefix = uri.rstrip("/") + "/"
                gone = [k for k in store.objects if k.startswith(prefix)]
                for k in gone:
                    del store.objects[k]
                return len(gone)

        monkeypatch.setattr(train, "S3Session", FakeSession)
        monkeypatch.setattr(storage, "S3Session", FakeSession)
        return store


def _make_tiny_model_and_adata(tmp_path: Path, *, num_genes: int = 64, raw_counts: bool = False):
    from singlomers import CIFMConfig, CIFMForMaskedCellModeling

    rng = np.random.default_rng(0)
    n_cells = 120
    gene_ids = [f"ENSG{i:06d}" for i in range(num_genes)]
    cfg = CIFMConfig(
        architecture="model_v2",
        num_genes=num_genes,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        gene_ids=gene_ids,
        use_edge_projection=True,
        edge_regularization_loss_weight=0.1,
    )
    model_dir = tmp_path / "base_model"
    CIFMForMaskedCellModeling(cfg).save_pretrained(model_dir)

    x = rng.exponential(scale=1.5, size=(n_cells, num_genes)).astype(np.float32)
    if raw_counts:
        x = np.round(np.expm1(x) * 3.0).astype(np.float32)
    else:  # sparse CP10K log1p: the scale and the zeros that the training checks of singlomers need
        x[rng.random(x.shape) < 0.4] = 0.0
        x[:, 0] = np.maximum(x[:, 0], 0.5)  # no empty cell
        linear = np.expm1(x.astype(np.float64))
        x = np.log1p(linear / linear.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)
    coords = rng.uniform(0, 100, size=(n_cells, 2)).astype(np.float32)
    if raw_counts:
        coords *= 10.0  # Visium pixel-scale coordinates
    samples = ["s0"] * 60 + ["s1"] * 60
    labels = ["tumour" if i % 2 == 0 else "stroma" for i in range(n_cells)]
    adata = anndata.AnnData(
        X=x,
        obs=pd.DataFrame({"sample": samples, "cell_type": labels}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame({"gene_ids": gene_ids}, index=[f"SYM{i}" for i in range(num_genes)]),
    )
    adata.obsm["spatial"] = coords
    adata_path = tmp_path / "tissue.h5ad"
    adata.write_h5ad(adata_path)
    return model_dir, adata_path, gene_ids


def test_t10_single_venv_imports_and_flax_finetune_cpu(tmp_path, monkeypatch):
    import flax
    import jax
    import torch

    assert tuple(int(p) for p in torch.__version__.split(".")[:2]) >= (2, 7)
    assert jax is not None and flax is not None

    mem = _MemoryS3Store().patch(monkeypatch)
    model_dir, adata_path, _ = _make_tiny_model_and_adata(tmp_path, num_genes=64)
    mem.objects["s3://bkt/training/1/inputs/sample.h5ad"] = adata_path.read_bytes()

    # Run Flax in-process without spawning external S3 hook subprocess (epoch sync tested in T12).
    real_build = train.build_flax_argv
    monkeypatch.setattr(
        train, "build_flax_argv", lambda args, b, o, li, post_epoch_cmd=None: real_build(args, b, o, li, None)
    )

    train.main(
        [
            "--recipe",
            "fine-tune",
            "--base-model",
            str(model_dir),
            "--input-uris",
            "s3://bkt/training/1/inputs/sample.h5ad",
            "--output-prefix-uri",
            "s3://bkt/training/1",
            "--work-dir",
            str(tmp_path / "work"),
            "--sample-key",
            "sample",
            "--gene-id-column",
            "gene_ids",
            "--radius",
            "40.0",
            "--min-cells-per-sample",
            "5",
            "--epochs",
            "2",
            "--steps-per-epoch",
            "2",
            "--batch-size",
            "4",
            "--grad-accum-steps",
            "2",
            "--precision",
            "fp32",
            "--preempt-mode",
            "criu",
        ]
    )
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert "s3://bkt/training/1/model/model.safetensors" in mem.objects
    assert "s3://bkt/training/1/model/config.json" in mem.objects
    metrics = json.loads(mem.objects["s3://bkt/training/1/metrics.json"])
    assert metrics["epochs_completed"] == 2
    assert len(metrics["model_sha256"]) == 64


def test_t11_raw_counts_gene_overlap_and_vram_guard(tmp_path):
    model_dir, adata_path, gene_ids = _make_tiny_model_and_adata(tmp_path, num_genes=64, raw_counts=True)

    # Fewer than 50 matched genes fails fast.
    with pytest.raises(ValueError, match="minimum 50"):
        train.validate_h5ad_gene_overlap([adata_path], gene_ids[:10], "gene_ids", min_genes=50)

    # Matching 64 genes succeeds.
    counts = train.validate_h5ad_gene_overlap([adata_path], gene_ids, "gene_ids", min_genes=50)
    assert counts["tissue.h5ad"] == 64

    # Parameter limit blocks >350M models unless allow_large=True.
    with pytest.raises(ValueError, match="single-GPU limit"):
        train.enforce_param_limit(model_dir, allow_large=False, max_params=100)
    assert train.enforce_param_limit(model_dir, allow_large=True, max_params=100) > 100


def test_t12_atomic_epoch_upload_pruning_and_resume(tmp_path, monkeypatch):
    mem = _MemoryS3Store().patch(monkeypatch)
    s3_cfg = storage.S3Settings()
    prefix = "s3://bkt/training/9"
    for ep in (1, 2, 3):
        latest = tmp_path / f"ep{ep}"
        latest.mkdir()
        (latest / "config.json").write_text('{"hidden_size": 32}')
        (latest / "model.safetensors").write_bytes(f"weights-{ep}".encode())
        (latest / "optimizer.safetensors").write_bytes(f"opt-{ep}".encode())
        (latest / "trainer_state.json").write_text(json.dumps({"epoch": ep - 1, "step": ep * 2}))
        train.upload_epoch_atomic(s3_cfg, prefix, ep, latest, {"epoch": ep, "status": "running"})

    # Epoch 1 pruned when epoch 3 uploaded; epochs 2 and 3 kept; latest.json points at epoch 3.
    assert f"{prefix}/checkpoints/epoch-1/model.safetensors" not in mem.objects
    assert f"{prefix}/checkpoints/epoch-2/model.safetensors" in mem.objects
    assert f"{prefix}/checkpoints/epoch-3/model.safetensors" in mem.objects
    ptr = json.loads(mem.objects[f"{prefix}/checkpoints/latest.json"])
    assert ptr["epoch"] == 3

    # Restore latest checkpoint into a clean directory.
    restored = tmp_path / "restored_latest"
    ep = train.restore_flax_latest_from_s3(f"{prefix}/checkpoints/latest.json", s3_cfg, restored)
    assert ep == 3
    assert (restored / "model.safetensors").read_bytes() == b"weights-3"
    assert (restored / "optimizer.safetensors").read_bytes() == b"opt-3"


def _write_cache_files(directory: Path, gene_ids: list[str]) -> None:
    """The files that check_lmdb_cache_inputs() reads, for a CP10K log1p cache of 2 samples."""
    directory.mkdir(parents=True)
    (directory / "data.lmdb").mkdir()
    for name in ("indices.npy", "indptr.npy"):
        np.save(directory / name, np.zeros(1, dtype=np.int64))
    np.save(directory / "shape.npy", np.array([10, len(gene_ids)]))
    for name in ("coordinates.pt", "sample_batch.pt", "gene_masks.pt", "gene_stds.pt", "edge_ptr.pt", "edge_dst.pt"):
        (directory / name).write_bytes(b"x")
    meta = {"sample_names": ["s0", "s1"], "gene_ids": gene_ids, "detected_scale": "log1p_cp10k", "radius": 20.0}
    (directory / "tissue_graph.json").write_text(json.dumps(meta))


def test_t13_als_eval_hook_attached_to_metrics(tmp_path, monkeypatch):
    mem = _MemoryS3Store().patch(monkeypatch)
    model_dir, adata_path, gene_ids = _make_tiny_model_and_adata(tmp_path, num_genes=64)
    ds_dir = tmp_path / "als_ds"
    ds_dir.mkdir()
    (ds_dir / "als_manifest.csv").write_text("donor_id,condition\nd1,als\n")
    _write_cache_files(ds_dir / "train", gene_ids)

    # Stub Flax training + evaluate_als subprocess to verify orchestration and metrics wiring.
    fake_out = tmp_path / "work" / "out"
    best = fake_out / "best_spearman"
    best.mkdir(parents=True)
    for f in ("config.json", "model.safetensors"):
        (best / f).write_bytes((model_dir / f).read_bytes())

    class _FakeMod:
        @staticmethod
        def main(argv):
            return {"epoch": 1, "best_loss": 0.3, "best_spearman": 0.65, "history": [{"epoch": 0}, {"epoch": 1}]}

    monkeypatch.setattr(
        "importlib.util.spec_from_file_location",
        lambda name, path: type("S", (), {"loader": type("L", (), {"exec_module": lambda self, m: None})()})(),
    )
    monkeypatch.setattr("importlib.util.module_from_spec", lambda spec: _FakeMod)
    monkeypatch.setattr(
        train,
        "run_als_eval_subprocess",
        lambda base, prom, ds, out, device=None: {
            "reconstruction": {"overall": {"base_spearman": 0.51, "trained_spearman": 0.65}}
        },
    )

    args = train.parse_train_args(
        [
            "--recipe",
            "als-finetune",
            "--base-model",
            str(model_dir),
            "--dataset-dir",
            str(ds_dir),
            "--output-prefix-uri",
            "s3://bkt/training/13",
            "--work-dir",
            str(tmp_path / "work"),
            "--run-als-eval",
            "--promote-checkpoint",
            "best_spearman",
        ]
    )
    metrics = train.run_flax_train(args, storage.S3Settings(), tmp_path / "work")
    assert metrics["promoted_checkpoint"] == "best_spearman"
    assert metrics["als_eval"]["reconstruction"]["overall"]["trained_spearman"] == 0.65
    saved = json.loads(mem.objects["s3://bkt/training/13/metrics.json"])
    assert "als_eval" in saved


def test_t14_classifier_fit_logreg_sgd_and_class_guard(tmp_path):
    rng = np.random.default_rng(7)
    emb = np.vstack([rng.normal(-2.0, 0.4, (40, 16)), rng.normal(2.0, 0.4, (40, 16))]).astype(np.float32)
    labels = ["tumour"] * 40 + ["stroma"] * 40

    clf_lr, m_lr = train.fit_classifier_arrays(emb, labels, algo="logreg", seed=0)
    assert m_lr["algo"] == "logreg"
    assert m_lr["accuracy"] >= 0.95
    assert m_lr["hidden_size"] == 16
    assert sorted(m_lr["classes"]) == ["stroma", "tumour"]
    assert len(m_lr["confusion_matrix"]) == 2
    assert clf_lr.predict_proba(emb[:2]).shape == (2, 2)

    clf_sgd, m_sgd = train.fit_classifier_arrays(emb, labels, algo="sgd", seed=0)
    assert m_sgd["algo"] == "sgd"
    assert clf_sgd.predict_proba(emb[:2]).shape == (2, 2)

    with pytest.raises(ValueError, match="at least 2 distinct classes"):
        train.fit_classifier_arrays(emb, ["only_one"] * 80)
