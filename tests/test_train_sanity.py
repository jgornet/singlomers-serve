"""The checks and the GPU classifier fit of singlomers-train (T20, T21 of designs/qc-and-normalization.org)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from singlomers_serve import train

from .test_train import _make_tiny_model_and_adata, _MemoryS3Store


def _classifier_args(model_dir: Path, tmp_path: Path, uri: str) -> list[str]:
    return [
        *("--recipe", "classifier-fit", "--base-model", str(model_dir), "--input-uris", uri),
        *("--output-prefix-uri", "s3://bkt/training/9", "--work-dir", str(tmp_path / "work")),
        *("--sample-key", "sample", "--gene-id-column", "gene_ids", "--radius", "40.0"),
        *("--min-cells-per-sample", "5", "--label-key", "cell_type", "--device", "cpu"),
    ]


def test_gpu_classifier_fit_embeds_the_whole_tissue_and_drops_empty_labels(tmp_path, monkeypatch):
    """T20: the embedding of a labelled cell sees its unlabelled neighbours, and "" or "  " is not a class."""
    import anndata

    from singlomers_serve.server import Server, _gene_ids

    mem = _MemoryS3Store().patch(monkeypatch)
    model_dir, adata_path, _ = _make_tiny_model_and_adata(tmp_path, num_genes=64)
    adata = anndata.read_h5ad(adata_path)
    labels = np.array(adata.obs["cell_type"].astype(object).to_numpy(), copy=True)
    labels[::3] = ""  # a third of the cells have no label
    labels[1::7] = "  "
    adata.obs["cell_type"] = labels
    adata.write_h5ad(adata_path)
    mem.objects["s3://bkt/in.h5ad"] = adata_path.read_bytes()

    captured = {}
    real_fit = train.fit_classifier_arrays

    def fit_and_capture(embeddings, labels, **kwargs):
        captured["e"], captured["y"] = embeddings, list(labels)
        return real_fit(embeddings, labels, **kwargs)

    with mock.patch.object(train, "fit_classifier_arrays", side_effect=fit_and_capture):
        train.main(_classifier_args(model_dir, tmp_path, "s3://bkt/in.h5ad"))

    valid = np.array([str(v).strip() != "" for v in labels])
    assert sorted(set(captured["y"])) == ["stroma", "tumour"]
    assert len(captured["y"]) == int(valid.sum())
    # The reference: the embedding of the whole tissue, then the rows of the labelled cells.
    server = Server.load(str(model_dir), ["embedding"], "cpu", model_id="base")
    full = server.pipelines["embedding"](
        anndata.read_h5ad(adata_path),
        num_workers=0,
        with_centre_cells=False,
        sample_key="sample",
        radius=40.0,
        min_cells_per_sample=5,
        gene_vocabulary=_gene_ids(adata, "gene_ids") if server.model.config.gene_vocabulary else None,
    )
    np.testing.assert_allclose(captured["e"], np.asarray(full)[valid], atol=1e-4)
    metrics = json.loads(mem.objects["s3://bkt/training/9/metrics.json"])
    assert sorted(metrics["classes"]) == ["stroma", "tumour"]


def test_classifier_fit_needs_two_classes(tmp_path, monkeypatch):
    import anndata

    mem = _MemoryS3Store().patch(monkeypatch)
    model_dir, adata_path, _ = _make_tiny_model_and_adata(tmp_path, num_genes=64)
    adata = anndata.read_h5ad(adata_path)
    adata.obs["cell_type"] = ["tumour"] * adata.n_obs
    adata.write_h5ad(adata_path)
    mem.objects["s3://bkt/in.h5ad"] = adata_path.read_bytes()
    with pytest.raises(ValueError, match="classifier_labels_valid"):
        train.main(_classifier_args(model_dir, tmp_path, "s3://bkt/in.h5ad"))


def test_vocabulary_lookup_and_overlap(tmp_path, monkeypatch):
    """T21: config.json gene_vocabulary is read, and an input with fewer than 50 matched genes fails fast."""
    mem = _MemoryS3Store().patch(monkeypatch)
    model_dir, adata_path, gene_ids = _make_tiny_model_and_adata(tmp_path, num_genes=64)
    config = json.loads((model_dir / "config.json").read_text())
    vocabulary = config.pop("gene_ids", None) or config["gene_vocabulary"]
    config["gene_vocabulary"] = [[g] if isinstance(g, str) else g for g in vocabulary]  # the key of a CIFM config
    (model_dir / "config.json").write_text(json.dumps(config))
    assert train._flat_ids(config["gene_vocabulary"])[:2] == gene_ids[:2]
    import anndata

    adata = anndata.read_h5ad(adata_path)
    adata.var["gene_ids"] = [f"ENSG9{i:010d}" for i in range(adata.n_vars)]
    adata.write_h5ad(adata_path)
    mem.objects["s3://bkt/in.h5ad"] = adata_path.read_bytes()
    with pytest.raises(ValueError, match="gene_vocab_overlap"):
        train.main(
            [
                *("--recipe", "fine-tune", "--base-model", str(model_dir), "--input-uris", "s3://bkt/in.h5ad"),
                *("--output-prefix-uri", "s3://bkt/training/1", "--work-dir", str(tmp_path / "work")),
                *("--sample-key", "sample", "--gene-id-column", "gene_ids", "--min-cells-per-sample", "5"),
            ]
        )


def test_flax_argv_turns_the_trainer_checks_off():
    args = train.parse_train_args(
        ["--recipe", "fine-tune", "--output-prefix-uri", "s3://bkt/t/1", "--input-uris", "s3://bkt/a.h5ad"]
    )
    argv = train.build_flax_argv(args, Path("/m"), Path("/o"), [Path("/a.h5ad")])
    assert argv[argv.index("--sanity_mode") + 1] == "off"
