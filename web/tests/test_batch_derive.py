"""Cohort derivation of a batch: joint embedding, cohort classification and cohort simulation (T8-T11, T30)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from scipy.sparse.csgraph import connected_components

from singlomers_web import batch_derive
from singlomers_web.batch_derive import (
    TILE_PITCH,
    batch_clusters_again,
    batch_column,
    batch_members,
    compare_batch_classification_obs,
    derive_batch,
    gene_leaderboard,
    nearest_landmarks,
)
from singlomers_web.derive import derive
from singlomers_web.samples import store_sample_file
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from tests.conftest import make_h5ad

INPUT = {"coordinates_key": "spatial", "gene_key": "index", "sample_key": None, "normalize": False}


@pytest.fixture
def cohort(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    store = Store(data / "web.db")
    yield tmp_path, data, store
    store.close()


def add_sample(
    settings: Settings, store: Store, tmp_path: Path, name: str, *, drop_obs: str | None = None, **kw
) -> str:
    path = make_h5ad(tmp_path / f"{name}.h5ad", **kw)
    if drop_obs:
        adata = anndata.read_h5ad(path)
        del adata.obs[drop_obs]
        adata.write_h5ad(path)
    store_sample_file(settings, store, name, path, f"{name}.h5ad", "h5ad")
    return name


def make_batch(store: Store, task: str, sample_ids: list[str], arguments: dict | None = None) -> tuple[int, list[dict]]:
    batch = {"name": "cohort", "model": "m", "task": task, "arguments": arguments or {}, "input_policy": {}}
    members = [
        {"sample_id": sid, "input": INPUT, "arguments": arguments or {}, "sanity_report": {"passed": True}}
        for sid in sample_ids
    ]
    batch_id = store.create_batch(batch, members)
    store.run("UPDATE runs SET state = 'done' WHERE batch_id = ?", batch_id)
    store.cas_batch(batch_id, "queued", "deriving")
    return batch_id, store.all("SELECT * FROM runs WHERE batch_id = ? ORDER BY batch_order", batch_id)


def run_dir(data: Path, run: dict) -> Path:
    folder = data / "runs" / str(run["id"])
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def embedding_output(cells: int, slide: int, width: int = 16, spread: float = 40.0) -> np.ndarray:
    """3 cell types (cell i has type i % 3, as make_h5ad), a small offset of each slide, and noise."""
    centres = np.random.default_rng(0).normal(0, spread, (3, width))
    rng = np.random.default_rng(10 + slide)
    kinds = np.arange(cells) % 3
    return (centres[kinds] + rng.normal(0, 0.5, width) + rng.normal(0, 1, (cells, width))).astype(np.float32)


def embedding_batch(cohort, sizes: list[int], **settings_kw) -> tuple[Settings, Store, int, list[dict]]:
    tmp_path, data, store = cohort
    settings = Settings(data_dir=data, **settings_kw)
    ids = [add_sample(settings, store, tmp_path, f"s{i}", cells=n, seed=i) for i, n in enumerate(sizes)]
    batch_id, runs = make_batch(store, "embedding", ids)
    for slide, run in enumerate(runs):
        np.save(run_dir(data, run) / "output.npy", embedding_output(sizes[slide], slide))
        derive(settings, store, run["id"])
    return settings, store, batch_id, runs


def test_joint_embedding_tiles_clusters_and_mixing(cohort) -> None:
    """T8: joint PCA, 15-NN, UMAP with the PC1-PC2 init on a disconnected graph and no warning, Leiden, tiles."""
    settings, store, batch_id, runs = embedding_batch(cohort, [60, 45, 30])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        derive_batch(settings, store, batch_id)
    assert not [w for w in caught if "connected" in str(w.message) or "spectral" in str(w.message)]
    folder = settings.data_dir / "batches" / str(batch_id)
    view = json.loads((folder / "view.json").read_text())
    assert (view["task"], view["cells"], view["num_samples"]) == ("embedding", 135, 3)
    assert view["layouts"] == ["tissue", "umap", "pca"]
    graph = scipy.sparse.load_npz(folder / "graph.npz")
    assert connected_components(graph, directed=False)[0] > 1  # the 3 types are islands: the PC1-PC2 init ran
    assert view["clusters"]["count"] >= 3
    assert [s["offset"] for s in view["samples"]] == [0, 60, 105]
    assert [s["tile"] for s in view["samples"]] == [[0, 0], [0, 1], [1, 0]]
    x = np.fromfile(folder / "columns" / "x.bin", "<f4")
    y = np.fromfile(folder / "columns" / "y.bin", "<f4")
    assert x.size == y.size == 135
    for sample in view["samples"]:
        part = slice(sample["offset"], sample["offset"] + sample["cells"])
        row, col = sample["tile"]
        assert col * TILE_PITCH - 1e-5 <= x[part].min() and x[part].max() <= col * TILE_PITCH + 1 + 1e-5
        assert -row * TILE_PITCH - 1e-5 <= y[part].min() and y[part].max() <= -row * TILE_PITCH + 1 + 1e-5
    codes = np.fromfile(folder / "columns" / "sample.bin", "<u2")
    assert np.bincount(codes).tolist() == [60, 45, 30]
    counts = np.asarray(view["cluster_by_sample"])
    assert counts.shape == (view["clusters"]["count"], 3) and counts.sum(axis=0).tolist() == [60, 45, 30]
    assert all(0.0 <= v <= 1.0 for v in view["mixing_entropy"])
    assert max(view["mixing_entropy"]) > 0.8  # a cell type is on all 3 slides
    for name in ("umap_1", "umap_2", "pca_1", "pca_2", "cluster"):
        assert (folder / "columns" / f"{name}.bin").stat().st_size == 135 * (2 if name == "cluster" else 4)
    assert np.load(folder / "pca.npy").shape == (135, 16) and np.load(folder / "umap.npy").shape == (135, 2)
    assert "landmarks" not in view and not (folder / "nearest.npy").exists()
    names = [c["name"] for c in view["columns"]]
    assert names[:3] == ["x", "y", "sample"] and "obs:cell_type" in names and names[-1] == "cluster"
    assert not list(settings.data_dir.joinpath("batches").glob("*.stage-*"))

    # Leiden again on the stored graph, and a second derive swaps the directory in.
    part = batch_clusters_again(folder, 2.0)
    assert part["clusters"]["resolution"] == 2.0
    assert json.loads((folder / "view.json").read_text())["clusters"]["resolution"] == 2.0
    derive_batch(settings, store, batch_id)
    assert json.loads((folder / "view.json").read_text())["clusters"]["resolution"] == 1.0
    assert sorted(p.name for p in settings.data_dir.joinpath("batches").iterdir()) == [str(batch_id)]


def test_stratified_pca_and_the_landmark_path(cohort, monkeypatch) -> None:
    """T9: a stratified PCA fit above FIT_CELLS, and landmarks above max_batch_embedding_cells."""
    calls: list[tuple[list[int], int]] = []
    original = batch_derive.stratified_rows

    def spy(sizes, total, rng):
        calls.append((list(sizes), total))
        return original(sizes, total, rng)

    monkeypatch.setattr(batch_derive, "stratified_rows", spy)
    monkeypatch.setattr(batch_derive, "FIT_CELLS", 120)
    settings, store, batch_id, _ = embedding_batch(cohort, [240, 120, 60], max_batch_embedding_cells=210)
    derive_batch(settings, store, batch_id)
    assert calls == [([240, 120, 60], 120), ([240, 120, 60], 210)]
    rows = original([240, 120, 60], 120, np.random.default_rng(0))
    assert np.diff(rows).min() > 0 and [(rows < 240).sum(), ((rows >= 240) & (rows < 360)).sum()] == [69, 34]
    folder = settings.data_dir / "batches" / str(batch_id)
    view = json.loads((folder / "view.json").read_text())
    assert view["subsampled_from"] == 420 and view["landmarks"] == 210
    nearest = np.load(folder / "nearest.npy")
    assert nearest.shape == (420,) and nearest.dtype == np.int32 and nearest.max() < 210
    assert scipy.sparse.load_npz(folder / "graph.npz").shape == (210, 210)
    labels = np.fromfile(folder / "columns" / "cluster.bin", "<u2")
    assert labels.size == 420
    kinds = np.concatenate([np.arange(n) % 3 for n in (240, 120, 60)])
    for kind in range(3):  # each cell type maps to the clusters of its landmarks
        assert len(set(labels[kinds == kind].tolist()) & set(labels[kinds != kind].tolist())) == 0
    again = batch_clusters_again(folder, 1.0)
    assert np.asarray(again["cluster_by_sample"]).sum() == 420


def test_nearest_landmarks_finds_the_same_type() -> None:
    """T9: the landmark itself for each landmark, and a landmark of the same type for >= 99 % of the cells."""
    rng = np.random.default_rng(3)
    kinds = rng.integers(0, 6, 3000)
    centres = rng.normal(0, 6, (6, 50))
    points = (centres[kinds] + rng.normal(0, 1, (3000, 50))).astype(np.float32)
    rows = np.sort(rng.choice(3000, 600, replace=False))
    nearest = nearest_landmarks(points[rows], points)
    assert nearest.dtype == np.int32 and nearest.shape == (3000,)
    assert (nearest[rows] == np.arange(600)).all()
    others = np.setdiff1d(np.arange(3000), rows)
    assert (kinds[rows][nearest[others]] == kinds[others]).mean() >= 0.99


def write_classification(data: Path, run: dict, cells: int, seed: int) -> None:
    """Scores whose top class is the cell type of make_h5ad for 5 of 6 cells."""
    rng = np.random.default_rng(seed)
    scores = rng.random((cells, 3)) * 0.2
    truth = np.arange(cells) % 3
    pick = np.where(np.arange(cells) % 6 == 5, (truth + 1) % 3, truth)
    scores[np.arange(cells), pick] += 1.0
    np.savez(run_dir(data, run) / "output.npz", scores=scores, labels=np.array(["type_0", "type_1", "type_2"]))


def test_cohort_classification_and_compare(cohort) -> None:
    """T10: the class shares of each sample, the tiled columns, and the pooled compare with a skipped slide."""
    tmp_path, data, store = cohort
    settings = Settings(data_dir=data)
    ids = [
        add_sample(settings, store, tmp_path, "a", cells=30, seed=1),
        add_sample(settings, store, tmp_path, "b", cells=24, seed=2),
        add_sample(settings, store, tmp_path, "c", cells=18, seed=3, drop_obs="cell_type"),
    ]
    batch_id, runs = make_batch(store, "classification", ids)
    for run, cells in zip(runs, (30, 24, 18), strict=True):
        write_classification(data, run, cells, run["id"])
        derive(settings, store, run["id"])
    derive_batch(settings, store, batch_id)
    folder = data / "batches" / str(batch_id)
    view = json.loads((folder / "view.json").read_text())
    per_sample = view["classification"]["per_sample"]
    assert [s["cells"] for s in per_sample] == [30, 24, 18] and [s["offset"] for s in per_sample] == [0, 30, 54]
    for sample in per_sample:
        assert sum(sample["counts"]) == sample["cells"] and abs(sum(sample["shares"]) - 1) < 1e-3
    assert view["classification"]["labels"] == ["type_0", "type_1", "type_2"]
    assert {c["name"]: c["samples_with_column"] for c in view["obs_candidates"]} == {"cell_type": 2, "tissue": 3}
    pred = np.fromfile(folder / "columns" / "pred_class.bin", "<u2")
    member_pred = [np.fromfile(data / "runs" / str(r["id"]) / "columns" / "pred_class.bin", "<u2") for r in runs]
    np.testing.assert_array_equal(pred, np.concatenate(member_pred))
    assert all((folder / "columns" / f"prob_{k}.bin").stat().st_size == 72 * 4 for k in range(3))
    assert [c["name"] for c in view["columns"]][-4:] == ["margin", "prob:0", "prob:1", "prob:2"]

    members = batch_members(store, batch_id)
    report = compare_batch_classification_obs(settings, batch_id, members, "cell_type")
    assert report["evaluated_samples"] == 2 and report["skipped_samples"] == ["c.h5ad"]
    assert report["cells"] == 54 and sum(map(sum, report["matrix"])) == 54
    assert [s["sample_id"] for s in report["per_sample"]] == ["a", "b"]
    assert all(0.7 < s["accuracy"] < 0.9 and 0 < s["macro_f1"] <= 1 for s in report["per_sample"])
    with pytest.raises(KeyError):
        compare_batch_classification_obs(settings, batch_id, members, "nope")

    # The obs column of a slide that lacks it reads as the category "" in the batch.
    column = next(c for c in view["columns"] if c["name"] == "obs:cell_type")
    codes = np.frombuffer(batch_column(settings, batch_id, members, "obs:cell_type"), "<u2")
    names = [column["categories"][c] for c in codes]
    assert names[:3] == ["type_0", "type_1", "type_2"] and set(names[54:]) == {""}
    score = np.frombuffer(batch_column(settings, batch_id, members, "obs:score"), "<f4")
    assert score.size == 72 and np.isfinite(score).all()
    assert len(batch_column(settings, batch_id, members, "confidence")) == 72 * 4
    for bad in ("obs:nope", "gene:nope", "nope", "../view"):
        with pytest.raises(KeyError):
            batch_column(settings, batch_id, members, bad)


def write_simulation(data: Path, run: dict, settings: Settings, steps: int = 2) -> None:
    """2 steps: step 1 is near the measured values, and step 2 nearer."""
    sample = data / "samples" / run["sample_id"] / "sample.h5ad"
    measured = anndata.read_h5ad(sample)
    x = measured.X.toarray()
    rng = np.random.default_rng(run["id"])
    layers = {f"step_{k}": scipy.sparse.csr_matrix(x + rng.normal(0, 1.0 / k, x.shape)) for k in range(1, steps + 1)}
    out = anndata.AnnData(X=layers[f"step_{steps}"], var=pd.DataFrame(index=measured.var_names), layers=layers)
    out.write_h5ad(run_dir(data, run) / "output.h5ad")


def test_cohort_simulation_over_two_gene_panels(cohort) -> None:
    """T11 and T30: the last step across a 313-gene and a 500-gene panel, the clamps of each member, and NaN genes."""
    tmp_path, data, store = cohort
    settings = Settings(data_dir=data)
    ids = [
        add_sample(settings, store, tmp_path, "p313", cells=40, genes=313, seed=1),
        add_sample(settings, store, tmp_path, "p500", cells=30, genes=500, seed=2),
    ]
    arguments = {"radius": "400.0", "num_steps": "2", "clamps": "ENSG00000000001:NKD"}
    batch_id, runs = make_batch(store, "simulation", ids, arguments)
    for run in runs:
        write_simulation(data, run, settings)
        derive(settings, store, run["id"])
    derive_batch(settings, store, batch_id)
    folder = data / "batches" / str(batch_id)
    view = json.loads((folder / "view.json").read_text())
    members_views = [json.loads((data / "runs" / str(r["id"]) / "view.json").read_text()) for r in runs]
    assert view["num_steps"] == 2
    last = [v["steps"][1]["scores"]["model"]["gene_r"] for v in members_views]
    assert [p["model_gene_r"] for p in view["per_sample"]] == last
    assert [c["clamps"][0]["id"] for c in view["clamps"]] == ["ENSG00000000001", "ENSG00000000001"]
    assert view["summary"]["total_scored_cells"] == sum(p["scored_cells"] for p in view["per_sample"])
    assert view["summary"]["median_model_gene_r"] is not None

    board = {row["id"]: row for row in view["gene_leaderboard"]}
    assert len(board) == 500
    shared, only = board["ENSG00000000005"], board["ENSG00000000400"]
    assert shared["samples_present"] == 2 and only["samples_present"] == 1
    assert set(shared["per_sample_model_r"]) == {str(r["id"]) for r in runs}
    values = [v for v in shared["per_sample_model_r"].values() if v is not None]
    assert shared["median_model_r"] == pytest.approx(float(np.median(values)), abs=1e-4)
    assert shared["iqr_model_r"] is not None and only["iqr_model_r"] == 0.0
    medians = [row["median_model_r"] for row in view["gene_leaderboard"] if row["median_model_r"] is not None]
    assert medians == sorted(medians, reverse=True)
    step_one = gene_leaderboard(members_views, [r["id"] for r in runs], step=1)
    row = next(r for r in step_one if r["id"] == "ENSG00000000005")
    assert row["per_sample_model_r"][runs[0]["id"]] == members_views[0]["steps"][0]["gene_r"]["model"][5]
    with pytest.raises(KeyError):
        gene_leaderboard(members_views, [r["id"] for r in runs], step=3)

    # T30: the gene union lists samples_present, and a gene of 1 panel is NaN for the cells of the other slide.
    genes = {g["id"]: g["samples_present"] for g in view["genes"]}
    assert genes["ENSG00000000005"] == 2 and genes["ENSG00000000400"] == 1 and len(genes) == 500
    members = batch_members(store, batch_id)
    values = np.frombuffer(batch_column(settings, batch_id, members, "gene:ENSG00000000400"), "<f4")
    assert values.size == 70 and np.isnan(values[:40]).all() and np.isfinite(values[40:]).all()
    both = np.frombuffer(batch_column(settings, batch_id, members, "gene:ENSG00000000005"), "<f4")
    assert np.isfinite(both).all()


def test_derive_batch_errors(cohort) -> None:
    """A batch with no done member, or members with other num_steps, fails with RunFailed; no stage stays."""
    from singlomers_web.client import RunFailed

    tmp_path, data, store = cohort
    settings = Settings(data_dir=data)
    ids = [add_sample(settings, store, tmp_path, f"s{i}", cells=24, seed=i) for i in range(2)]
    batch_id, runs = make_batch(store, "embedding", ids)
    store.run("UPDATE runs SET state = 'failed' WHERE batch_id = ?", batch_id)
    with pytest.raises(RunFailed):
        derive_batch(settings, store, batch_id)
    store.run("UPDATE runs SET state = 'done' WHERE batch_id = ?", batch_id)
    np.save(run_dir(data, runs[0]) / "output.npy", embedding_output(24, 0))
    np.save(run_dir(data, runs[1]) / "output.npy", embedding_output(24, 1, width=8))
    for run in runs:
        derive(settings, store, run["id"])
    with pytest.raises(RunFailed, match="shape"):
        derive_batch(settings, store, batch_id)
    assert list((data / "batches").iterdir()) == []
