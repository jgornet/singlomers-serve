"""Embedding and simulation derivation, Leiden clustering, and view column I/O."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import shutil
import uuid
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse
from scipy.spatial import cKDTree

from singlomers_web.clamps import SYMBOL_COLUMNS, parse_clamps
from singlomers_web.client import RunFailed
from singlomers_web.samples import gene_slice, read_csc, sample_column, write_csc
from singlomers_web.settings import Settings
from singlomers_web.store import Store

SEED = 0
ROWS = 50_000
FIT_CELLS = 200_000


def write_column(folder: Path, name: str, values, dtype: str) -> None:
    """Write 1 value for each cell as little-endian bytes. The file replaces an older one in 1 step."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = folder / (name.replace(":", "_") + ".bin")  # the names of this package have no other special character
    temporary = target.with_suffix(".tmp")
    np.ascontiguousarray(values, dtype=dtype).tofile(temporary)
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value))
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def leiden(graph: scipy.sparse.csr_matrix, resolution: float) -> np.ndarray:
    """The Leiden clusters of a neighbour graph as uint16 codes, with the largest cluster as 0."""
    import scanpy as sc

    holder = anndata.AnnData(np.zeros((graph.shape[0], 1), dtype=np.float32))
    holder.obsp["connectivities"] = graph
    sc.tl.leiden(
        holder,
        resolution=resolution,
        flavor="igraph",
        n_iterations=2,
        directed=False,
        use="obsp.connectivities",
        rng=SEED,
    )
    labels = holder.obs["leiden"].astype(int).to_numpy()
    if labels.max() >= 65_535:
        raise RunFailed(None, "the resolution gives more than 65,535 clusters")
    order = np.argsort(-np.bincount(labels), kind="stable")  # the old label of each new label
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return rank[labels].astype("<u2")


def derive_embedding(folder: Path, cells: int, resolution: float = 1.0) -> dict:
    """Write the columns of an embedding into `folder/columns`. Return the part of view.json for them."""
    import scanpy as sc  # the import compiles nothing, and the first call compiles with numba
    from sklearn.decomposition import PCA

    output = np.load(folder / "output.npy", mmap_mode="r")
    if output.ndim != 2 or output.shape[0] != cells:
        raise RunFailed(None, f"the output has the shape {output.shape}, and the sample has {cells} cells")
    if cells < 3 or output.shape[1] < 2:
        raise RunFailed(None, "the views of an embedding need 3 cells or more and 2 values or more for each cell")
    for start in range(0, cells, ROWS):
        if not np.isfinite(output[start : start + ROWS]).all():
            raise RunFailed(None, "the output has a value that is not finite")
    rng = np.random.default_rng(SEED)
    fit = output if cells <= FIT_CELLS else output[np.sort(rng.choice(cells, FIT_CELLS, replace=False))]
    count = min(50, output.shape[1], cells - 1)
    pca = PCA(n_components=count, svd_solver="randomized", random_state=SEED).fit(np.asarray(fit, dtype=np.float32))
    components = np.concatenate(
        [pca.transform(np.asarray(output[start : start + ROWS], dtype=np.float32)) for start in range(0, cells, ROWS)]
    ).astype(np.float32)
    holder = anndata.AnnData(np.zeros((cells, 1), dtype=np.float32))
    holder.obsm["X_pca"] = components
    # scanpy 1.13: `use="obsm.X_pca"` (period-separated anndata accessor) and `rng` avoid FutureWarning.
    sc.pp.neighbors(holder, n_neighbors=min(15, cells - 1), use="obsm.X_pca", rng=SEED)
    sc.tl.umap(holder, rng=SEED)
    graph = holder.obsp["connectivities"].tocsr()
    scipy.sparse.save_npz(folder / "graph.npz", graph)
    np.save(folder / "pca.npy", components)  # the annotated download reads it
    np.save(folder / "pca_var.npy", np.asarray(pca.explained_variance_ratio_, dtype=np.float32))
    np.save(folder / "umap.npy", holder.obsm["X_umap"].astype(np.float32))
    columns = folder / "columns"
    write_column(columns, "umap_1", holder.obsm["X_umap"][:, 0], "<f4")
    write_column(columns, "umap_2", holder.obsm["X_umap"][:, 1], "<f4")
    write_column(columns, "pca_1", components[:, 0], "<f4")
    write_column(columns, "pca_2", components[:, 1], "<f4")
    labels = leiden(graph, resolution)
    write_column(columns, "cluster", labels, "<u2")
    n_clusters = int(labels.max()) + 1
    return {
        "layouts": ["tissue", "umap", "pca"],
        "clusters": {"method": "leiden", "flavor": "igraph", "resolution": resolution, "count": n_clusters},
        "columns": [
            {"name": name, "kind": "number", "dtype": "float32"} for name in ("umap_1", "umap_2", "pca_1", "pca_2")
        ]
        + [
            {
                "name": "cluster",
                "kind": "category",
                "dtype": "uint16",
                "categories": [str(i) for i in range(n_clusters)],
            }
        ],
    }


def write_digest_or_log(settings: Settings, store: Store, run_id: int) -> None:
    """Write agent.json. A fault does not fail the caller: the first read of the digest builds the file again."""
    from singlomers_web.agent_format import write_run_agent_digest

    try:
        write_run_agent_digest(settings, store, run_id)
    except Exception:
        logging.getLogger(__name__).exception("agent.json of run %s is not written", run_id)
        (settings.data_dir / "runs" / str(run_id) / "agent.json").unlink(missing_ok=True)  # no stale digest stays


def _write_digest_of_rows(data_dir: Path, run: dict, sample: dict, classifier: dict | None) -> None:
    from singlomers_web.agent_format import write_run_digest

    try:
        write_run_digest(data_dir, run, sample, classifier)
    except Exception:
        logging.getLogger(__name__).exception("agent.json of run %s is not written", run["id"])
        (data_dir / "runs" / str(run["id"]) / "agent.json").unlink(missing_ok=True)  # no stale digest stays


def recluster_run_from_paths(
    data_dir: Path, run: dict, sample: dict, classifier: dict | None, resolution: float
) -> dict:
    """clusters_again() with the rows of the caller in place of a Store. Return the cluster part of view.json."""
    clusters = clusters_again(data_dir / "runs" / str(run["id"]), resolution)
    _write_digest_of_rows(data_dir, run, sample, classifier)
    return clusters


def clusters_again(
    folder: Path,
    resolution: float,
    settings: Settings | None = None,
    store: Store | None = None,
    run_id: int | None = None,
) -> dict:
    """Compute the column `cluster` again from graph.npz, and refresh view.json and agent.json."""
    labels = leiden(scipy.sparse.load_npz(folder / "graph.npz"), resolution)
    write_column(folder / "columns", "cluster", labels, "<u2")
    view = json.loads((folder / "view.json").read_text())
    count = int(labels.max()) + 1
    view["clusters"] = {"method": "leiden", "flavor": "igraph", "resolution": resolution, "count": count}
    for column in view["columns"]:
        if column["name"] == "cluster":
            column["categories"] = [str(i) for i in range(count)]
    write_json(folder / "view.json", view)  # a write to a temporary file, then os.replace
    if settings is not None and store is not None and run_id is not None:
        write_digest_or_log(settings, store, run_id)
    return view["clusters"]


def gene_stats(x: scipy.sparse.csc_matrix, cluster: np.ndarray | None) -> np.ndarray:
    """The gene fields of the records that need the matrix, as 1 array of blocks. Each block has 1 value for each gene.

    The blocks are `mean` and `pct`, then `log2_fc`, `pct_in`, `pct_out` and `mean_log1p_in` of each cluster from 0. A
    cluster with no cell has NaN. The formulas are those of cluster_gene_columns() of agent_format.py.
    """
    cells, genes = x.shape
    detected = np.diff(x.indptr)
    head = [np.asarray(x.mean(axis=0), dtype=np.float64).ravel(), detected / max(1, cells)]
    if cluster is None:
        return np.concatenate(head).astype("<f4")
    count = int(cluster.max()) + 1
    member = scipy.sparse.csr_matrix((np.ones(cells), (cluster, np.arange(cells))), shape=(count, cells))
    n_in = np.bincount(cluster, minlength=count).astype(np.float64)[:, None]
    n_out = np.maximum(1, cells - n_in)
    out = np.empty((count, 4, genes), dtype="<f4")
    for start in range(0, genes, 1_000):  # a copy of the counts of all genes can have some GB
        part = slice(start, start + 1_000)
        block = x[:, part].astype(np.float64)
        counts, positive = block.copy(), block.copy()
        with np.errstate(over="ignore"):
            counts.data = np.minimum(np.expm1(counts.data), 1e6)
        positive.data = (positive.data > 0).astype(np.float64)
        lin_in, det_in, log_in = ((member @ m).toarray() for m in (counts, positive, block))
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_in, mean_out = lin_in / n_in, (np.asarray(counts.sum(axis=0)) - lin_in) / n_out
            out[:, 0, part] = np.log2((mean_in + 0.1) / (mean_out + 0.1))
            out[:, 1, part] = det_in / n_in
            out[:, 2, part] = (detected[part] - det_in) / n_out
            out[:, 3, part] = log_in / n_in
    out[n_in.ravel() == 0] = np.nan
    return np.concatenate([np.concatenate(head).astype("<f4"), out.ravel()])


def write_gene_stats(folder: Path, run: dict) -> None:
    """Write gene_stats.npy of an embedding or a classification, for the records of its genes."""
    if run["task"] == "simulation":  # gene_r.npy has its scores
        return
    labels = np.fromfile(folder / "columns" / "cluster.bin", dtype="<u2") if run["task"] == "embedding" else None
    np.save(folder / "gene_stats.npy", gene_stats(read_csc(run_x_csc(folder, run)), labels))


def dense(matrix, start: int, stop: int) -> np.ndarray:
    """Rows of a sparse or dense matrix as a dense float64 array."""
    block = matrix[start:stop]
    return np.asarray(block.toarray() if scipy.sparse.issparse(block) else block, dtype=np.float64)


def pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The Pearson r of each row of `a` with the same row of `b`. NaN for a row with no variance."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.divide((a * b).sum(axis=1), denominator, out=np.full(a.shape[0], np.nan), where=denominator > 0)


class Moments:
    """The sums for the Pearson r of each gene over the cells, added 1 block of cells at a time."""

    def __init__(self, genes: int):
        self.n = 0
        self.x, self.y, self.xx, self.yy, self.xy = (np.zeros(genes) for _ in range(5))

    def add(self, predicted: np.ndarray, measured: np.ndarray) -> None:
        self.n += predicted.shape[0]
        self.x += predicted.sum(axis=0)
        self.y += measured.sum(axis=0)
        self.xx += (predicted * predicted).sum(axis=0)
        self.yy += (measured * measured).sum(axis=0)
        self.xy += (predicted * measured).sum(axis=0)

    def r(self) -> np.ndarray:
        """The r of each gene. NaN for a gene with no variance, or with fewer than 2 cells."""
        if self.n < 2:
            return np.full(self.x.shape, np.nan)
        covariance = self.xy - self.x * self.y / self.n
        variance = (self.xx - self.x * self.x / self.n) * (self.yy - self.y * self.y / self.n)
        return np.divide(
            covariance,
            np.sqrt(np.maximum(variance, 0)),
            out=np.full(self.x.shape, np.nan),
            where=variance > 1e-12,
        )


def _step_layer_keys(output: anndata.AnnData) -> list[str]:
    """Sorted `step_1..step_N` layer names of a multi-step simulation output."""
    keys = [k for k in output.layers if isinstance(k, str) and re.fullmatch(r"step_\d+", k)]
    return sorted(keys, key=lambda k: int(k.split("_")[1]))


@dataclasses.dataclass
class DeriveInputs:
    ids: list[str]  # the gene IDs of the run, as selected by gene_key
    positions: np.ndarray  # (cells, 2 or 3) float32, as request_body() writes obsm["spatial"]
    csc: Path  # the X.csc directory of the gene columns
    measured: scipy.sparse.csr_matrix | None  # X, for a simulation only
    index_ids: list[str] | None = None  # original sample.var.index for superset request.h5ad outputs


def derive_inputs(settings: Settings, run: dict, sample: dict) -> DeriveInputs:
    """The inputs of the derive step. A run with normalize False reads sample.h5ad (open question 30).

    A legacy run with normalize True reads the normalized body that RunQueue._derive() wrote again.
    """
    opts = json.loads(run["input"])
    folder = settings.data_dir / "runs" / str(run["id"])
    sample_dir = settings.data_dir / "samples" / sample["id"]
    legacy = bool(opts.get("normalize", False))
    source = folder / "request.h5ad" if legacy else sample_dir / "sample.h5ad"
    gene_key, coords = ("index", "spatial") if legacy else (opts["gene_key"], opts["coordinates_key"])
    need_x = legacy or run["task"] == "simulation"
    with h5py.File(source, "r") as file:
        var = anndata.io.read_elem(file["var"])
        index_ids = [str(v) for v in var.index]
        ids = [str(v) for v in (var.index if gene_key == "index" else var[gene_key])]
        positions = np.asarray(file["obsm"][coords][:, :3], dtype=np.float32)
        x = scipy.sparse.csr_matrix(anndata.io.read_elem(file["X"]), dtype=np.float32) if need_x else None
    if legacy:
        csc = folder / "columns" / "X.csc"
        write_csc(csc, x)  # a legacy run keeps its own normalized copy
    else:
        csc = sample_x_csc(sample_dir)
    return DeriveInputs(ids, positions, csc, x if run["task"] == "simulation" else None, index_ids=index_ids)


def sample_x_csc(sample_dir: Path) -> Path:
    """The X.csc directory of a sample. A sample of before the cache gets it 1 time, with a rename."""
    csc = sample_dir / "columns" / "X.csc"
    if not (csc / "data.npy").is_file():
        temporary = sample_dir / "columns" / f"X.csc.{uuid.uuid4().hex}"
        with h5py.File(sample_dir / "sample.h5ad", "r") as file:
            write_csc(temporary, anndata.io.read_elem(file["X"]))
        try:
            temporary.rename(csc)
        except OSError:  # another derive renamed its copy first
            shutil.rmtree(temporary, ignore_errors=True)
    return csc


def run_x_csc(folder: Path, run: dict) -> Path:
    """The X.csc directory of the gene columns of a run: its own copy, else the copy of its sample (C23).

    A run of before this release, or a legacy normalized run, has its own copy. A run with normalize False reads
    `samples/{sample_id}/columns/X.csc`. `folder` is `data_dir/runs/{id}`.
    """
    own = folder / "columns" / "X.csc"
    return own if own.is_dir() else folder.parent.parent / "samples" / run["sample_id"] / "columns" / "X.csc"


def derive_simulation(
    folder: Path,
    inputs: DeriveInputs,
    radius: float,
    *,
    clamps: str | None = None,
    symbols: dict[str, str] | None = None,
) -> dict:
    """Write the columns of a 1-step or multi-step simulation into `folder/columns`. Return the part of view.json."""
    measured, ids = inputs.measured, inputs.ids
    positions = np.asarray(inputs.positions, dtype=np.float64)
    output = anndata.read_h5ad(folder / "output.h5ad", backed="r")
    try:
        cells, genes = measured.shape
        out_names = [str(value) for value in output.var_names]
        valid_names = out_names == ids or (inputs.index_ids is not None and out_names == inputs.index_ids)
        if output.n_obs != cells or not valid_names:
            raise RunFailed(
                None,
                f"the output has {output.n_obs} cells and {output.n_vars} genes, "
                f"and the request has {cells} and {genes}",
            )
        step_keys = _step_layer_keys(output)
        step_matrices = [output.layers[k] for k in step_keys] if step_keys else [output.X]
        num_steps = len(step_matrices)

        pairs = cKDTree(positions).query_pairs(radius, output_type="ndarray")
        rows = np.r_[pairs[:, 0], pairs[:, 1]] if pairs.size else np.empty(0, dtype=np.int64)
        columns = np.r_[pairs[:, 1], pairs[:, 0]] if pairs.size else np.empty(0, dtype=np.int64)
        graph = scipy.sparse.coo_matrix((np.ones(rows.size, np.float32), (rows, columns)), shape=(cells, cells)).tocsr()
        number = np.asarray(graph.sum(axis=1)).ravel()
        scored = number > 0  # a cell with no neighbour has nothing to be predicted from
        counts = measured.astype(np.float64)
        with np.errstate(over="ignore"):
            counts.data = np.expm1(counts.data)  # the baseline of demo_tasks.py: the mean of the counts

        baseline = Moments(genes)
        baseline_cell_r = np.full(cells, np.nan, np.float32)
        for start in range(0, cells, ROWS):
            stop = min(start + ROWS, cells)
            keep = scored[start:stop]
            if not keep.any():
                continue
            truth = dense(measured, start, stop)
            mean = np.log1p((graph[start:stop] @ counts).toarray() / np.maximum(number[start:stop], 1)[:, None])
            if np.isfinite(mean[keep]).all():  # raw counts in the body give values that are not finite
                baseline.add(mean[keep], truth[keep])
                baseline_cell_r[start:stop][keep] = pearson_rows(mean[keep], truth[keep])
        baseline_gene_r = baseline.r()
        gene_mean = np.asarray(measured.mean(axis=0)).ravel()

        def median(values: np.ndarray) -> float | None:
            return float(np.nanmedian(values)) if np.isfinite(values).any() else None

        baseline_scores = {"gene_r": median(baseline_gene_r), "cell_r": median(baseline_cell_r)}

        steps_info: list[dict] = []
        last_gene_r = np.full(genes, np.nan)
        last_cell_r = np.full(cells, np.nan, np.float32)

        for step_num, matrix in enumerate(step_matrices, start=1):
            model = Moments(genes)
            step_cell_r = np.full(cells, np.nan, np.float32)
            simulated_blocks = []
            for start in range(0, cells, ROWS):
                stop = min(start + ROWS, cells)
                keep = scored[start:stop]
                truth, predicted = dense(measured, start, stop), dense(matrix, start, stop)
                if not np.isfinite(predicted).all():
                    raise RunFailed(None, "the output has a value that is not finite")
                if keep.any():
                    model.add(predicted[keep], truth[keep])
                    step_cell_r[start:stop][keep] = pearson_rows(predicted[keep], truth[keep])
                simulated_blocks.append(scipy.sparse.csr_matrix(predicted.astype(np.float32)))

            csc_name = "sim.csc" if num_steps == 1 else f"sim_step_{step_num}.csc"
            write_csc(folder / "columns" / csc_name, scipy.sparse.vstack(simulated_blocks).tocsc())
            if num_steps == 1:
                write_column(folder / "columns", "cell_r", step_cell_r, "<f4")
            else:
                write_column(folder / "columns", f"cell_r_step_{step_num}", step_cell_r, "<f4")

            step_gene_r = model.r()
            last_gene_r = step_gene_r
            last_cell_r = step_cell_r
            steps_info.append(
                {
                    "step": step_num,
                    "scores": {
                        "cells": int(scored.sum()),
                        "model": {"gene_r": median(step_gene_r), "cell_r": median(step_cell_r)},
                        "baseline": baseline_scores,
                    },
                    "gene_r": {
                        "model": [None if np.isnan(v) else round(float(v), 4) for v in step_gene_r],
                    },
                }
            )
    finally:
        output.file.close()

    if num_steps > 1:
        write_column(folder / "columns", "cell_r", last_cell_r, "<f4")
    write_column(folder / "columns", "baseline_cell_r", baseline_cell_r, "<f4")
    write_column(folder / "columns", "neighbours", np.minimum(number, 65_535), "<u2")
    np.save(folder / "gene_r.npy", np.stack([last_gene_r, baseline_gene_r]).astype(np.float32))

    clamp_entries: list[dict] = []
    if clamps:
        for clamp in parse_clamps(clamps):
            clamp_entries.append(
                {
                    "id": clamp.gene,
                    "symbol": (symbols or {}).get(clamp.gene),
                    "value": clamp.value,
                    "token": clamp.token,
                }
            )

    return {
        "num_steps": num_steps,
        "steps": steps_info,
        "clamps": clamp_entries,
        "scores": steps_info[-1]["scores"],
        "columns": [
            {"name": "cell_r", "kind": "number", "dtype": "float32"},
            {"name": "neighbours", "kind": "number", "dtype": "uint16"},
        ],
        "gene_r": {
            "model": steps_info[-1]["gene_r"]["model"],
            "baseline": [None if np.isnan(v) else round(float(v), 4) for v in baseline_gene_r],
            "mean": [round(float(v), 4) for v in gene_mean],
        },
    }


def classification_output(path: Path) -> tuple[np.ndarray, list[str]]:
    """The scores (cells, classes) and the labels of output.npz.

    A body-form run with a baked classifier of an older release stored the inline JSON answer below the same name.
    """
    if not path.is_file():
        raise RunFailed(None, "classification output.npz is missing")
    try:
        with np.load(path, allow_pickle=False) as data:
            return np.asarray(data["scores"], dtype=np.float32), [str(x) for x in data["labels"].tolist()]
    except Exception:
        pass
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray(raw["scores"], dtype=np.float32), [str(x) for x in raw["labels"]]
    except (ValueError, KeyError, TypeError) as error:
        raise RunFailed(None, f"the classification output is not an .npz file: {error}") from error


def derive_classification(folder: Path, cells: int) -> dict:
    """Write classification columns into `folder/columns` from output.npz. Return view.json fragment."""
    scores, labels = classification_output(folder / "output.npz")
    if scores.ndim != 2 or scores.shape[0] != cells or scores.shape[1] < 1:
        raise RunFailed(None, f"the classification output has shape {scores.shape}, expected ({cells}, K>=1)")
    if len(labels) != scores.shape[1]:
        raise RunFailed(None, f"classification labels ({len(labels)}) do not match scores width ({scores.shape[1]})")
    if not np.isfinite(scores).all():
        raise RunFailed(None, "the classification output has a value that is not finite")
    if len(labels) >= 65_535:
        raise RunFailed(None, "the classifier has more than 65,534 classes")
    pred = np.argmax(scores, axis=1).astype("<u2")
    conf = np.max(scores, axis=1).astype("<f4")
    if scores.shape[1] >= 2:
        part = np.partition(scores, -2, axis=1)
        margin = (part[:, -1] - part[:, -2]).astype("<f4")
    else:
        margin = conf.copy()
    cols_dir = folder / "columns"
    write_column(cols_dir, "pred_class", pred, "<u2")
    write_column(cols_dir, "confidence", conf, "<f4")
    write_column(cols_dir, "margin", margin, "<f4")
    columns: list[dict] = [
        {"name": "pred_class", "kind": "category", "dtype": "uint16", "categories": labels},
        {"name": "confidence", "kind": "number", "dtype": "float32"},
        {"name": "margin", "kind": "number", "dtype": "float32"},
    ]
    for idx, label in enumerate(labels):
        write_column(cols_dir, f"prob:{idx}", scores[:, idx], "<f4")
        columns.append({"name": f"prob:{idx}", "label": label, "kind": "number", "dtype": "float32"})
    counts = np.bincount(pred, minlength=len(labels)).tolist()
    return {
        "layouts": ["tissue"],
        "columns": columns,
        "classification": {
            "labels": labels,
            "counts": [int(c) for c in counts],
            "mean_confidence": float(conf.mean()) if conf.size else 0.0,
        },
    }


def compare_classification_obs(settings: Settings, run: dict, sample: dict, obs_col: str) -> dict:
    """Compare predicted classes against a ground-truth sample obs column."""
    folder = settings.data_dir / "runs" / str(run["id"])
    view = json.loads((folder / "view.json").read_text())
    pred_labels = list(view["classification"]["labels"])
    pred_idx = np.fromfile(folder / "columns" / "pred_class.bin", dtype="<u2")
    with h5py.File(settings.data_dir / "samples" / sample["id"] / "sample.h5ad", "r") as h5:
        obs = anndata.io.read_elem(h5["obs"])
    if obs_col not in obs.columns:
        raise KeyError(obs_col)
    truth_vals = [str(v) for v in obs[obs_col].tolist()]
    pred_vals = [pred_labels[int(i)] for i in pred_idx.tolist()]
    return confusion_report(truth_vals, pred_vals, obs_col)


def confusion_report(truth_vals: list[str], pred_vals: list[str], obs_col: str) -> dict:
    """The confusion matrix, accuracy, macro-F1 and the per-class scores of predictions against a truth column."""
    if len(truth_vals) != len(pred_vals):
        raise ValueError("obs length does not match prediction length")
    labels = sorted(set(truth_vals) | set(pred_vals))
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    n = len(labels)
    matrix = [[0] * n for _ in range(n)]
    correct = 0
    for t, p in zip(truth_vals, pred_vals, strict=True):
        ti, pi = idx_map[t], idx_map[p]
        matrix[ti][pi] += 1
        if ti == pi:
            correct += 1
    total = len(truth_vals)
    accuracy = float(correct / total) if total else 0.0
    per_class: list[dict] = []
    f1s: list[float] = []
    for i, lbl in enumerate(labels):
        tp = matrix[i][i]
        row_sum = sum(matrix[i])
        col_sum = sum(matrix[r][i] for r in range(n))
        prec = float(tp / col_sum) if col_sum else 0.0
        rec = float(tp / row_sum) if row_sum else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if row_sum > 0:
            f1s.append(f1)
        per_class.append(
            {
                "label": lbl,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": int(row_sum),
            }
        )
    macro_f1 = float(sum(f1s) / len(f1s)) if f1s else 0.0
    return {
        "obs": obs_col,
        "cells": total,
        "labels": labels,
        "matrix": matrix,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def view_obs_columns(summary: dict) -> list[dict]:
    """Column entries for each obs column of summary with <= 65,535 categories."""
    out: list[dict] = []
    for col in summary.get("obs") or []:
        if col["kind"] == "number":
            out.append({"name": f"obs:{col['name']}", "kind": "number", "dtype": "float32"})
        elif "categories" in col and len(col["categories"]) <= 65_535:
            out.append(
                {
                    "name": f"obs:{col['name']}",
                    "kind": "category",
                    "dtype": "uint16",
                    "categories": col["categories"],
                }
            )
    return out


def gene_symbols(sample_h5ad: Path, gene_key: str) -> dict[str, str]:
    """Map gene IDs (from `gene_key`) to a gene symbol column when present."""
    with h5py.File(sample_h5ad, "r") as file:
        var = anndata.io.read_elem(file["var"])
    sym_col = next((col for col in SYMBOL_COLUMNS if col in var.columns and col != gene_key), None)
    if sym_col is None:
        return {}
    ids = var.index if gene_key == "index" else var[gene_key]
    return {str(gid): str(sym) for gid, sym in zip(ids, var[sym_col], strict=True)}


def derive(settings: Settings, store: Store, run_id: int) -> None:
    """The derive step of a run. It runs in a worker thread. RunFailed fails the run."""
    run = store.one("SELECT * FROM runs WHERE id = ?", run_id)
    assert run is not None
    sample = store.one("SELECT * FROM samples WHERE id = ?", run["sample_id"])
    assert sample is not None
    classifier = store.get_classifier(run["classifier_id"]) if run.get("classifier_id") else None
    derive_run_from_paths(settings.data_dir, run, sample, classifier)


def derive_run_from_paths(data_dir: Path, run: dict, sample: dict, classifier: dict | None = None) -> None:
    """The derive step of a run from its rows and from files, with no Store.

    `data_dir` has `samples/{id}/sample.h5ad` and `runs/{id}/output.*`. The JSON columns of the rows are text, as in
    SQLite. The views, view.json and agent.json go into `runs/{id}`.
    """
    settings = Settings(data_dir=data_dir)
    folder = data_dir / "runs" / str(run["id"])
    inputs = derive_inputs(settings, run, sample)  # no per-run X.csc when normalize is False (open question 13)
    ids = inputs.ids
    summary = json.loads(sample["summary"])
    symbols = gene_symbols(
        settings.data_dir / "samples" / sample["id"] / "sample.h5ad",
        json.loads(run["input"])["gene_key"],
    )
    arguments = json.loads(run["arguments"])
    if run["task"] == "embedding":
        part = derive_embedding(folder, sample["cells"])
    elif run["task"] == "classification":
        part = derive_classification(folder, sample["cells"])
    else:
        part = derive_simulation(
            folder,
            inputs,
            float(arguments.get("radius", 20.0)),
            clamps=arguments.get("clamps"),
            symbols=symbols,
        )
    view = {
        "cells": sample["cells"],
        "task": run["task"],
        "layouts": part.get("layouts", ["tissue"]),
        "columns": [
            {"name": "x", "kind": "number", "dtype": "float32"},
            {"name": "y", "kind": "number", "dtype": "float32"},
        ]
        + view_obs_columns(summary)
        + part["columns"],
        "genes": [{"id": gene, "symbol": symbols.get(gene)} for gene in ids],
        **{
            key: part[key]
            for key in ("clusters", "scores", "gene_r", "classification", "num_steps", "steps", "clamps")
            if key in part
        },
    }
    write_json(folder / "view.json", view)
    _write_digest_of_rows(data_dir, run, sample, classifier)


def run_column(settings: Settings, run: dict, name: str) -> bytes:
    """Read a derived column, gene slice (`gene:<id>`, `sim:<id>`, `sim:step:<k>:<id>`), or sample column."""
    folder = settings.data_dir / "runs" / str(run["id"])
    sample_dir = settings.data_dir / "samples" / run["sample_id"]
    if name in ("x", "y") or name.startswith("obs:"):
        coords_key = json.loads(run["input"]).get("coordinates_key")
        return sample_column(sample_dir, name, coords_key)
    kind, sep, rest = name.partition(":")
    if sep and kind in ("gene", "sim"):
        view = json.loads((folder / "view.json").read_text())
        ids = [g["id"] for g in view["genes"]]
        num_steps = int(view.get("num_steps") or 1)
        if kind == "gene":
            idx = ids.index(rest)
            csc_dir = run_x_csc(folder, run)  # a run of before this release, or a legacy run, has its own copy
        elif rest.startswith("step:"):
            _, _, step_and_gene = rest.partition(":")
            step_str, sep2, gene_id = step_and_gene.partition(":")
            if not sep2 or not step_str.isdigit():
                raise KeyError(name)
            step_num = int(step_str)
            if not 1 <= step_num <= num_steps:
                raise KeyError(name)
            idx = ids.index(gene_id)
            step_dir = folder / "columns" / f"sim_step_{step_num}.csc"
            csc_dir = step_dir if step_dir.is_dir() else (folder / "columns" / "sim.csc" if step_num == 1 else step_dir)
        else:
            idx = ids.index(rest)
            default_dir = folder / "columns" / "sim.csc"
            csc_dir = default_dir if default_dir.is_dir() else folder / "columns" / f"sim_step_{num_steps}.csc"
        if not csc_dir.is_dir():
            raise KeyError(name)
        return gene_slice(csc_dir, idx).tobytes()
    if sep and kind == "cell_r" and rest.startswith("step:"):
        step_str = rest.partition(":")[2]
        if not step_str.isdigit():
            raise KeyError(name)
        step_num = int(step_str)
        step_file = folder / "columns" / f"cell_r_step_{step_num}.bin"
        if step_file.is_file():
            return step_file.read_bytes()
        if step_num == 1 and (folder / "columns" / "cell_r.bin").is_file():
            return (folder / "columns" / "cell_r.bin").read_bytes()
        raise KeyError(name)
    # Derived binary column (umap_1, umap_2, pca_1, pca_2, cluster, cell_r, neighbours)
    if "/" in name or "\\" in name or ".." in name:
        raise KeyError(name)
    col_file = folder / "columns" / f"{name.replace(':', '_')}.bin"
    if not col_file.is_file():
        raise KeyError(name)
    return col_file.read_bytes()


def annotated(settings: Settings, run: dict, sample: dict, target: Path) -> None:
    """Write the uploaded sample with the result of a run in it."""
    folder = settings.data_dir / "runs" / str(run["id"])
    adata = anndata.read_h5ad(settings.data_dir / "samples" / sample["id"] / "sample.h5ad")
    view = json.loads((folder / "view.json").read_text())
    record = {
        "model": run["model"],
        "task": run["task"],
        "arguments": run["arguments"],
        "input": run["input"],
        "request_seconds": run["request_seconds"],
        "derive_seconds": run["derive_seconds"],
    }
    if run["task"] == "embedding":
        adata.obsm["X_singlomers"] = np.load(folder / "output.npy")
        adata.obsm["X_singlomers_pca"] = np.load(folder / "pca.npy")
        adata.obsm["X_singlomers_umap"] = np.load(folder / "umap.npy")
        adata.obsp["singlomers_connectivities"] = scipy.sparse.load_npz(folder / "graph.npz")
        batch = settings.data_dir / "batches" / str(run.get("batch_id"))
        if run.get("batch_id") is not None and (batch / "view.json").is_file():
            samples = json.loads((batch / "view.json").read_text())["samples"]
            entry = next((s for s in samples if s["run_id"] == run["id"]), None)
        else:
            entry = None
        if entry is not None:  # a member that a batch retry added after the last cohort has no part in it
            part = slice(entry["offset"], entry["offset"] + entry["cells"])
            adata.obs["singlomers_batch_leiden"] = pd.Categorical(
                np.fromfile(batch / "columns" / "cluster.bin", dtype="<u2")[part].astype(str)
            )
            # np.array: a copy of the slice; anndata cannot write a numpy.memmap
            adata.obsm["X_singlomers_batch_umap"] = np.array(np.load(batch / "umap.npy", mmap_mode="r")[part])
            adata.obsm["X_singlomers_batch_pca"] = np.array(np.load(batch / "pca.npy", mmap_mode="r")[part])
        labels = np.fromfile(folder / "columns" / "cluster.bin", dtype="<u2")
        cluster_col = next(c for c in view["columns"] if c["name"] == "cluster")
        adata.obs["singlomers_leiden"] = pd.Categorical(labels.astype(str), categories=cluster_col["categories"])
        record["resolution"] = view["clusters"]["resolution"]
    elif run["task"] == "classification":
        scores, labels = classification_output(folder / "output.npz")
        pred = np.fromfile(folder / "columns" / "pred_class.bin", dtype="<u2")
        conf = np.fromfile(folder / "columns" / "confidence.bin", dtype="<f4")
        margin = np.fromfile(folder / "columns" / "margin.bin", dtype="<f4")
        adata.obs["singlomers_class"] = pd.Categorical.from_codes(pred.astype(np.int64), categories=labels)
        adata.obs["singlomers_confidence"] = conf
        adata.obs["singlomers_margin"] = margin
        adata.obsm["X_singlomers_probs"] = scores
        record["labels"] = labels
        if run.get("classifier_id"):
            record["classifier_id"] = run["classifier_id"]
    else:
        # The genes of the request are the genes of the sample in its order, so the layer has the shape of X.
        out_ad = anndata.read_h5ad(folder / "output.h5ad")
        adata.layers["singlomers_simulation"] = scipy.sparse.csr_matrix(out_ad.X)
        for step_key in _step_layer_keys(out_ad):
            adata.layers[f"singlomers_simulation_{step_key}"] = scipy.sparse.csr_matrix(out_ad.layers[step_key])
        gene_r = np.load(folder / "gene_r.npy")
        adata.var["singlomers_gene_r"], adata.var["singlomers_baseline_gene_r"] = gene_r[0], gene_r[1]
        adata.obs["singlomers_cell_r"] = np.fromfile(folder / "columns" / "cell_r.bin", dtype="<f4")
    adata.uns["singlomers_run"] = {key: ("" if value is None else value) for key, value in record.items()}
    adata.write_h5ad(target)
    os.chmod(target, 0o600)
