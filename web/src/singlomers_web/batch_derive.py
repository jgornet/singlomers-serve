"""Cohort derivation of a batch: joint embedding, cohort classification, and cohort simulation.

designs/batch-inference.org, Design: Joint embedding derivation and tiled spatial coordinates, Cohort classification
derivation and ground-truth comparison, and Cohort simulation derivation across heterogeneous gene panels.
"""

from __future__ import annotations

import json
import math
import shutil
import uuid
from pathlib import Path

import anndata
import h5py
import numpy as np
import scipy.sparse

from singlomers_web.client import RunFailed
from singlomers_web.derive import (
    FIT_CELLS,
    ROWS,
    SEED,
    confusion_report,
    leiden,
    run_column,
    view_obs_columns,
    write_column,
    write_json,
)
from singlomers_web.settings import Settings
from singlomers_web.store import Store

TILE_PITCH = 1.22  # 1.0 for the tile and 0.22 for the gutter
LANDMARKS = 500_000  # the most cells of the joint graph of the landmark path


def batch_members(store: Store, batch_id: int) -> list[dict]:
    """The done member runs of a batch in batch order, with the name, cell count, and summary of each sample."""
    return store.all(
        "SELECT r.*, s.name AS sample_name, s.cells AS sample_cells, s.summary AS sample_summary FROM runs r "
        "JOIN samples s ON s.id = r.sample_id WHERE r.batch_id = ? AND r.state = 'done' ORDER BY r.batch_order",
        batch_id,
    )


def swap_directory(stage: Path, target: Path) -> None:
    """Put `stage` at `target`. No reader opens `target` now: the batch is in state deriving (open question 25)."""
    old = target.with_name(f"{target.name}.old-{uuid.uuid4().hex}")
    if target.exists():
        target.rename(old)
    stage.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def batch_obs_columns(members: list[dict]) -> list[dict]:
    """view_obs_columns() over the union of the obs entries of the member summaries.

    The categories of 1 name are joined in the order of first sight, and "" is appended for the cells of a sample
    that lacks the column. A name that is a number in 1 sample and a category in another is left out.
    """
    union: dict[str, dict] = {}
    conflict: set[str] = set()
    for member in members:
        for column in json.loads(member["sample_summary"]).get("obs") or []:
            entry = union.setdefault(column["name"], {"name": column["name"], "kind": column["kind"]})
            if entry["kind"] != column["kind"]:
                conflict.add(column["name"])
            elif column["kind"] == "category":
                if "categories" not in column:
                    entry["too_many"] = True
                seen = entry.setdefault("categories", [])
                seen.extend(c for c in column.get("categories") or [] if c not in seen)
    entries = []
    for name, entry in union.items():
        if name in conflict or entry.pop("too_many", False):
            continue
        if entry["kind"] == "category" and "" not in entry["categories"]:
            entry["categories"].append("")
        entries.append(entry)
    return view_obs_columns({"obs": entries})


def derive_batch(settings: Settings, store: Store, batch_id: int) -> None:
    """Write data/batches/{id}. It runs in a worker thread. RunFailed fails the batch."""
    batch = store.one("SELECT * FROM batches WHERE id = ?", batch_id)
    assert batch is not None
    derive_batch_from_paths(
        settings.data_dir, batch, batch_members(store, batch_id), max_cells=settings.max_batch_embedding_cells
    )


def derive_batch_from_paths(
    data_dir: Path, batch: dict, members: list[dict], *, max_cells: int = Settings.max_batch_embedding_cells
) -> None:
    """The cohort derivation from the rows of batch_members() and from files, with no Store.

    `data_dir` has the samples, and `runs/{id}` with the outputs and the views of the members.
    """
    if not members:
        raise RunFailed(None, "the batch has no member run in the state done")
    settings, batch_id = Settings(data_dir=data_dir, max_batch_embedding_cells=max_cells), batch["id"]
    root = data_dir / "batches"
    root.mkdir(mode=0o700, exist_ok=True)
    stage = root / f"{batch_id}.stage-{uuid.uuid4().hex}"  # the startup of the app removes a stage that is left
    stage.mkdir(mode=0o700)
    try:
        x, y, samples = tiled_tissue_coordinates(settings, members)
        write_column(stage / "columns", "x", x, "<f4")
        write_column(stage / "columns", "y", y, "<f4")
        sample_codes = np.repeat(np.arange(len(members)), [s["cells"] for s in samples])
        write_column(stage / "columns", "sample", sample_codes, "<u2")
        part = DERIVERS[batch["task"]](stage, members, settings)
        view = {
            "task": batch["task"],
            "cells": int(x.size),
            "num_samples": len(members),
            "samples": samples,
            "tile_pitch": TILE_PITCH,
            "genes": gene_union(settings, members),
            **part,
            "columns": [
                {"name": "x", "kind": "number", "dtype": "float32"},
                {"name": "y", "kind": "number", "dtype": "float32"},
                {
                    "name": "sample",
                    "kind": "category",
                    "dtype": "uint16",
                    "categories": [s["sample_name"] for s in samples],
                },
                *batch_obs_columns(members),
                *part["columns"],
            ],
        }
        write_json(stage / "view.json", view)
        swap_directory(stage, root / str(batch_id))
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def tiled_tissue_coordinates(settings: Settings, members: list[dict]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Tiled x and y of all cells in batch order, and 1 entry for each member with its offset and tile."""
    cols = math.ceil(math.sqrt(len(members)))
    xs, ys, samples, offset = [], [], [], 0
    for idx, member in enumerate(members):
        key = json.loads(member["input"])["coordinates_key"]
        with h5py.File(settings.data_dir / "samples" / member["sample_id"] / "sample.h5ad", "r") as file:
            xy = np.asarray(file["obsm"][key][:, :2], dtype=np.float64)
        if xy.shape[0] != member["sample_cells"]:
            raise RunFailed(
                None, f"sample {member['sample_name']} has {xy.shape[0]} positions and {member['sample_cells']} cells"
            )
        row, col = divmod(idx, cols)
        low = xy.min(axis=0)
        span = max(float((xy.max(axis=0) - low).max()), 1e-6)  # 1 scale for x and y keeps the aspect ratio
        xs.append(col * TILE_PITCH + (xy[:, 0] - low[0]) / span)
        ys.append(-row * TILE_PITCH + (xy[:, 1] - low[1]) / span)
        samples.append(
            {
                "run_id": member["id"],
                "sample_id": member["sample_id"],
                "sample_name": member["sample_name"],
                "cells": int(xy.shape[0]),
                "offset": offset,
                "tile": [row, col],
            }
        )
        offset += int(xy.shape[0])
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32), samples


def stratified_rows(sizes: list[int], total: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted global row indices: max(1, round(total * n_i / C)) rows of each slide, at most n_i."""
    cells, out, start = sum(sizes), [], 0
    for n in sizes:
        quota = min(n, max(1, round(total * n / cells)))
        out.append(start + np.sort(rng.choice(n, quota, replace=False)))
        start += n
    return np.concatenate(out)


def gather_rows(outputs: list[np.ndarray], starts: np.ndarray, index: np.ndarray) -> np.ndarray:
    """The rows `index` (global, sorted) of the concatenation of `outputs`, read from the memory maps."""
    slide = np.searchsorted(starts, index, side="right") - 1
    out = np.empty((index.size, outputs[0].shape[1]), dtype=np.float32)
    for i, output in enumerate(outputs):
        mask = slide == i
        out[mask] = output[index[mask] - starts[i]]
    return out


def derive_batch_embedding(stage: Path, members: list[dict], settings: Settings, resolution: float = 1.0) -> dict:
    """Validate the member outputs, fit 1 stratified PCA, and write the joint UMAP, PCA and Leiden columns."""
    from sklearn.decomposition import PCA

    outputs = [np.load(settings.data_dir / "runs" / str(m["id"]) / "output.npy", mmap_mode="r") for m in members]
    width = outputs[0].shape[1] if outputs[0].ndim == 2 else 0
    for member, output in zip(members, outputs, strict=True):
        if output.ndim != 2 or output.shape != (member["sample_cells"], width):
            raise RunFailed(
                None,
                f"the output of run {member['id']} has the shape {output.shape}, and "
                f"({member['sample_cells']}, {width}) is needed",
            )
        for start in range(0, output.shape[0], ROWS):
            if not np.isfinite(output[start : start + ROWS]).all():
                raise RunFailed(None, f"the output of run {member['id']} has a value that is not finite")
    sizes = [o.shape[0] for o in outputs]
    cells = sum(sizes)
    if cells < 3 or width < 2:
        raise RunFailed(None, "the joint views of an embedding batch need 3 cells or more")
    starts = np.cumsum([0, *sizes])
    rng = np.random.default_rng(SEED)
    fit = np.arange(cells) if cells <= FIT_CELLS else stratified_rows(sizes, FIT_CELLS, rng)
    pca = PCA(n_components=min(50, width, cells - 1), svd_solver="randomized", random_state=SEED)
    pca.fit(gather_rows(outputs, starts, fit))
    blocks = (np.asarray(o[s : s + ROWS], dtype=np.float32) for o in outputs for s in range(0, o.shape[0], ROWS))
    components = np.concatenate([pca.transform(block) for block in blocks]).astype(np.float32)  # 1 block at a time
    np.save(stage / "pca.npy", components)
    umap, labels, landmarks = joint_graph(stage, components, sizes, settings.max_batch_embedding_cells, resolution, rng)
    for name, values in (
        ("umap_1", umap[:, 0]),
        ("umap_2", umap[:, 1]),
        ("pca_1", components[:, 0]),
        ("pca_2", components[:, 1]),
    ):
        write_column(stage / "columns", name, values, "<f4")
    np.save(stage / "umap.npy", umap)
    return {
        "layouts": ["tissue", "umap", "pca"],
        **cluster_part(stage, labels, sizes, resolution),
        **({"subsampled_from": cells, "landmarks": int(landmarks)} if landmarks else {}),
        "columns": [{"name": n, "kind": "number", "dtype": "float32"} for n in ("umap_1", "umap_2", "pca_1", "pca_2")]
        + [cluster_column(labels)],
    }


def joint_graph(
    stage: Path, components: np.ndarray, sizes: list[int], cap: int, resolution: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, int]:
    """(umap of all cells, Leiden labels of all cells, landmark count or 0). It writes graph.npz and nearest.npy."""
    import scanpy as sc
    from scipy.sparse.csgraph import connected_components

    cells = components.shape[0]
    rows = np.arange(cells) if cells <= cap else stratified_rows(sizes, min(LANDMARKS, cap), rng)
    holder = anndata.AnnData(np.zeros((rows.size, 1), dtype=np.float32))
    holder.obsm["X_pca"] = components[rows]
    sc.pp.neighbors(holder, n_neighbors=min(15, rows.size - 1), use="obsm.X_pca", rng=SEED)
    graph = holder.obsp["connectivities"].tocsr()
    parts, _ = connected_components(graph, directed=False)
    init = "spectral"
    if parts > 1:  # the spectral init of umap-learn warns and places islands at random (consideration 6)
        first = holder.obsm["X_pca"][:, :2]
        init = first / max(float(first[:, 0].std()), 1e-6) * 1e-4
    sc.tl.umap(holder, init_pos=init, rng=SEED)
    scipy.sparse.save_npz(stage / "graph.npz", graph)
    landmark_umap = holder.obsm["X_umap"].astype(np.float32)
    landmark_labels = leiden(graph, resolution)
    if rows.size == cells:
        return landmark_umap, landmark_labels, 0
    nearest = nearest_landmarks(components[rows], components)  # int32 (cells,), open question 39
    nearest[rows] = np.arange(rows.size, dtype=np.int32)  # the approximate search may miss a landmark itself
    np.save(stage / "nearest.npy", nearest)  # a recompute of the clusters maps the landmark labels with it
    jitter = rng.normal(0.0, 1e-3, (cells, 2)).astype(np.float32)
    umap = landmark_umap[nearest] + jitter
    umap[rows] = landmark_umap  # a landmark keeps its own position
    return umap, landmark_labels[nearest], int(rows.size)


def nearest_landmarks(landmarks: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The index of the approximate nearest landmark of each point in 50-PC space, as int32 (open question 39).

    The trial of 2026-12-17 gave a landmark of the same cell type as the exact search for 99.92 % of the points, at a
    median distance 3.5 % above the exact nearest (Measurement, Results).
    """
    import pynndescent  # a dependency of umap-learn, which scanpy uses for the UMAP

    index = pynndescent.NNDescent(landmarks, n_neighbors=30, random_state=SEED)
    index.prepare()  # builds the search graph 1 time, before the queries
    nearest = np.empty(points.shape[0], dtype=np.int32)
    for start in range(0, points.shape[0], ROWS):  # bounded memory: 50,000 queries at a time
        found, _ = index.query(points[start : start + ROWS], k=1, epsilon=0.1)
        nearest[start : start + ROWS] = found[:, 0]
    return nearest


def cluster_part(folder: Path, labels: np.ndarray, sizes: list[int], resolution: float) -> dict:
    """Write cluster.bin. Return clusters, cluster_by_sample (K x M), and mixing_entropy (K) for view.json."""
    write_column(folder / "columns", "cluster", labels, "<u2")
    k, m = int(labels.max()) + 1, len(sizes)
    sample = np.repeat(np.arange(m), sizes)
    counts = np.zeros((k, m), dtype=np.int64)
    np.add.at(counts, (labels.astype(np.int64), sample), 1)
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(share > 0, share * np.log(share), 0.0).sum(axis=1)
    mixing = entropy / math.log(m) if m >= 2 else np.zeros(k)  # 0: 1 slide, 1: equal on all slides
    return {
        "clusters": {"method": "leiden", "flavor": "igraph", "resolution": resolution, "count": k},
        "cluster_by_sample": counts.tolist(),
        "mixing_entropy": [round(float(v), 4) for v in mixing],
    }


def cluster_column(labels: np.ndarray) -> dict:
    count = int(labels.max()) + 1
    return {"name": "cluster", "kind": "category", "dtype": "uint16", "categories": [str(i) for i in range(count)]}


def batch_clusters_again(folder: Path, resolution: float) -> dict:
    """Leiden again on graph.npz. A landmark batch maps the labels with nearest.npy. Returns the cluster part."""
    labels = leiden(scipy.sparse.load_npz(folder / "graph.npz"), resolution)
    if (folder / "nearest.npy").is_file():
        labels = labels[np.load(folder / "nearest.npy")]
    view = json.loads((folder / "view.json").read_text())
    part = cluster_part(folder, labels, [s["cells"] for s in view["samples"]], resolution)
    view.update(part)
    view["columns"] = [cluster_column(labels) if c["name"] == "cluster" else c for c in view["columns"]]
    write_json(folder / "view.json", view)  # a write to a temporary file, then os.replace
    return part


def append_column(target: Path, source: Path) -> None:
    with open(source, "rb") as src, open(target, "ab") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)


def derive_batch_classification(stage: Path, members: list[dict], settings: Settings) -> dict:
    """Concatenate the columns of the member runs, and give the class shares of each sample."""
    views = [json.loads((settings.data_dir / "runs" / str(m["id"]) / "view.json").read_text()) for m in members]
    labels = views[0]["classification"]["labels"]
    for member, view in zip(members, views, strict=True):
        if view["classification"]["labels"] != labels:
            raise RunFailed(None, f"run {member['id']} has other class labels than run {members[0]['id']}")
    names = ["pred_class", "confidence", "margin", *[f"prob_{k}" for k in range(len(labels))]]
    (stage / "columns").mkdir(mode=0o700, exist_ok=True)
    per_sample, offset = [], 0
    for member, view in zip(members, views, strict=True):
        columns = settings.data_dir / "runs" / str(member["id"]) / "columns"
        for name in names:
            append_column(stage / "columns" / f"{name}.bin", columns / f"{name}.bin")
        margin = np.fromfile(columns / "margin.bin", dtype="<f4")
        counts = view["classification"]["counts"]
        cells = int(sum(counts))
        per_sample.append(
            {
                "run_id": member["id"],
                "sample_id": member["sample_id"],
                "sample_name": member["sample_name"],
                "cells": cells,
                "offset": offset,
                "counts": counts,
                "shares": [round(c / max(cells, 1), 4) for c in counts],
                "mean_confidence": view["classification"]["mean_confidence"],
                "low_margin_cells": int((margin < 0.15).sum()),
            }
        )
        offset += cells
    obs: dict[str, int] = {}
    for member in members:
        for column in json.loads(member["sample_summary"]).get("obs") or []:
            if column["kind"] != "number":
                obs[column["name"]] = obs.get(column["name"], 0) + 1
    return {
        "layouts": ["tissue"],
        "classification": {"labels": labels, "per_sample": per_sample},
        "obs_candidates": [{"name": n, "samples_with_column": c} for n, c in sorted(obs.items())],
        "columns": [
            {"name": "pred_class", "kind": "category", "dtype": "uint16", "categories": labels},
            {"name": "confidence", "kind": "number", "dtype": "float32"},
            {"name": "margin", "kind": "number", "dtype": "float32"},
            *[
                {"name": f"prob:{k}", "label": label, "kind": "number", "dtype": "float32"}
                for k, label in enumerate(labels)
            ],
        ],
    }


def _gain(scores: dict) -> float | None:
    model, base = scores["model"]["gene_r"], scores["baseline"]["gene_r"]
    return None if model is None or base is None else model - base


def gene_leaderboard(views: list[dict], run_ids: list[int], step: int | None = None) -> list[dict]:
    """1 row for each gene ID of any member, for the last step or for `step` (1-based). KeyError for a bad step."""
    rows: dict[str, dict] = {}
    for run_id, view in zip(run_ids, views, strict=True):
        if step is None:
            model = view["gene_r"]["model"]
        elif not 1 <= step <= len(view.get("steps") or []):
            raise KeyError(step)
        else:
            model = view["steps"][step - 1]["gene_r"]["model"]
        for gene, r_model, r_base in zip(view["genes"], model, view["gene_r"]["baseline"], strict=True):
            row = rows.setdefault(
                gene["id"],
                {"id": gene["id"], "symbol": gene.get("symbol"), "per_sample_model_r": {}, "per_sample_baseline_r": {}},
            )
            row["per_sample_model_r"][run_id] = r_model
            row["per_sample_baseline_r"][run_id] = r_base

    def stats(values: list) -> tuple[float | None, float | None]:
        kept = np.asarray([v for v in values if v is not None], dtype=np.float64)
        if kept.size == 0:
            return None, None
        q1, q2, q3 = np.percentile(kept, [25, 50, 75])
        return round(float(q2), 4), round(float(q3 - q1), 4)

    out = []
    for row in rows.values():
        model, base = list(row["per_sample_model_r"].values()), list(row["per_sample_baseline_r"].values())
        gains = [m - b for m, b in zip(model, base, strict=True) if m is not None and b is not None]
        row.update(
            samples_present=len(model),
            median_model_r=stats(model)[0],
            iqr_model_r=stats(model)[1],
            median_baseline_r=stats(base)[0],
            median_gain=stats(gains)[0],
        )
        out.append(row)
    return sorted(out, key=lambda r: (r["median_model_r"] is None, -(r["median_model_r"] or 0.0)))


def derive_batch_simulation(stage: Path, members: list[dict], settings: Settings) -> dict:
    """The cohort scores of the last step of each member, and the gene leaderboard over the union of the panels."""
    views = [json.loads((settings.data_dir / "runs" / str(m["id"]) / "view.json").read_text()) for m in members]
    steps = {int(v.get("num_steps") or 1) for v in views}
    if len(steps) != 1:
        raise RunFailed(None, f"the member runs have different num_steps {sorted(steps)}")
    per_sample = [
        {
            "run_id": m["id"],
            "sample_id": m["sample_id"],
            "sample_name": m["sample_name"],
            "cells": m["sample_cells"],
            "scored_cells": v["scores"]["cells"],
            "model_gene_r": v["scores"]["model"]["gene_r"],
            "baseline_gene_r": v["scores"]["baseline"]["gene_r"],
            "gain_gene_r": _gain(v["scores"]),
            "model_cell_r": v["scores"]["model"]["cell_r"],
            "baseline_cell_r": v["scores"]["baseline"]["cell_r"],
            "clamps": v.get("clamps") or [],
        }
        for m, v in zip(members, views, strict=True)
    ]

    def median(key: str) -> float | None:
        kept = [r[key] for r in per_sample if r[key] is not None]
        return round(float(np.median(kept)), 4) if kept else None

    return {
        "num_steps": steps.pop(),
        "per_sample": per_sample,
        "clamps": [{"run_id": r["run_id"], "clamps": r["clamps"]} for r in per_sample],
        "summary": {
            "median_model_gene_r": median("model_gene_r"),
            "median_baseline_gene_r": median("baseline_gene_r"),
            "median_gain_gene_r": median("gain_gene_r"),
            "median_model_cell_r": median("model_cell_r"),
            "total_scored_cells": sum(r["scored_cells"] for r in per_sample),
        },
        "gene_leaderboard": gene_leaderboard(views, [m["id"] for m in members]),
        "columns": [],
    }


DERIVERS = {
    "embedding": derive_batch_embedding,
    "classification": derive_batch_classification,
    "simulation": derive_batch_simulation,
}


def gene_union(settings: Settings, members: list[dict]) -> list[dict]:
    """The union of the gene IDs of the member views, in the order of first sight, with samples_present."""
    out: dict[str, dict] = {}
    for member in members:
        view = json.loads((settings.data_dir / "runs" / str(member["id"]) / "view.json").read_text())
        for gene in view["genes"]:
            entry = out.setdefault(gene["id"], {"id": gene["id"], "symbol": gene.get("symbol"), "samples_present": 0})
            entry["samples_present"] += 1
    return list(out.values())


def _view_column(view: dict, name: str) -> dict:
    column = next((c for c in view["columns"] if c["name"] == name), None)
    if column is None:
        raise KeyError(name)
    return column


def _numeric_obs(view: dict, name: str) -> bool:
    return _view_column(view, name)["kind"] == "number"


def _recode_categories(member: dict, sample: dict, name: str, data: bytes | None, view: dict) -> np.ndarray:
    """The codes of 1 sample mapped to the joined categories of batch_obs_columns(). A missing column gives ""."""
    index = {c: i for i, c in enumerate(_view_column(view, f"obs:{name}")["categories"])}
    if data is None:
        return np.full(sample["cells"], index[""], dtype="<u2")
    own = next(c for c in json.loads(member["sample_summary"]).get("obs") or [] if c["name"] == name)["categories"]
    mapping = np.asarray([index[str(c)] for c in own], dtype="<u2")
    return mapping[np.frombuffer(data, "<u2")]


def batch_column(settings: Settings, batch_id: int, members: list[dict], name: str) -> bytes:
    """The bytes of 1 column of all cells in batch order. KeyError for a name that no member has."""
    folder = settings.data_dir / "batches" / str(batch_id)
    kind, sep, rest = name.partition(":")
    if sep and kind in ("obs", "gene"):
        view = json.loads((folder / "view.json").read_text())
        numeric = kind == "gene" or _numeric_obs(view, name)
        parts, found = [], False
        for member, sample in zip(members, view["samples"], strict=True):
            try:
                data = run_column(settings, member, name)  # obs: from sample.h5ad; gene: from the sample X.csc
                found = True
            except (KeyError, ValueError):
                data = None
            if numeric:
                parts.append(np.frombuffer(data, "<f4") if data else np.full(sample["cells"], np.nan, "<f4"))
            else:
                parts.append(_recode_categories(member, sample, rest, data, view))  # missing: category ""
        if not found:
            raise KeyError(name)
        return np.concatenate(parts).tobytes()
    if "/" in name or "\\" in name or ".." in name:
        raise KeyError(name)
    path = folder / "columns" / f"{name.replace(':', '_')}.bin"
    if not path.is_file():
        raise KeyError(name)
    return path.read_bytes()


def compare_batch_classification_obs(settings: Settings, batch_id: int, members: list[dict], obs_col: str) -> dict:
    """Pooled and per-sample accuracy and macro-F1 against obs[obs_col]. KeyError when no slide has the column."""
    view = json.loads((settings.data_dir / "batches" / str(batch_id) / "view.json").read_text())
    labels = view["classification"]["labels"]
    pred_all = np.fromfile(settings.data_dir / "batches" / str(batch_id) / "columns" / "pred_class.bin", "<u2")
    truth, pred, per_sample, skipped = [], [], [], []
    for member, sample in zip(members, view["samples"], strict=True):
        path = settings.data_dir / "samples" / member["sample_id"] / "sample.h5ad"
        with h5py.File(path, "r") as file:
            obs = anndata.io.read_elem(file["obs"])
        if obs_col not in obs.columns:
            skipped.append(member["sample_name"])
            continue
        t = [str(v) for v in obs[obs_col].tolist()]
        p = [labels[int(i)] for i in pred_all[sample["offset"] : sample["offset"] + sample["cells"]]]
        one = confusion_report(t, p, obs_col)
        per_sample.append(
            {
                "run_id": member["id"],
                "sample_id": member["sample_id"],
                "sample_name": member["sample_name"],
                "cells": len(t),
                "accuracy": one["accuracy"],
                "macro_f1": one["macro_f1"],
            }
        )
        truth += t
        pred += p
    if not per_sample:
        raise KeyError(obs_col)
    return {
        **confusion_report(truth, pred, obs_col),
        "per_sample": per_sample,
        "evaluated_samples": len(per_sample),
        "skipped_samples": skipped,
    }
