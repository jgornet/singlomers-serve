"""Trial of open question 32 of designs/batch-inference.org (2026-12-17).

Measures the joint embedding derive and the CPU classifier fit of the decided design on synthetic cohorts.
Each case runs in its own process. It prints 1 JSON line with the times and VmHWM.

    python trial_batch.py make <cells> <slides> <width> <dir>
    python trial_batch.py embed <dir> exact|landmark
    python trial_batch.py fit <dir> <max_cells>
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SEED = 0
ROWS = 50_000
FIT_CELLS = 200_000
LANDMARKS = 500_000


class AnonPeak:
    """The peak of RssAnon, sampled each 0.1 s. A memory-mapped page of output.npy is not anonymous."""

    def __init__(self):
        import threading

        self.peak = 0
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("RssAnon:"):
                    self.peak = max(self.peak, int(line.split()[1]))
            time.sleep(0.1)

    def mib(self) -> float:
        return round(self.peak / 1024, 1)


def hwm_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return float("nan")


def make(cells: int, slides: int, width: int, folder: Path) -> None:
    """Slides of a mixture of 12 cell types in a 32-dim subspace, with a slide offset and noise."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    basis = rng.standard_normal((32, width)).astype(np.float32) / np.sqrt(32)
    centres = rng.standard_normal((12, 32)).astype(np.float32) * 3
    sizes = np.full(slides, cells // slides)
    sizes[: cells - sizes.sum()] += 1
    meta = []
    for idx, n in enumerate(sizes):
        offset = rng.standard_normal(32).astype(np.float32) * 0.8  # the batch effect of 1 slide
        out = np.lib.format.open_memmap(folder / f"run{idx}.npy", mode="w+", dtype=np.float32, shape=(int(n), width))
        labels = np.empty(int(n), dtype=np.int16)
        for start in range(0, int(n), ROWS):
            stop = min(start + ROWS, int(n))
            kinds = rng.integers(0, 12, stop - start)
            latent = centres[kinds] + offset + rng.standard_normal((stop - start, 32)).astype(np.float32)
            out[start:stop] = latent @ basis + 0.05 * rng.standard_normal((stop - start, width)).astype(np.float32)
            labels[start:stop] = kinds % 6  # 6 classes for the classifier fit
        out.flush()
        del out
        np.save(folder / f"labels{idx}.npy", labels)
        meta.append(int(n))
    (folder / "meta.json").write_text(json.dumps({"cells": meta, "width": width}))


def stratified(sizes: list[int], total: int, rng) -> np.ndarray:
    """Global row indices: a quota of max(1, round(total * n_i / C)) rows from each slide."""
    cells = sum(sizes)
    out, start = [], 0
    for n in sizes:
        quota = min(n, max(1, round(total * n / cells)))
        out.append(start + np.sort(rng.choice(n, quota, replace=False)))
        start += n
    return np.concatenate(out)


def leiden(graph, resolution: float = 1.0) -> np.ndarray:
    import anndata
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
    return holder.obs["leiden"].astype(int).to_numpy()


def embed(folder: Path, mode: str) -> dict:
    import anndata
    import scanpy as sc
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components
    from sklearn.decomposition import PCA

    meta = json.loads((folder / "meta.json").read_text())
    sizes, width = meta["cells"], meta["width"]
    cells = sum(sizes)
    runs = [np.load(folder / f"run{i}.npy", mmap_mode="r") for i in range(len(sizes))]
    starts = np.cumsum([0, *sizes])
    times = {}

    def rows(index: np.ndarray) -> np.ndarray:
        out = np.empty((index.size, width), dtype=np.float32)
        slide = np.searchsorted(starts, index, side="right") - 1
        for i in range(len(sizes)):
            mask = slide == i
            out[mask] = runs[i][index[mask] - starts[i]]
        return out

    t = time.perf_counter()
    for run in runs:
        for start in range(0, run.shape[0], ROWS):
            if not np.isfinite(run[start : start + ROWS]).all():
                raise SystemExit("not finite")
    times["validate"] = time.perf_counter() - t

    t = time.perf_counter()
    rng = np.random.default_rng(SEED)
    fit_rows = np.arange(cells) if cells <= FIT_CELLS else stratified(sizes, FIT_CELLS, rng)
    pca = PCA(n_components=min(50, width, cells - 1), svd_solver="randomized", random_state=SEED)
    pca.fit(rows(fit_rows))
    components = np.concatenate(
        [
            pca.transform(np.asarray(run[s : s + ROWS], dtype=np.float32))
            for run in runs
            for s in range(0, run.shape[0], ROWS)
        ]
    ).astype(np.float32)
    times["pca"] = time.perf_counter() - t

    t = time.perf_counter()  # numba compiles pynndescent and umap 1 time for each process: time it apart
    warm = anndata.AnnData(np.zeros((6_000, 1), dtype=np.float32))
    warm.obsm["X_pca"] = np.random.default_rng(1).standard_normal((6_000, 50)).astype(np.float32)
    sc.pp.neighbors(warm, n_neighbors=15, use="obsm.X_pca", rng=SEED)
    sc.tl.umap(warm, rng=SEED)
    jit = time.perf_counter() - t

    graph_rows = np.arange(cells) if mode == "exact" else stratified(sizes, LANDMARKS, rng)
    holder = anndata.AnnData(np.zeros((graph_rows.size, 1), dtype=np.float32))
    holder.obsm["X_pca"] = components[graph_rows]
    t = time.perf_counter()
    sc.pp.neighbors(holder, n_neighbors=15, use="obsm.X_pca", rng=SEED)
    graph = holder.obsp["connectivities"].tocsr()
    times["neighbors"] = time.perf_counter() - t

    t = time.perf_counter()
    parts, _ = connected_components(graph, directed=False)
    init = "spectral"
    if parts > 1:
        first = holder.obsm["X_pca"][:, :2]
        init = first / max(float(first[:, 0].std()), 1e-6) * 1e-4
    sc.tl.umap(holder, init_pos=init, rng=SEED)
    times["umap"] = time.perf_counter() - t

    t = time.perf_counter()
    labels = leiden(graph)
    times["leiden"] = time.perf_counter() - t

    if mode == "landmark":
        t = time.perf_counter()
        import pynndescent  # open question 39: the approximate nearest landmark, as C109

        index = pynndescent.NNDescent(components[graph_rows], n_neighbors=30, random_state=SEED)
        index.prepare()
        nearest = np.empty(cells, dtype=np.int32)
        for s in range(0, cells, ROWS):
            found, _ = index.query(components[s : s + ROWS], k=1, epsilon=0.1)
            nearest[s : s + ROWS] = found[:, 0]
        nearest[graph_rows] = np.arange(graph_rows.size, dtype=np.int32)
        _ = labels[nearest]
        times["propagate"] = time.perf_counter() - t
    scipy.sparse.save_npz(folder / f"graph-{mode}.npz", graph)
    return {
        "case": "embed",
        "mode": mode,
        "cells": cells,
        "slides": len(sizes),
        "width": width,
        "graph_cells": int(graph_rows.size),
        "components": int(parts),
        "clusters": int(labels.max()) + 1,
        "seconds": {k: round(v, 2) for k, v in times.items()},
        "total_s": round(sum(times.values()), 2),
        "jit_warmup_s": round(jit, 2),
        "vmhwm_mib": round(hwm_mib(), 1),
    }


def fit(folder: Path, max_cells: int) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    meta = json.loads((folder / "meta.json").read_text())
    sizes = meta["cells"]
    take, xs, ys, gs = 0, [], [], []
    for i, n in enumerate(sizes):  # whole slides until max_cells
        if take + n > max_cells:
            break
        xs.append(np.load(folder / f"run{i}.npy", mmap_mode="r"))
        ys.append(np.load(folder / f"labels{i}.npy"))
        gs.append(np.full(n, i))
        take += n
    t = time.perf_counter()
    x = np.concatenate([np.asarray(a) for a in xs])
    y, groups = np.concatenate(ys), np.concatenate(gs)
    load = time.perf_counter() - t

    def model():
        return make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0)
        )

    t = time.perf_counter()
    folds = min(5, len(xs))
    pred = np.empty_like(y)
    for train, test in StratifiedGroupKFold(n_splits=folds).split(x, y, groups):
        pred[test] = model().fit(x[train], y[train]).predict(x[test])
    cv = time.perf_counter() - t
    t = time.perf_counter()
    model().fit(x, y)
    refit = time.perf_counter() - t
    return {
        "case": "fit",
        "cells": int(take),
        "slides": len(xs),
        "width": int(x.shape[1]),
        "folds": folds,
        "seconds": {"load": round(load, 2), "cv": round(cv, 2), "refit": round(refit, 2)},
        "total_s": round(load + cv + refit, 2),
        "oof_macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "vmhwm_mib": round(hwm_mib(), 1),
    }


if __name__ == "__main__":
    command = sys.argv[1]
    PEAK = AnonPeak()
    cpus = len(os.sched_getaffinity(0))
    if command == "make":
        make(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
    elif command == "embed":
        print(
            json.dumps({**embed(Path(sys.argv[2]), sys.argv[3]), "cpus": cpus, "anon_peak_mib": PEAK.mib()}), flush=True
        )
    else:
        print(
            json.dumps({**fit(Path(sys.argv[2]), int(sys.argv[3])), "cpus": cpus, "anon_peak_mib": PEAK.mib()}),
            flush=True,
        )
