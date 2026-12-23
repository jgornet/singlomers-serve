"""Agent-readable formats of a run: agent.json (singlomers.agent_run.v1), report.md and records.jsonl.

designs/agent-mcp.org, Design, The three output tiers of a run. Strings that come from a dataset are data:
sanitize_label removes control characters and caps their length.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse
from scipy.spatial import cKDTree

from singlomers_web.derive import run_x_csc
from singlomers_web.samples import gene_slice, read_csc
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from singlomers_web.training import format_training_job

AGENT_RUN_SCHEMA = "singlomers.agent_run.v1"
AGENT_TRAINING_SCHEMA = "singlomers.agent_training.v1"
MAX_AGENT_JSON_BYTES = 16_384
MAX_REPORT_MD_BYTES = 8_192
MAX_AGENT_TRAINING_BYTES = 8_192
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def sanitize_label(value: object, limit: int = 120) -> str:
    text = _CTRL_RE.sub(" ", "" if value is None else str(value)).strip()
    return text[:limit]


def quantiles_dict(values: np.ndarray, qs: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)) -> dict:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"count": 0, "mean": None, "median": None}
    qvals = np.quantile(finite, qs)
    names = {0.05: "p05", 0.10: "p10", 0.25: "p25", 0.50: "median", 0.75: "p75", 0.90: "p90", 0.95: "p95"}
    out = {names[q]: round(float(v), 4) for q, v in zip(qs, qvals, strict=True)}
    out["min"], out["max"] = round(float(finite.min()), 4), round(float(finite.max()), 4)
    out["mean"], out["count"] = round(float(finite.mean()), 4), int(finite.size)
    return out


def median_or_none(values: np.ndarray) -> float | None:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return round(float(np.median(finite)), 4) if finite.size else None


def categorical_obs(obs_df: pd.DataFrame, limit: int) -> list[str]:
    """The first `limit` obs columns that are not numeric and have 2 to 64 categories."""
    out: list[str] = []
    for name in obs_df.columns:
        col = obs_df[name]
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            continue
        if 2 <= col.nunique(dropna=True) <= 64:
            out.append(str(name))
        if len(out) == limit:
            break
    return out


def spatial_same_label_15nn(xy: np.ndarray, labels: np.ndarray, sections: np.ndarray | None) -> np.ndarray:
    """For each cell, the part of its 15 nearest cells of the same section that has its label.

    NaN for a cell of a 1-cell section.
    """
    out = np.full(labels.shape[0], np.nan, dtype=np.float32)
    if sections is None:
        groups = [np.arange(labels.shape[0])]
    else:
        codes, _ = pd.factorize(sections)
        order = np.argsort(codes, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    for arr in groups:  # 1 pass for each section
        if arr.size < 2:
            continue
        k = min(15, arr.size - 1)
        _, nbrs = cKDTree(xy[arr]).query(xy[arr], k=k + 1)
        sub = labels[arr]
        out[arr] = (sub[nbrs[:, 1:]] == sub[:, None]).mean(axis=1).astype(np.float32)
    return out


def top_marker_genes(lfc: np.ndarray, pct_in: np.ndarray, mean_in: np.ndarray, count: int = 8) -> np.ndarray:
    """The genes with pct_in >= 0.05 by fold change. Other expressed genes fill the list when it is short."""
    first = np.where(pct_in >= 0.05)[0]
    first = first[np.argsort(-lfc[first], kind="stable")][:count]
    if first.size == count:
        return first
    rest = np.where((pct_in < 0.05) & (mean_in > 0))[0]
    rest = rest[np.argsort(-lfc[rest], kind="stable")][: count - first.size]
    return np.concatenate([first, rest])


def format_cluster_item(
    cid: int,
    mask: np.ndarray,
    cells: int,
    xy: np.ndarray,
    umap: np.ndarray,
    same_sp: np.ndarray,
    sections: np.ndarray | None,
    genes: list[dict],
    obs_values: dict[str, np.ndarray],
) -> dict:
    c_n = int(mask.sum())
    spatial: dict = {"same_cluster_spatial_15nn_median": median_or_none(same_sp[mask])}
    if sections is None:
        spatial["centroid_xy"] = [round(float(xy[mask, 0].mean()), 2), round(float(xy[mask, 1].mean()), 2)]
        spatial["bbox_xy"] = [round(float(v), 2) for v in (*xy[mask].min(axis=0), *xy[mask].max(axis=0))]
    else:
        spatial["centroid_xy"], spatial["bbox_xy"] = None, None
        top = pd.Series(sections[mask]).value_counts().head(3)
        spatial["top_sections"] = [
            {"section": sanitize_label(k), "cells": int(v), "fraction": round(float(v / c_n), 4)}
            for k, v in top.items()
        ]
    top_obs = []
    for name, values in obs_values.items():  # 3 columns or fewer
        modes = pd.Series(values[mask]).value_counts()
        top_obs.append(
            {
                "obs": sanitize_label(name),
                "mode": sanitize_label(modes.index[0]),
                "purity": round(float(modes.iloc[0] / c_n), 4),
            }
        )
    return {
        "cluster": str(cid),
        "cells": c_n,
        "fraction": round(c_n / cells, 4),
        "spatial": spatial,
        "umap_centroid": [round(float(umap[mask, 0].mean()), 3), round(float(umap[mask, 1].mean()), 3)],
        "top_genes": genes,
        "top_obs": top_obs,
    }


def embedding_payload(
    folder: Path,
    x_csc: scipy.sparse.csc_matrix,
    gene_ids: list[str],
    symbols: dict[str, str],
    xy: np.ndarray,
    obs_df: pd.DataFrame,
    sections: np.ndarray | None,
    view: dict,
) -> tuple[dict, list[str]]:
    from sklearn.metrics import normalized_mutual_info_score

    emb = np.load(folder / "output.npy", mmap_mode="r")
    cells, dim = int(emb.shape[0]), int(emb.shape[1])
    norms = np.concatenate(
        [np.linalg.norm(np.asarray(emb[s : s + 50_000], dtype=np.float32), axis=1) for s in range(0, cells, 50_000)]
    )
    pca_var = np.load(folder / "pca_var.npy") if (folder / "pca_var.npy").is_file() else np.array([], dtype=np.float32)
    cluster = np.fromfile(folder / "columns" / "cluster.bin", dtype="<u2")
    umap = np.load(folder / "umap.npy")
    graph = scipy.sparse.load_npz(folder / "graph.npz").tocoo()
    intra_edge = float((cluster[graph.row] == cluster[graph.col]).mean()) if graph.nnz else 0.0
    n_cl = int(cluster.max()) + 1
    same_sp = spatial_same_label_15nn(xy, cluster, sections)
    x_lin = x_csc.astype(np.float64)  # a copy: X.csc on the disk keeps its log1p values
    with np.errstate(over="ignore"):
        x_lin.data = np.minimum(np.expm1(x_lin.data), 1e6)
    x_bin = scipy.sparse.csc_matrix((np.ones_like(x_csc.data), x_csc.indices, x_csc.indptr), shape=x_csc.shape)
    one_hot = scipy.sparse.csr_matrix((np.ones(cells, np.float32), (np.arange(cells), cluster)), shape=(cells, n_cl))
    lin_sums = np.asarray((one_hot.T @ x_lin).todense(), dtype=np.float64)
    det_sums = np.asarray((one_hot.T @ x_bin).todense(), dtype=np.float64)
    counts, lin_total = np.bincount(cluster, minlength=n_cl), lin_sums.sum(axis=0)
    cat_cols = categorical_obs(obs_df, 4)
    nmi = {
        sanitize_label(c): round(float(normalized_mutual_info_score(obs_df[c].astype(str), cluster)), 4)
        for c in cat_cols
    }
    obs_values = {c: obs_df[c].astype(str).to_numpy(dtype=object) for c in cat_cols[:3]}
    items = []
    for cid in range(min(n_cl, 32)):  # the labels are in the order of the size: 0 is the largest cluster
        c_n, out_n = int(counts[cid]), max(1, cells - int(counts[cid]))
        mean_in, mean_out = lin_sums[cid] / c_n, (lin_total - lin_sums[cid]) / out_n
        pct_in = det_sums[cid] / c_n  # pct_out is in records.jsonl (open question 32)
        lfc = np.log2((mean_in + 0.1) / (mean_out + 0.1))
        genes = [
            {
                # 3 fields (open questions 32 and 37): the symbol, or the ID when the gene has no symbol
                "gene": sanitize_label(symbols.get(gene_ids[g])) or sanitize_label(gene_ids[g]),
                "log2_fc": round(float(lfc[g]), 3),
                "pct_in": round(float(pct_in[g]), 3),
            }
            for g in top_marker_genes(lfc, pct_in, mean_in)
        ]
        items.append(format_cluster_item(cid, cluster == cid, cells, xy, umap, same_sp, sections, genes, obs_values))
    zero_norm = int((norms < 1e-6).sum())
    anomalies = (["zero_norm_cells_present"] if zero_norm else []) + (["single_cluster_collapse"] if n_cl < 2 else [])
    return (
        {
            "dimensions": {
                "cells": cells,
                "embedding_dim": dim,
                "pca_components": int(pca_var.size),
                "pca_variance_explained_top5": [round(float(v), 4) for v in pca_var[:5]],
                "pca_variance_explained_total": round(float(pca_var.sum()), 4) if pca_var.size else None,
            },
            "embedding_norm": {**quantiles_dict(norms, (0.05, 0.50, 0.95)), "zero_norm_cells": zero_norm},
            "clustering": {
                "method": "leiden",
                "resolution": view["clusters"]["resolution"],
                "cluster_count": n_cl,
                "mean_same_cluster_graph_edge_fraction": round(intra_edge, 4),
                "nmi_by_obs": nmi,
                "clusters": items,
                "omitted_clusters": max(0, n_cl - 32),
                "omitted_cells": int(counts[32:].sum()),
            },
        },
        anomalies,
    )


def cell_r_by_obs(cell_r: np.ndarray, obs_df: pd.DataFrame, sample_key: str | None) -> list[dict]:
    """The median cell r of the 12 largest groups of 3 obs columns or fewer, and of the sections."""
    names = categorical_obs(obs_df, 3)
    if sample_key and sample_key not in names:
        names.append(sample_key)
    out = []
    for name in names:  # 4 columns or fewer
        values = obs_df[name].astype(str).to_numpy(dtype=object)
        groups = [
            {"value": sanitize_label(v), "cells": int(n), "median_cell_r": median_or_none(cell_r[values == v])}
            for v, n in pd.Series(values).value_counts().head(12).items()
        ]
        out.append({"obs": sanitize_label(name), "groups": groups})
    return out


def simulation_payload(
    folder: Path,
    gene_ids: list[str],
    symbols: dict[str, str],
    obs_df: pd.DataFrame,
    view: dict,
    radius: float,
    sample_key: str | None,
) -> tuple[dict, list[str]]:
    gene_r_arr = np.load(folder / "gene_r.npy")
    r_mod, r_base = gene_r_arr[0].astype(np.float64), gene_r_arr[1].astype(np.float64)
    means = np.asarray(view["gene_r"].get("mean") or np.zeros_like(r_mod), dtype=np.float64)
    cell_r = np.fromfile(folder / "columns" / "cell_r.bin", dtype="<f4")
    base_path = folder / "columns" / "baseline_cell_r.bin"
    base_cell_r = np.fromfile(base_path, dtype="<f4") if base_path.is_file() else np.full_like(cell_r, np.nan)
    nbrs = np.fromfile(folder / "columns" / "neighbours.bin", dtype="<u2")
    both = np.isfinite(r_mod) & np.isfinite(r_base)
    delta = np.where(both, r_mod - r_base, np.nan)
    valid_mod, valid_both = np.where(np.isfinite(r_mod))[0], np.where(both)[0]
    expr_mod = np.where(np.isfinite(r_mod) & (means >= np.nanmedian(means)))[0]

    def fmt_g(g: int) -> dict:
        return {
            "gene_id": sanitize_label(gene_ids[g]),
            "symbol": sanitize_label(symbols.get(gene_ids[g])) or None,
            "r_model": round(float(r_mod[g]), 4),
            "r_baseline": round(float(r_base[g]), 4) if np.isfinite(r_base[g]) else None,
            "delta_r": round(float(delta[g]), 4) if np.isfinite(delta[g]) else None,
            "mean_expr": round(float(means[g]), 4),
        }

    regimes = {"1..5": (nbrs >= 1) & (nbrs <= 5), "6..20": (nbrs >= 6) & (nbrs <= 20), "gt_20": nbrs > 20}
    iso_frac = float((nbrs == 0).mean()) if nbrs.size else 0.0
    anomalies = (["high_isolated_cell_fraction"] if iso_frac > 0.25 else []) + (
        ["negative_median_delta_r"] if valid_both.size and float(np.nanmedian(delta)) < 0 else []
    )
    gene_scores = {
        "evaluated_genes": int(valid_mod.size),
        "nan_genes": int(r_mod.size - valid_mod.size),
        "model": quantiles_dict(r_mod),
        "baseline": quantiles_dict(r_base),
        "delta_over_baseline": {
            **quantiles_dict(delta),
            "fraction_improved": round(float((delta[both] > 0).mean()), 4) if valid_both.size else None,
            "count_improved_gt_0_05": int((delta[both] > 0.05).sum()),
        },
    }
    cell_scores = {
        "evaluated_cells": int(np.isfinite(cell_r).sum()),
        "model": quantiles_dict(cell_r),
        "baseline": quantiles_dict(base_cell_r),
        "delta_over_baseline": quantiles_dict(cell_r - base_cell_r),
    }
    return (
        {
            "graph": {
                "radius": radius,
                "scored_cells": int((nbrs > 0).sum()),
                "isolated_cells": int((nbrs == 0).sum()),
                "isolated_fraction": round(iso_frac, 4),
                "neighbors_per_cell": quantiles_dict(nbrs, (0.10, 0.50, 0.90)),
            },
            "scores": {"gene_pearson_r": gene_scores, "cell_pearson_r": cell_scores},
            "top_predicted_genes": [fmt_g(g) for g in valid_mod[np.argsort(-r_mod[valid_mod])[:20]]],
            "top_improved_over_baseline": [fmt_g(g) for g in valid_both[np.argsort(-delta[valid_both])[:20]]],
            "hardest_expressed_genes": [fmt_g(g) for g in expr_mod[np.argsort(r_mod[expr_mod])[:15]]],
            "cell_r_by_neighbor_regime": [
                {"neighbors": name, "cells": int(m.sum()), "median_cell_r": median_or_none(cell_r[m])}
                for name, m in regimes.items()
            ],
            "cell_r_by_obs": cell_r_by_obs(cell_r, obs_df, sample_key),
        },
        anomalies,
    )


def class_item(
    k: int,
    label: str,
    pred: np.ndarray,
    conf: np.ndarray,
    margin: np.ndarray,
    same_sp: np.ndarray,
    xy: np.ndarray,
    sections: np.ndarray | None,
) -> dict:
    mask = pred == k
    n = int(mask.sum())
    item = {
        "label": label,
        "cells": n,
        "fraction": round(n / max(1, pred.size), 4),
        "median_confidence": median_or_none(conf[mask]),
        "median_margin": median_or_none(margin[mask]),
        "low_confidence_count": int((conf[mask] < 0.5).sum()),
        "same_class_spatial_15nn_median": median_or_none(same_sp[mask]),
        "centroid_xy": None,
    }
    if n and sections is None:
        item["centroid_xy"] = [round(float(xy[mask, 0].mean()), 2), round(float(xy[mask, 1].mean()), 2)]
    if n and sections is not None:
        top = pd.Series(sections[mask]).value_counts().head(3)
        item["top_sections"] = [
            {"section": sanitize_label(s), "cells": int(v), "fraction": round(float(v / n), 4)} for s, v in top.items()
        ]
    return item


def confusion_boundaries(scores: np.ndarray, margin: np.ndarray, labels: list[str]) -> list[dict]:
    """The 10 pairs (top1, top2) with the most cells whose margin is less than 0.20."""
    if len(labels) < 2:
        return []
    amb = np.where(margin < 0.20)[0]
    top2 = np.argsort(-scores[amb], axis=1)[:, :2]
    pair = top2[:, 0].astype(np.int64) * len(labels) + top2[:, 1]
    codes, cells = np.unique(pair, return_counts=True)
    sums = np.bincount(np.searchsorted(codes, pair), weights=margin[amb], minlength=codes.size)
    order = np.argsort(-cells, kind="stable")[:10]
    return [
        {
            "top1": labels[int(codes[i]) // len(labels)],
            "top2": labels[int(codes[i]) % len(labels)],
            "cells": int(cells[i]),
            "mean_margin": round(float(sums[i] / cells[i]), 4),
        }
        for i in order
    ]


def top_confusions(cmp: dict, count: int = 5) -> list[dict]:
    """The `count` largest cells of the confusion matrix that are not on its diagonal."""
    matrix, names = np.array(cmp["matrix"], dtype=np.int64), cmp["labels"]
    np.fill_diagonal(matrix, 0)
    flat = np.argsort(-matrix, axis=None, kind="stable")[:count]
    rows, cols = np.unravel_index(flat, matrix.shape)
    return [
        {"truth": sanitize_label(names[i]), "predicted": sanitize_label(names[j]), "cells": int(matrix[i, j])}
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True)
        if matrix[i, j] > 0
    ]


def classification_payload(
    settings: Settings,
    run: dict,
    sample: dict,
    folder: Path,
    xy: np.ndarray,
    obs_df: pd.DataFrame,
    sections: np.ndarray | None,
    clf_row: dict | None,
) -> tuple[dict, list[str]]:
    from singlomers_web.derive import compare_classification_obs

    with np.load(folder / "output.npz", allow_pickle=False) as data:
        scores = np.asarray(data["scores"], dtype=np.float32)
        raw_labels = [str(x) for x in data["labels"].tolist()]
    labels = [sanitize_label(x) for x in raw_labels]
    pred = np.fromfile(folder / "columns" / "pred_class.bin", dtype="<u2")
    conf = np.fromfile(folder / "columns" / "confidence.bin", dtype="<f4")
    margin = np.fromfile(folder / "columns" / "margin.bin", dtype="<f4")
    probs = np.clip(scores, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    entropy = float(-(probs * np.log2(probs)).sum(axis=1).mean()) if probs.size else 0.0
    same_sp = spatial_same_label_15nn(xy, pred, sections)
    counts = np.bincount(pred, minlength=len(labels))
    per_cls = [
        class_item(int(k), labels[k], pred, conf, margin, same_sp, xy, sections)
        for k in np.argsort(-counts, kind="stable")[:48]
    ]
    label_set, auto_cmp = set(raw_labels), []
    for col in obs_df.columns:  # the loop stops at 2 columns
        values = obs_df[col]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            continue
        cats = {str(v) for v in values.dropna().unique()[:256]}
        if 2 * len(cats & label_set) >= len(label_set):
            cmp = compare_classification_obs(settings, run, sample, str(col))
            auto_cmp.append(
                {
                    "obs": sanitize_label(col),
                    "accuracy": cmp["accuracy"],
                    "macro_f1": cmp["macro_f1"],
                    "top_confusions": top_confusions(cmp),
                }
            )
            if len(auto_cmp) == 2:
                break
    anomalies = ["low_median_confidence"] if conf.size and float(np.median(conf)) < 0.50 else []
    return (
        {
            "classifier": {
                "id": run.get("classifier_id"),
                "name": sanitize_label(clf_row["name"]) if clf_row else "model-builtin",
                "base_model": clf_row.get("base_model") if clf_row else run["model"],
                "class_count": len(labels),
                "labels": labels[:48],
            },
            "summary": {
                "cells": int(pred.size),
                "predicted_classes_present": int((counts > 0).sum()),
                "confidence": quantiles_dict(conf, (0.10, 0.50, 0.90)),
                "margin": quantiles_dict(margin, (0.10, 0.50, 0.90)),
                "mean_entropy_bits": round(entropy, 4),
                "low_confidence_cells_lt_0_5": int((conf < 0.5).sum()),
                "ambiguous_margin_cells_lt_0_1": int((margin < 0.1).sum()),
            },
            "per_class": per_cls,
            "top_confusion_boundaries": confusion_boundaries(scores, margin, labels),
            "auto_obs_comparisons": auto_cmp,
        },
        anomalies,
    )


# Each stage: clusters, genes for each cluster, classes, rows of each simulation gene list.
TRIM_STAGES = ((32, 8, 48, 20), (20, 4, 20, 20), (12, 4, 12, 10), (8, 2, 8, 5), (4, 1, 4, 3), (0, 0, 0, 0))


def digest_bytes(digest: dict) -> int:
    return len(json.dumps(digest).encode("utf-8"))


def apply_trim_stage(digest: dict, n_clusters: int, n_genes: int, n_classes: int, n_rows: int) -> None:
    if "embedding" in digest:
        cl = digest["embedding"]["clustering"]
        cl["clusters"] = cl["clusters"][:n_clusters]
        for entry in cl["clusters"]:
            entry["top_genes"] = entry["top_genes"][:n_genes]
            entry["top_obs"] = entry["top_obs"][: min(3, n_genes)]
        cl["omitted_clusters"] = cl["cluster_count"] - len(cl["clusters"])
        cl["omitted_cells"] = digest["embedding"]["dimensions"]["cells"] - sum(e["cells"] for e in cl["clusters"])
        cl["nmi_by_obs"] = dict(list(cl["nmi_by_obs"].items())[:n_genes])
    if "simulation" in digest:
        sim = digest["simulation"]
        for key in ("top_predicted_genes", "top_improved_over_baseline", "hardest_expressed_genes"):
            sim[key] = sim[key][:n_rows]
        sim["cell_r_by_obs"] = sim["cell_r_by_obs"][: min(3, n_genes)]
    if "classification" in digest:
        cls = digest["classification"]
        cls["per_class"] = cls["per_class"][:n_classes]
        cls["classifier"]["labels"] = cls["classifier"]["labels"][:n_classes]
        cls["top_confusion_boundaries"] = cls["top_confusion_boundaries"][: min(10, n_classes)]
        cls["auto_obs_comparisons"] = cls["auto_obs_comparisons"][: min(2, n_classes)]


def enforce_digest_budget(digest: dict) -> dict:
    """Trim the lists of a digest in 5 fixed stages. The size is measured again after each stage."""
    for stage, sizes in enumerate(TRIM_STAGES):
        if stage:
            digest["truncated"] = True
            apply_trim_stage(digest, *sizes)
        if digest_bytes(digest) <= MAX_AGENT_JSON_BYTES:
            return digest
    digest["arguments"], digest["sanity"]["warnings"] = {}, []
    if digest_bytes(digest) <= MAX_AGENT_JSON_BYTES:
        return digest
    # The last resort has only fields of a known size: IDs, numbers, fixed names and strings of 120 characters or less.
    keep = ("schema", "run", "sample", "anomalies", "artifacts")
    return {**{key: digest[key] for key in keep}, "truncated": True}


def _digest_rows(store: Store, run_id: int) -> tuple[dict, dict, dict | None]:
    run = store.one("SELECT * FROM runs WHERE id = ?", run_id)
    sample = store.one("SELECT * FROM samples WHERE id = ?", run["sample_id"]) if run else None
    if run is None or sample is None:
        raise FileNotFoundError(f"missing run {run_id} or sample")
    return run, sample, store.get_classifier(run["classifier_id"]) if run.get("classifier_id") else None


def build_run_agent_digest(settings: Settings, store: Store, run_id: int) -> dict:
    return build_run_digest(settings.data_dir, *_digest_rows(store, run_id))


def build_run_digest(data_dir: Path, run: dict, sample: dict, classifier: dict | None) -> dict:
    """agent.json from the rows of a run and from the files of `data_dir`, with no Store."""
    settings, run_id = Settings(data_dir=data_dir), run["id"]
    folder = settings.data_dir / "runs" / str(run_id)
    sample_h5 = settings.data_dir / "samples" / sample["id"] / "sample.h5ad"
    view = json.loads((folder / "view.json").read_text())
    inp, args = json.loads(run["input"]), json.loads(run["arguments"])
    summary = json.loads(sample["summary"])
    with h5py.File(sample_h5, "r") as h5:
        obs_df = anndata.io.read_elem(h5["obs"])
        xy = np.asarray(h5["obsm"][inp["coordinates_key"]][:, :2], dtype=np.float32)
    sample_key = inp.get("sample_key") if inp.get("sample_key") in obs_df.columns else None
    sections = obs_df[sample_key].astype(str).to_numpy(dtype=object) if sample_key else None
    gene_ids = [g["id"] for g in view["genes"]]
    symbols = {g["id"]: g["symbol"] for g in view["genes"] if g.get("symbol")}
    if run["task"] == "embedding":
        x_csc = read_csc(run_x_csc(folder, run))
        payload, anomalies = embedding_payload(folder, x_csc, gene_ids, symbols, xy, obs_df, sections, view)
    elif run["task"] == "simulation":
        payload, anomalies = simulation_payload(
            folder, gene_ids, symbols, obs_df, view, float(args.get("radius", 20.0)), sample_key
        )
    else:
        payload, anomalies = classification_payload(settings, run, sample, folder, xy, obs_df, sections, classifier)
    ext = {"embedding": "npy", "classification": "npz", "simulation": "h5ad"}[run["task"]]
    raw_file = folder / f"output.{ext}"
    sanity = json.loads(run["sanity_report"]) if run.get("sanity_report") else {"passed": True, "checks": []}
    warns = [
        {"code": c.get("code"), "message": sanitize_label(c.get("message"), 160)}
        for c in (sanity.get("checks") or [])
        if c.get("level") == "warning"
    ][:10]
    digest = {
        "schema": AGENT_RUN_SCHEMA,
        # No state, finished_at or timings_seconds here: run_block() adds them at read time (open question 30).
        "run": {
            "id": run["id"],
            "task": run["task"],
            "model": run["model"],
            "classifier_id": run.get("classifier_id"),
            "form": run.get("form"),
            "created_at": run["created_at"],
        },
        "sample": {
            "id": sample["id"],
            "name": sanitize_label(sample["name"]),
            "source": sample["source"],
            "cells": sample["cells"],
            "genes": sample["genes"],
            "detected_scale": summary.get("detected_scale"),
            "coordinates_key": inp["coordinates_key"],
            "gene_key": inp["gene_key"],
            "sample_key": inp.get("sample_key"),
            "parent_sample_id": sample.get("parent_sample_id"),
        },
        "arguments": args,
        "sanity": {"passed": bool(sanity.get("passed", True)), "warning_count": len(warns), "warnings": warns},
        "anomalies": anomalies,
        "artifacts": {
            "visual": {"view": f"/api/runs/{run_id}/view"},
            "dense": {
                "raw_output": f"/api/runs/{run_id}/output",
                "raw_output_bytes": raw_file.stat().st_size if raw_file.is_file() else run.get("output_bytes"),
                "annotated_h5ad": f"/api/runs/{run_id}/download",
                "table_csv": f"/api/runs/{run_id}/table.csv",
            },
            "agent": {
                "digest_json": f"/api/runs/{run_id}/agent",
                "report_md": f"/api/runs/{run_id}/report.md",
                "records_jsonl": f"/api/runs/{run_id}/records.jsonl",
            },
        },
        run["task"]: payload,
    }
    return enforce_digest_budget(digest)


def write_run_agent_digest(settings: Settings, store: Store, run_id: int) -> dict:
    return write_run_digest(settings.data_dir, *_digest_rows(store, run_id))


def write_run_digest(data_dir: Path, run: dict, sample: dict, classifier: dict | None) -> dict:
    digest = build_run_digest(data_dir, run, sample, classifier)
    target = data_dir / "runs" / str(run["id"]) / "agent.json"
    tmp = target.with_name(f"agent.json.tmp.{secrets.token_hex(6)}")
    tmp.write_text(json.dumps(digest), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, target)
    return digest


def md_cell(value: object) -> str:
    text = sanitize_label("" if value is None else value, 80)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "'")


def md_table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(md_cell(v) for v in row) + " |" for row in rows]


def result_tables(task: str, payload: dict, rows: int) -> list[str]:
    if not payload:
        return ["- The digest is cut to its envelope. Read the run with records.jsonl."]
    if task == "embedding":
        table = [
            [
                c["cluster"],
                c["cells"],
                c["spatial"]["same_cluster_spatial_15nn_median"],
                ", ".join(g["gene"][:16] for g in c["top_genes"][:4]),
            ]
            for c in payload["clustering"]["clusters"][:rows]
        ]
        return md_table(["Cluster", "Cells", "Spatial 15-NN", "Top genes"], table)
    if task == "simulation":
        gene = payload["scores"]["gene_pearson_r"]
        head = [f"- Median gene r: model {gene['model'].get('median')}, baseline {gene['baseline'].get('median')}", ""]
        table = [
            [g["symbol"] or g["gene_id"], g["r_model"], g["r_baseline"], g["delta_r"]]
            for g in payload["top_improved_over_baseline"][:rows]
        ]
        return head + md_table(["Gene", "r model", "r baseline", "delta r"], table)
    table = [[c["label"], c["cells"], c["median_confidence"], c["median_margin"]] for c in payload["per_class"][:rows]]
    return md_table(["Class", "Cells", "Median confidence", "Median margin"], table)


def render_run_markdown(digest: dict) -> str:
    """report.md: 4 fixed sections. The result table loses rows until the text has 8,192 bytes or less."""
    run, sample, task = digest["run"], digest["sample"], digest["run"]["task"]
    facts = [
        ["model", run["model"]],
        ["state", run.get("state")],
        ["cells", sample["cells"]],
        ["genes", sample["genes"]],
    ]
    paths = [[k, v] for group in digest["artifacts"].values() for k, v in group.items() if isinstance(v, str)]
    sanity = digest.get("sanity") or {"passed": None, "warning_count": 0}
    text = ""
    for rows in (32, 12, 8, 4, 2, 0):  # 6 passes at most
        lines = [f"# Run {run['id']}: {md_cell(task)} of {md_cell(sample['name'])}", "", "## Run", ""]
        lines += md_table(["Field", "Value"], facts)
        lines += ["", "## Sanity and anomalies", ""]
        lines += [f"- Sanity passed: {sanity['passed']}. Warnings: {sanity['warning_count']}."]
        lines += [f"- Anomaly: {md_cell(a)}" for a in digest["anomalies"]] or ["- No anomaly."]
        lines += ["- The digest is truncated."] if digest.get("truncated") else []
        lines += ["", "## Results", ""] + result_tables(task, digest.get(task) or {}, rows)
        lines += ["", "## Artifacts", ""] + md_table(["Artifact", "Path"], paths)
        text = "\n".join(lines) + "\n"
        if len(text.encode("utf-8")) <= MAX_REPORT_MD_BYTES:
            break
    return text


def run_block(run: dict) -> dict:
    """The 3 fields of the run block that come from the row of the run at read time, and not from agent.json."""
    return {
        "state": run["state"],
        "finished_at": run.get("finished_at"),
        "timings_seconds": {
            "wait": run["wait_seconds"],
            "request": run["request_seconds"],
            "derive": run["derive_seconds"],
        },
    }


@dataclass(frozen=True)
class RecordQuery:
    scope: str | None = None
    genes: tuple[str, ...] = ()
    cluster: int | None = None
    pred_class: str | None = None
    obs_filter: tuple[str, str] | None = None
    section: str | None = None
    min_confidence: float | None = None
    max_confidence: float | None = None
    max_margin: float | None = None
    min_cell_r: float | None = None
    max_cell_r: float | None = None
    bbox: tuple[float, float, float, float] | None = None
    min_mean: float | None = None
    min_r_model: float | None = None
    min_delta_r: float | None = None
    sort: str | None = None
    limit: int = 50
    offset: int = 0


def iter_run_records_jsonl(settings: Settings, run: dict, sample: dict, q: RecordQuery):
    """The line `_meta`, then 1 line for each row of the page. ValueError for a query that is not valid."""
    if not 1 <= q.limit <= 500 or q.offset < 0:
        raise ValueError("limit must be 1..500 and offset >= 0")
    folder = settings.data_dir / "runs" / str(run["id"])
    view = json.loads((folder / "view.json").read_text())
    scope = q.scope or ("genes" if run["task"] == "simulation" else "cells")
    if scope == "genes":
        total, page = collect_gene_records(folder, view, run, q)
    elif scope == "cells":
        total, page = collect_cell_records(settings, run, sample, folder, view, q)
    else:
        raise ValueError("scope must be 'genes' or 'cells'")
    meta = {"run_id": run["id"], "task": run["task"], "scope": scope, "total_matching": total}
    meta |= {"returned": len(page), "offset": q.offset, "sort": q.sort}
    yield json.dumps({"_meta": meta}) + "\n"
    for item in page:  # 500 rows or fewer
        yield json.dumps(item) + "\n"


def parse_record_query(params) -> RecordQuery:
    """The query of records.jsonl from the query parameters. ValueError names the parameter that is not valid."""

    def number(name: str, cast=float):
        raw = params.get(name)
        if raw is None or raw == "":
            return None
        try:
            return cast(raw)
        except ValueError:
            raise ValueError(f"{name} is not a number") from None

    obs_filter = None
    if raw := params.get("obs_filter"):
        column, sep, value = raw.partition(":")
        if not sep or not column:
            raise ValueError("obs_filter is <column>:<value>")
        obs_filter = (column, value)
    bbox = None
    if raw := params.get("bbox"):
        try:
            bbox = tuple(float(v) for v in raw.split(","))
        except ValueError:
            bbox = ()
        if len(bbox) != 4:
            raise ValueError("bbox is min_x,min_y,max_x,max_y")
    limit, offset = number("limit", int), number("offset", int)
    return RecordQuery(
        scope=params.get("scope") or None,
        genes=tuple(g.strip() for g in (params.get("genes") or "").split(",") if g.strip()),
        cluster=number("cluster", int),
        pred_class=params.get("pred_class") or None,
        obs_filter=obs_filter,
        section=params.get("section") or None,
        min_confidence=number("min_confidence"),
        max_confidence=number("max_confidence"),
        max_margin=number("max_margin"),
        min_cell_r=number("min_cell_r"),
        max_cell_r=number("max_cell_r"),
        bbox=bbox,
        min_mean=number("min_mean"),
        min_r_model=number("min_r_model"),
        min_delta_r=number("min_delta_r"),
        sort=params.get("sort") or None,
        limit=50 if limit is None else limit,
        offset=0 if offset is None else offset,
    )


def json_value(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return sanitize_label(value)


def page_of(cols: dict[str, np.ndarray], mask: np.ndarray, q: RecordQuery, default_sort: str) -> tuple[int, list[dict]]:
    """Sort the rows of `mask`, and make dicts for 1 page only. A value that is not finite sorts last."""
    raw = q.sort or default_sort
    field, _, direction = raw.rpartition(":")  # a field can have a colon: gene:<id>
    if direction not in ("asc", "desc"):
        field, direction = raw, "asc"
    if field not in cols:
        raise ValueError(f"sort is <field>:asc|desc, and the fields are {', '.join(cols)}")
    rows = np.where(mask)[0]
    keys = cols[field][rows]
    if keys.dtype.kind == "f":
        keys = np.where(np.isfinite(keys), keys, -np.inf if direction == "desc" else np.inf)
    elif keys.dtype.kind == "O":
        keys = np.asarray(["" if k is None else str(k) for k in keys])
    order = np.argsort(keys, kind="stable")
    picked = rows[order[::-1] if direction == "desc" else order][q.offset : q.offset + q.limit]
    return int(rows.size), [{name: json_value(values[i]) for name, values in cols.items()} for i in picked]


def cluster_gene_columns(folder: Path, x: scipy.sparse.csc_matrix, cluster: int) -> dict[str, np.ndarray]:
    """The fields of the genes of 1 cluster that the digest leaves out (open question 32): fold change and pct_out."""
    labels = np.fromfile(folder / "columns" / "cluster.bin", dtype="<u2")
    inside = labels == cluster
    if not inside.any():
        raise ValueError(f"cluster {cluster} has no cell")
    n_in, n_out = int(inside.sum()), max(1, int((~inside).sum()))
    x_lin = x.astype(np.float64)
    with np.errstate(over="ignore"):
        x_lin.data = np.minimum(np.expm1(x_lin.data), 1e6)
    lin_in, lin_all = np.asarray(x_lin[inside].sum(axis=0)).ravel(), np.asarray(x_lin.sum(axis=0)).ravel()
    det_in = np.asarray((x[inside] > 0).sum(axis=0)).ravel()
    det_all = np.diff(x.indptr)
    mean_in, mean_out = lin_in / n_in, (lin_all - lin_in) / n_out
    return {
        "log2_fc": np.log2((mean_in + 0.1) / (mean_out + 0.1)),
        "pct_in": det_in / n_in,
        "pct_out": (det_all - det_in) / n_out,
        "mean_log1p_in": np.asarray(x[inside].sum(axis=0), dtype=np.float64).ravel() / n_in,
    }


def collect_gene_records(folder: Path, view: dict, run: dict, q: RecordQuery) -> tuple[int, list[dict]]:
    ids = [g["id"] for g in view["genes"]]
    symbols = [g.get("symbol") for g in view["genes"]]
    cols: dict[str, np.ndarray] = {
        "gene_id": np.asarray(ids, dtype=object),
        "symbol": np.asarray(symbols, dtype=object),
    }
    if run["task"] == "simulation":
        gene_r = np.load(folder / "gene_r.npy").astype(np.float64)
        cols["mean"] = np.asarray(view["gene_r"]["mean"], dtype=np.float64)
        cols |= {"r_model": gene_r[0], "r_baseline": gene_r[1], "delta_r": gene_r[0] - gene_r[1]}
    else:
        x = read_csc(run_x_csc(folder, run))
        cols["mean"] = np.asarray(x.mean(axis=0), dtype=np.float64).ravel()
        cols["pct"] = np.diff(x.indptr) / max(1, x.shape[0])
        if run["task"] == "embedding" and q.cluster is not None:
            cols |= cluster_gene_columns(folder, x, q.cluster)
    mask = np.ones(len(ids), dtype=bool)
    if q.genes:
        wanted = {g.lower() for g in q.genes}
        mask &= np.asarray(
            [i.lower() in wanted or str(s or "").lower() in wanted for i, s in zip(ids, symbols, strict=True)]
        )
    for name, low in (("mean", q.min_mean), ("r_model", q.min_r_model), ("delta_r", q.min_delta_r)):
        if low is None:
            continue
        if name not in cols:
            raise ValueError(f"{name} is not a field of the genes of a run of {run['task']}")
        mask &= cols[name] >= low  # a comparison with NaN is false
    default = "r_model:desc" if "r_model" in cols else ("log2_fc:desc" if "log2_fc" in cols else "mean:desc")
    return page_of(cols, mask, q, default)


TASK_COLUMNS = {
    "embedding": (("cluster", "<u2"), ("umap_1", "<f4"), ("umap_2", "<f4")),
    "simulation": (("cell_r", "<f4"), ("neighbours", "<u2")),
    "classification": (("pred_class", "<u2"), ("confidence", "<f4"), ("margin", "<f4")),
}


def cell_mask(cols: dict[str, np.ndarray], q: RecordQuery) -> np.ndarray:
    mask = np.ones(cols["index"].size, dtype=bool)
    bounds = (
        ("cluster", q.cluster, q.cluster),
        ("confidence", q.min_confidence, q.max_confidence),
        ("margin", None, q.max_margin),
        ("cell_r", q.min_cell_r, q.max_cell_r),
    )
    for name, low, high in bounds:
        if low is None and high is None:
            continue
        if name not in cols:
            raise ValueError(f"{name} is not a field of the cells of this run")
        mask &= (cols[name] >= (-np.inf if low is None else low)) & (cols[name] <= (np.inf if high is None else high))
    equal = [("pred_class", q.pred_class), ("section", q.section)]
    if q.obs_filter:
        equal.append((f"obs:{q.obs_filter[0]}", q.obs_filter[1]))
    for name, value in equal:
        if value is None:
            continue
        if name not in cols:
            raise ValueError(f"{name} is not a field of the cells of this run")
        mask &= cols[name] == value
    if q.bbox:
        x0, y0, x1, y1 = q.bbox
        mask &= (cols["x"] >= x0) & (cols["x"] <= x1) & (cols["y"] >= y0) & (cols["y"] <= y1)
    return mask


def collect_cell_records(
    settings: Settings,
    run: dict,
    sample: dict,
    folder: Path,
    view: dict,
    q: RecordQuery,
) -> tuple[int, list[dict]]:
    inp = json.loads(run["input"])
    with h5py.File(settings.data_dir / "samples" / sample["id"] / "sample.h5ad", "r") as h5:
        obs = anndata.io.read_elem(h5["obs"])
        xy = np.asarray(h5["obsm"][inp["coordinates_key"]][:, :2], dtype=np.float64)
    cols: dict[str, np.ndarray] = {"index": np.arange(xy.shape[0]), "x": xy[:, 0], "y": xy[:, 1]}
    for name, dtype in TASK_COLUMNS[run["task"]]:
        cols[name] = np.fromfile(folder / "columns" / f"{name}.bin", dtype=dtype)
    if "pred_class" in cols:
        cols["pred_class"] = np.asarray(view["classification"]["labels"], dtype=object)[cols["pred_class"]]
    sample_key = inp.get("sample_key")
    if sample_key in obs.columns:
        cols["section"] = obs[sample_key].astype(str).to_numpy(dtype=object)
    if q.obs_filter:
        if q.obs_filter[0] not in obs.columns:
            raise ValueError(f"unknown obs column {q.obs_filter[0]!r}")
        cols[f"obs:{q.obs_filter[0]}"] = obs[q.obs_filter[0]].astype(str).to_numpy(dtype=object)
    if len(q.genes) > 8:
        raise ValueError("scope=cells takes 8 genes or fewer")
    lookup: dict[str, int] = {}
    for index, gene in enumerate(view["genes"]):
        lookup.setdefault(gene["id"].lower(), index)
        if gene.get("symbol"):
            lookup.setdefault(str(gene["symbol"]).lower(), index)
    for name in q.genes:
        if name.lower() not in lookup:
            raise ValueError(f"unknown gene {name!r}")
        index = lookup[name.lower()]
        cols[f"gene:{view['genes'][index]['id']}"] = gene_slice(run_x_csc(folder, run), index)
    return page_of(cols, cell_mask(cols, q), q, "index:asc")


def build_training_agent_digest(store: Store, row: dict) -> dict:
    job = format_training_job(row, store)
    prog, met = job["progress"] or {}, job["metrics"] or {}
    hist = list(met.get("history") or prog.get("history") or [])
    if len(hist) > 12:
        keep = {0, len(hist) // 4, len(hist) // 2, (3 * len(hist)) // 4, len(hist) - 1}  # the last one stays
        extra = [i for i, h in enumerate(hist) if h.get("preempted") and i not in keep][: 12 - len(keep)]
        hist = [hist[i] for i in sorted(keep | set(extra))]
    eval_sum: dict = {}
    if als := met.get("als_eval"):
        ov = (als.get("reconstruction") or {}).get("overall") or {}
        if "trained_spearman" in ov and "base_spearman" in ov:
            eval_sum["als_spearman_delta"] = round(float(ov["trained_spearman"]) - float(ov["base_spearman"]), 4)
        eval_sum["als_eval"] = als
    elif "accuracy" in met:
        eval_sum = {"accuracy": met["accuracy"], "macro_f1": met.get("macro_f1"), "classes": met.get("classes")}
    digest = {
        "schema": AGENT_TRAINING_SCHEMA,
        "id": job["id"],
        "name": sanitize_label(job["name"]),
        "recipe": job["recipe"],
        "base_model": job["base_model"],
        "state": job["state"],
        "classifier_id": job["classifier_id"],
        "deployed_model": job.get("deployed_model"),
        "preemptions": job.get("preemptions", 0),
        "recoveries": job.get("recoveries", 0),
        "gpu_budget": {"max_gpu_seconds": job["hyperparams"].get("max_gpu_seconds")},
        "progress_summary": {
            "epoch": prog.get("epoch"),
            "epochs": prog.get("epochs"),
            "val_spearman": prog.get("val_spearman"),
            "val_loss": prog.get("val_loss"),
            "milestones": hist,
        },
        "eval_summary": eval_sum,
        "error": sanitize_label(job.get("error"), 500) or None,
    }
    # 3 fixed cuts. After the last one, each field that stays has a known size.
    cuts = (
        lambda: digest["eval_summary"].pop("als_eval", None),
        lambda: digest["progress_summary"].update(milestones=[]),
        lambda: digest["eval_summary"].pop("classes", None),
    )
    for cut in cuts:
        if len(json.dumps(digest).encode("utf-8")) <= MAX_AGENT_TRAINING_BYTES:
            break
        cut()
        digest["truncated"] = True
    return digest
