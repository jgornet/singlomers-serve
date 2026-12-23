"""Sample upload, summarization, checks, CSC storage, and column reading."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import secrets
import shutil
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse
from scipy.sparse import csr_matrix
from singlomers.data.preprocessing import (
    QC_PRESETS,
    NormalizationConfig,
    QCConfig,
    estimate_preprocess_impact,
    preprocess_adata,
    read_h5ad_slots,
)
from singlomers.data.sanity import check_common_inputs, gene_id_stats, public_stats, read_column, scan_h5ad_stats
from singlomers.data.scale import CP10K_STATES

from singlomers_web.settings import Settings
from singlomers_web.store import Store

ROWS = 50_000  # the rows of X that 1 read takes
ARCHIVE_TYPES = ("application/zip", "application/x-tar", "application/gzip")
_USAGE_CACHE: dict[Path, tuple[float, int]] = {}


class TooLarge(Exception):
    pass


class BadSample(Exception):
    pass


class DataFull(Exception):
    pass


def used_bytes(data_dir: Path, *, fresh: bool = False) -> int:
    """Sum of file sizes below `data_dir`, cached for 10 s."""
    key = data_dir.resolve()
    now = time.monotonic()
    cached = _USAGE_CACHE.get(key)
    if not fresh and cached is not None and now - cached[0] < 10.0:
        return cached[1]
    total = 0
    if data_dir.exists():
        for root, _, files in os.walk(data_dir):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    _USAGE_CACHE[key] = (now, total)
    return total


def invalidate_used_bytes(data_dir: Path) -> None:
    _USAGE_CACHE.pop(data_dir.resolve(), None)


async def receive(stream: AsyncIterator[bytes], tmp: Path, limit: int) -> tuple[Path, str, int]:
    """Write a request body to a new file in `tmp`. Return the path, the SHA-256 and the size."""
    digest, size = hashlib.sha256(), 0
    path = tmp / f"upload-{secrets.token_hex(8)}"
    try:
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
            async for chunk in stream:
                size += len(chunk)
                if size > limit:
                    raise TooLarge(f"the upload is larger than the limit of {limit} bytes")
                digest.update(chunk)
                await asyncio.to_thread(file.write, chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, digest.hexdigest(), size


def category_codes(values: pd.Series) -> tuple[np.ndarray, list[str]] | None:
    """The codes of a category column and its categories. None above 65,535 categories."""
    category = values.astype("category")
    if len(category.cat.categories) > 65_535:
        return None
    codes = category.cat.codes.to_numpy()
    # A missing value has the code -1 in pandas. The view gives it the last code and the name "".
    names = [str(name) for name in category.cat.categories]
    if (codes < 0).any():
        codes = np.where(codes < 0, len(names), codes)
        names.append("")
    return codes.astype("<u2"), names


def write_csc(matrix_path: Path, matrix: scipy.sparse.spmatrix | np.ndarray) -> None:
    """Write a CSC matrix as memory-mappable .npy files."""
    csc = scipy.sparse.csc_matrix(matrix, dtype=np.float32)
    csc.sort_indices()
    matrix_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    np.save(matrix_path / "shape.npy", np.array(csc.shape, dtype="<i8"))
    np.save(matrix_path / "indptr.npy", csc.indptr.astype("<i8", copy=False))
    np.save(matrix_path / "indices.npy", csc.indices.astype("<i4", copy=False))
    np.save(matrix_path / "data.npy", csc.data.astype("<f4", copy=False))


def read_csc(matrix_path: Path) -> scipy.sparse.csc_matrix:
    """All of a CSC copy that `write_csc` wrote. A file that is not there gives FileNotFoundError."""
    shape = tuple(int(v) for v in np.load(matrix_path / "shape.npy"))
    data = np.load(matrix_path / "data.npy", mmap_mode="r")
    indices = np.load(matrix_path / "indices.npy", mmap_mode="r")
    indptr = np.load(matrix_path / "indptr.npy", mmap_mode="r")
    return scipy.sparse.csc_matrix((data, indices, indptr), shape=shape)


def gene_slice(matrix_path: Path, index: int) -> np.ndarray:
    """1 gene of a CSC copy that `write_csc` wrote (C23): .npy files that numpy opens as memory maps."""
    cells = int(np.load(matrix_path / "shape.npy")[0])
    indptr = np.load(matrix_path / "indptr.npy", mmap_mode="r")
    lo, hi = int(indptr[index]), int(indptr[index + 1])
    out = np.zeros(cells, dtype="<f4")
    out[np.load(matrix_path / "indices.npy", mmap_mode="r")[lo:hi]] = np.load(matrix_path / "data.npy", mmap_mode="r")[
        lo:hi
    ]
    return out


def gene_candidates(adata: anndata.AnnData) -> dict[str, list[str]]:
    """First 100 string values of var.index (as 'index') and each string/categorical column of var."""
    candidates: dict[str, list[str]] = {"index": [str(v) for v in adata.var.index[:100]]}
    for col in adata.var.columns:
        series = adata.var[col]
        if (
            pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or series.dtype == object
        ):
            candidates[str(col)] = [str(v) for v in series.iloc[:100]]
    return candidates


def obs_column(series: pd.Series) -> dict:
    """Summary metadata for 1 obs column."""
    name = str(series.name)
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return {"name": name, "kind": "number"}
    coded = category_codes(series)
    if coded is None:
        return {"name": name, "kind": "category", "count": int(series.astype("category").cat.categories.size)}
    return {"name": name, "kind": "category", "count": len(coded[1]), "categories": coded[1]}


def summarize(path: Path) -> dict:
    try:
        adata = anndata.read_h5ad(path, backed="r")
    except Exception as error:  # anndata raises many types for a file that is not an AnnData group
        raise BadSample(f"anndata cannot read the file: {type(error).__name__}: {error}") from error
    try:
        coordinates = []
        for key in adata.obsm:
            values = np.asarray(adata.obsm[key])
            if (
                values.ndim == 2
                and values.shape[1] in (2, 3)
                and np.issubdtype(values.dtype, np.number)
                and np.isfinite(values).all()
            ):
                coordinates.append(key)
        if "spatial" in coordinates:  # HDF5 lists obsm keys in alphabetical order: "X_umap" comes before "spatial"
            coordinates.insert(0, coordinates.pop(coordinates.index("spatial")))
        step = max(1, math.ceil(adata.n_obs / 20_000))
        preview = np.asarray(adata.obsm[coordinates[0]])[::step, :2].astype(np.float32) if coordinates else None
        genes = gene_candidates(adata)
        summary = {
            "cells": int(adata.n_obs),
            "genes": int(adata.n_vars),
            "coordinates": coordinates,
            "obs": [obs_column(adata.obs[name]) for name in adata.obs.columns],
            "var": [{"name": key, "first": values[:3]} for key, values in genes.items()],
            "gene_key": next((k for k, v in genes.items() if v and all(x.startswith("ENS") for x in v[:100])), None),
            "preview": preview.round(1).tolist() if preview is not None else [],
        }
    finally:
        adata.file.close()
    return {**summary, **scan_summary(path, summary["gene_key"])}


def scan_summary(path: Path, gene_key: str | None) -> dict:
    """The stats and the common checks of singlomers.data.sanity for a stored sample, as JSON-safe keys."""
    try:
        stats = scan_h5ad_stats(path, gene_key=gene_key or "index")
    except (KeyError, ValueError, OSError) as error:
        raise BadSample(f"the file cannot be scanned: {type(error).__name__}: {error}") from error
    report = check_common_inputs(stats)
    public = public_stats(stats)
    return {
        "nnz": int(stats["nnz"]),
        "stats": public,
        "detected_scale": stats["detected_scale"],
        "raw_layers": stats["raw_layers"],
        "checks": [item.to_dict() for item in report.checks],
    }


def format_sample(store: Store, row: dict, *, compact: bool = False) -> dict:
    """Hydrate JSON columns and run count for API responses.

    `compact` leaves out summary.preview (20,000 points, about 320 KiB) for an agent (designs/agent-mcp.org).
    """
    counts = store.one("SELECT COUNT(*) AS n FROM runs WHERE sample_id = ?", row["id"])
    summary = json.loads(row["summary"])
    for check in summary.get("checks") or []:  # a row stored before the sanity checks uses the key "check"
        check.setdefault("code", check.get("check"))
    scale = summary.get("detected_scale")
    has_error = any(c.get("level") == "error" for c in (summary.get("checks") or []))
    ready = scale in CP10K_STATES and not has_error  # the scales that strict_scale lets run
    if compact:
        summary = {key: value for key, value in summary.items() if key != "preview"}
    preprocessing = row.get("preprocessing")
    return {
        "id": row["id"],
        "name": row["name"],
        "source": row["source"],
        "conversion": json.loads(row["conversion"]) if row["conversion"] else None,
        "bytes": row["bytes"],
        "cells": row["cells"],
        "genes": row["genes"],
        "ready_for_inference": ready,
        "needs_preprocess": not ready and not has_error,
        "summary": summary,
        "created_at": row["created_at"],
        "runs": int(counts["n"]) if counts else 0,
        "parent_sample_id": row.get("parent_sample_id"),
        "preprocessing": json.loads(preprocessing) if preprocessing else None,
    }


def _build_sample_csc(sample_h5ad: Path, target_dir: Path) -> None:
    with h5py.File(sample_h5ad, "r") as file:
        if "X" not in file:
            return
        x = anndata.io.read_elem(file["X"])
    write_csc(target_dir / "columns" / "X.csc", x)


def store_sample_file(
    settings: Settings,
    store: Store,
    sample_id: str,
    temp_h5ad: Path,
    name: str,
    source: str,
    conversion: dict | None = None,
    *,
    parent_sample_id: str | None = None,
    preprocessing: dict | None = None,
) -> dict:
    """Validate `temp_h5ad`, build the sample in a temporary directory, rename it into place, and insert the row.

    The id is the hash of the content, so 2 requests with 1 content build the same directory. The request that loses
    the rename removes only its own temporary directory.
    """
    existing = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if existing is not None:
        return format_sample(store, existing)
    summary = summarize(temp_h5ad)
    provenance = (summary.get("stats") or {}).get("preprocessing_provenance")
    if source == "h5ad" and preprocessing is None and provenance is not None:
        # A file that preprocess_adata() wrote, for example with the command line (open question 49).
        source, preprocessing = "preprocessed", provenance
    size = temp_h5ad.stat().st_size
    sample_dir = settings.data_dir / "samples" / sample_id
    sample_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    build_dir = settings.data_dir / "tmp" / f"{sample_id}.{secrets.token_hex(8)}"
    build_dir.mkdir(mode=0o700, parents=True)
    try:
        target = build_dir / "sample.h5ad"
        shutil.move(str(temp_h5ad), str(target))
        os.chmod(target, 0o600)
        _build_sample_csc(target, build_dir)
        with contextlib.suppress(OSError):  # another request put the directory in place first; same content
            os.rename(build_dir, sample_dir)
        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            store.run(
                "INSERT INTO samples (id, name, source, conversion, bytes, cells, genes, summary, created_at, "
                "parent_sample_id, preprocessing) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                sample_id,
                name,
                source,
                json.dumps(conversion) if conversion is not None else None,
                size,
                summary["cells"],
                summary["genes"],
                json.dumps(summary),
                created_at,
                parent_sample_id,
                json.dumps(preprocessing) if preprocessing is not None else None,
            )
        except sqlite3.IntegrityError:
            if store.one("SELECT id FROM samples WHERE id = ?", sample_id) is None:
                raise  # not a row that exists: for example, the parent row is gone
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)  # only the directory of this request
    invalidate_used_bytes(settings.data_dir)
    row = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    assert row is not None
    return format_sample(store, row)


def add_h5ad(settings: Settings, store: Store, path: Path, sha: str, name: str) -> dict:
    """Deduplicate by SHA-256[:16], summarize, store, and return the sample record."""
    sample_id = sha[:16]
    existing = store.one("SELECT * FROM samples WHERE id = ?", sample_id)
    if existing is not None:
        return format_sample(store, existing)
    return store_sample_file(settings, store, sample_id, path, name, source="h5ad")


def sample_column(sample_dir: Path, name: str, coordinates_key: str | None = None) -> bytes:
    """The bytes of `x`, `y`, `obs:<name>` or `gene:<id>` of a sample. KeyError for a name that is not there."""
    with h5py.File(sample_dir / "sample.h5ad", "r") as file:
        if name in ("x", "y"):
            key = coordinates_key or next(iter(file["obsm"]))
            return np.asarray(file["obsm"][key][:, 0 if name == "x" else 1], dtype="<f4").tobytes()
        kind, _, rest = name.partition(":")
        if kind == "obs":
            values = anndata.io.read_elem(file["obs"])[rest]
            if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
                return values.to_numpy(dtype="<f4").tobytes()
            coded = category_codes(values)
            if coded is None:
                raise KeyError(name)
            return coded[0].tobytes()
        if kind == "gene":
            ids = [str(v) for v in anndata.io.read_elem(file["var"]).index]
            return gene_slice(sample_dir / "columns" / "X.csc", ids.index(rest)).tobytes()
    raise KeyError(name)


def normalize(x: csr_matrix) -> csr_matrix:
    """log1p of the counts of a cell normalized to 10,000, as load_section() of the demonstration script."""
    total = np.asarray(x.sum(axis=1)).ravel().astype(np.float64)
    scale = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)  # a cell with 0 counts stays 0
    out = x.multiply(scale[:, None]).tocsr().astype(np.float32)
    out.data = np.log1p(out.data)
    return out


def text_values(column: pd.Series) -> np.ndarray:
    """The text of each value. A missing value is "nan": astype(str) of pandas 3 keeps it as a float."""
    return column.astype(str).fillna("nan").to_numpy(dtype=object)


def request_body(
    sample: Path,
    out: Path,
    coordinates_key: str,
    gene_key: str,
    sample_key: str | None,
    normalized: bool = False,
    *,
    keep_obs_keys: list[str] | None = None,
) -> int:
    """Write the h5ad body of a request to `out`. Return its size. BadSample for a key that is not there.

    `keep_obs_keys` are more obs columns that the body keeps, for example the label column of a classifier fit.
    """
    with h5py.File(sample, "r") as file:
        if coordinates_key not in file["obsm"]:
            raise BadSample(f"obsm has no key {coordinates_key!r}")
        x = csr_matrix(anndata.io.read_elem(file["X"]), dtype=np.float32)
        var = anndata.io.read_elem(file["var"])
        obs = anndata.io.read_elem(file["obs"])
        positions = np.asarray(file["obsm"][coordinates_key][:, :3], dtype=np.float32)
    if gene_key != "index" and gene_key not in var.columns:
        raise BadSample(f"var has no column {gene_key!r}")
    ids = var.index if gene_key == "index" else var[gene_key]
    ids = pd.Index(ids.astype(str))
    if not ids.is_unique:
        raise BadSample(f"the gene IDs of {gene_key!r} are not unique")
    columns = {}
    if sample_key is not None:
        if sample_key not in obs.columns:
            raise BadSample(f"obs has no column {sample_key!r}")
        columns[sample_key] = text_values(obs[sample_key])
    for key in keep_obs_keys or []:
        if key not in obs.columns:
            raise BadSample(f"obs has no column {key!r}")
        columns[key] = obs[key].to_numpy()
    body = anndata.AnnData(
        X=normalize(x) if normalized else x,
        obs=pd.DataFrame(columns, index=obs.index.astype(str)),
        var=pd.DataFrame(index=ids),
    )
    body.obsm["spatial"] = positions  # the server reads its default key, so no coordinates_key goes
    body.write_h5ad(out)
    os.chmod(out, 0o600)
    return out.stat().st_size


def stats_for_chosen_keys(settings: Settings, store: Store, sample: dict, chosen: dict) -> dict:
    """The stats of the checks for the keys that a form chose. It reads 1 or 2 columns and no part of X.

    A row stored before the sanity checks has no stats: it is scanned 1 time, and the row keeps the result.
    """
    summary = json.loads(sample["summary"])
    path = settings.data_dir / "samples" / sample["id"] / "sample.h5ad"
    if "stats" not in summary:
        fresh = scan_summary(path, summary.get("gene_key"))
        summary.update({key: fresh[key] for key in ("stats", "detected_scale", "raw_layers", "checks", "nnz")})
        store.run("UPDATE samples SET summary = ? WHERE id = ?", json.dumps(summary), sample["id"])
    stats = dict(summary["stats"])
    stats["name"] = sample["name"]
    stats["coordinates_key"] = chosen.get("coordinates_key") or stats.get("coordinates_key")
    with h5py.File(path, "r") as handle:
        try:
            stats["gene_id_stats"] = gene_id_stats(read_column(handle["var"], chosen.get("gene_key") or "index"))
            if chosen.get("sample_key"):
                names, counts = np.unique(read_column(handle["obs"], chosen["sample_key"]), return_counts=True)
                stats["sample_counts"] = {str(name): int(n) for name, n in zip(names, counts, strict=True)}
        except KeyError as error:
            raise BadSample(str(error)) from error
    if sample.get("preprocessing"):
        stats["preprocessing_provenance"] = json.loads(sample["preprocessing"])
    return stats


def read_obs_labels(settings: Settings, sample_id: str, label_key: str) -> list:
    """The values of 1 obs column of a stored sample, as strings or None for a missing value."""
    with h5py.File(settings.data_dir / "samples" / sample_id / "sample.h5ad", "r") as handle:
        if label_key not in handle["obs"]:
            raise BadSample(f"obs has no column {label_key!r}")
        values = pd.Series(anndata.io.read_elem(handle["obs"][label_key]))
    return [None if pd.isna(v) else str(v) for v in values]


# ---------------------------------------------------------------------------------------------------------------
# Preprocess & QC: a 1-hop derived sample
# ---------------------------------------------------------------------------------------------------------------

RAW_SOURCES = ("h5ad", "xenium")


def _merge_config(base, fields: dict, kind: str):
    """`dataclasses.replace()` with the fields of a payload. BadSample for a name that is not a field."""
    names = {f.name for f in dataclasses.fields(base)}
    unknown = sorted(set(fields) - names)
    if unknown:
        raise BadSample(f"unknown {kind} fields {unknown}")
    return dataclasses.replace(base, **fields)


def _stored_values(path: Path, layer: str | None) -> int:
    """The stored values of X or of 1 layer, from the shape of its data. No value is read."""
    with h5py.File(path, "r") as file:
        node = file["layers"][layer] if layer else file["X"]
        if isinstance(node, h5py.Group):
            return int(node["data"].shape[0])
        return int(np.prod(node.shape))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def preprocess_file(
    parent: Path,
    parent_name: str,
    raw_layers: list[str],
    payload: dict,
    target_vocab: list | None,
    *,
    max_nnz: int,
    out: Path,
) -> dict:
    """Run Preprocess & QC on the file of a raw sample, with no Store.

    A dry run writes nothing and returns {"dry_run": True, "report": ...}. A run writes `out` and returns the name that
    the derived sample asks for, and its provenance.

    Raises:
        BadSample: A field of the payload is not valid.
        TooLarge: The matrix has more than `max_nnz` stored values.
        ValueError: The pipeline refuses the input, for example when 0 cells pass.
    """
    preset = payload.get("preset") or "custom"
    if preset != "custom" and preset not in QC_PRESETS:
        raise BadSample(f"unknown preset {preset!r}; the presets are {sorted(QC_PRESETS)} and custom")
    qc = _merge_config(QC_PRESETS.get(preset, QCConfig()), payload.get("qc") or {}, "qc")
    norm = _merge_config(NormalizationConfig(), payload.get("normalization") or {}, "normalization")
    if norm.assume_scale is not None:
        raise BadSample("assume_scale is a setting of the command line python -m singlomers.data.preprocessing")
    coordinates_key = payload.get("coordinates_key") or "spatial"
    if qc.layer is not None and qc.layer not in raw_layers:
        raise BadSample(f"unknown raw layer {qc.layer!r}; valid: {raw_layers}")
    nnz = _stored_values(parent, qc.layer)
    if nnz > max_nnz:
        raise TooLarge(
            f"the matrix has {nnz} stored values, and the limit is {max_nnz}; "
            "run `python -m singlomers.data.preprocessing` on the file and upload its output"
        )
    try:
        adata = read_h5ad_slots(parent, layer=qc.layer, coordinates_key=coordinates_key)
    except KeyError as error:
        raise BadSample(str(error)) from error
    arguments = {
        "coordinates_key": coordinates_key,
        "sample_key": payload.get("sample_key") or None,
        "gene_id_column": payload.get("gene_key") or None,
        "target_gene_vocabulary": target_vocab,
        "target_model_name": payload.get("target_model") or None,
    }
    if payload.get("dry_run"):
        return {"dry_run": True, "report": estimate_preprocess_impact(adata, qc, norm, **arguments).to_dict()}
    out_adata, report = preprocess_adata(adata, qc, norm, **arguments)
    del adata
    out_adata.write_h5ad(out)
    provenance = {
        "preset": preset,
        "qc": dataclasses.asdict(qc),
        "normalization": dataclasses.asdict(norm),
        "target_model": payload.get("target_model") or None,
        "report": report.to_dict(),
        "parent_name": parent_name,
    }
    name = str(payload.get("name") or "").strip() or f"{Path(parent_name).stem} ({preset})"
    return {"name": name, "preprocessing": provenance}


def preprocess_sample(
    settings: Settings, store: Store, parent_row: dict, payload: dict, target_vocab: list | None
) -> dict:
    """Run Preprocess & QC on a raw sample. A dry run returns the report; a run stores a derived sample.

    Raises:
        BadSample: The parent is not raw, or a field of the payload is not valid.
        TooLarge: The matrix has more than `settings.max_preprocess_nnz` stored values.
        DataFull: The data directory is at its limit.
        ValueError: The pipeline refuses the input, for example when 0 cells pass.
    """
    if parent_row["source"] not in RAW_SOURCES:
        raise BadSample("Preprocess & QC runs only on raw uploaded samples (h5ad or xenium)")
    if not payload.get("dry_run") and used_bytes(settings.data_dir) >= settings.max_data_bytes:
        raise DataFull(f"the data directory is at its limit of {settings.max_data_bytes} bytes")
    temp = settings.data_dir / "tmp" / f"{uuid.uuid4().hex}.h5ad"
    temp.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        result = preprocess_file(
            settings.data_dir / "samples" / parent_row["id"] / "sample.h5ad",
            parent_row["name"],
            json.loads(parent_row["summary"]).get("raw_layers") or [],
            payload,
            target_vocab,
            max_nnz=settings.max_preprocess_nnz,
            out=temp,
        )
        if payload.get("dry_run"):
            return result
        sample_id = _sha256_file(temp)[:16]
        return store_sample_file(
            settings,
            store,
            sample_id,
            temp,
            unique_display_name(store, result["name"], sample_id),  # the same content keeps its row
            "preprocessed",
            parent_sample_id=parent_row["id"],
            preprocessing=result["preprocessing"],
        )
    finally:
        temp.unlink(missing_ok=True)


def unique_display_name(store: Store, name: str, sample_id: str) -> str:
    """`name`, or `name (#k)` with the smallest k >= 2 that no other sample uses. The same sample keeps its name."""
    used = {
        row["name"]
        for row in store.all(
            "SELECT name FROM samples WHERE id != ? AND (name = ? OR name LIKE ?)", sample_id, name, f"{name} (#%)"
        )
    }
    if name not in used:
        return name
    k = 2
    while f"{name} (#{k})" in used:  # bounded: at most len(used) + 1 tries
        k += 1
    return f"{name} (#{k})"
