"""Xenium archive extraction and conversion to AnnData."""

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import stat
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

from singlomers_web.samples import BadSample, TooLarge, format_sample, store_sample_file
from singlomers_web.settings import Settings
from singlomers_web.store import Store

MEMBERS = ("cell_feature_matrix.h5", "cells.csv.gz")


def copy_limited(source, target: Path, budget: int) -> tuple[int, str]:
    """Copy a stream to a new file. Return (bytes, sha256). Raise TooLarge after `budget` bytes."""
    size = 0
    digest = hashlib.sha256()
    with open(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        while chunk := source.read(1 << 20):
            size += len(chunk)
            if size > budget:
                raise TooLarge("the 2 files of the archive are larger than the upload limit")
            digest.update(chunk)
            file.write(chunk)
    return size, digest.hexdigest()


def members(archive: Path, out: Path, limit: int) -> tuple[dict[str, Path], dict[str, str]]:
    """Copy the 2 files of a Xenium directory from a zip or tar archive into `out`."""
    found: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    used = 0

    def take(name: str, open_member) -> None:
        nonlocal used
        base = PurePosixPath(name.replace("\\", "/")).name
        if base not in MEMBERS:
            return  # an image or a transcript table: not read
        if base in found:
            raise BadSample(f"the archive has 2 files with the name {base}. It has more than 1 section")
        with open_member() as source:
            written, sha = copy_limited(source, out / base, limit - used)  # target never has a path of the archive
            used += written
            hashes[base] = sha
        found[base] = out / base

    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as bundle:
                for info in bundle.infolist():
                    mode = info.external_attr >> 16
                    if info.is_dir() or stat.S_ISLNK(mode):
                        continue
                    take(info.filename, lambda info=info: bundle.open(info))
        else:
            with tarfile.open(archive, "r:*") as bundle:
                for info in bundle:
                    if info.isfile():
                        take(info.name, lambda info=info: bundle.extractfile(info))
    except (zipfile.BadZipFile, tarfile.TarError, EOFError, OSError) as error:
        raise BadSample(f"the upload is not a zip or tar archive: {error}") from error
    missing = [name for name in MEMBERS if name not in found]
    if missing:
        raise BadSample(
            f"the archive has no {' and no '.join(missing)}. A Xenium directory has {MEMBERS[0]} and {MEMBERS[1]}"
        )
    return found, hashes


def convert(files: dict[str, Path], min_counts: int) -> tuple[anndata.AnnData, dict]:
    """The sample of a Xenium directory, as load_section() of scripts/demo_tasks.py reads it, with raw counts."""
    try:
        with h5py.File(files["cell_feature_matrix.h5"], "r") as file:
            group = file["matrix"]
            counts = csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]), shape=group["shape"][:])
            is_gene = group["features/feature_type"][:] == b"Gene Expression"  # the others are control probes
            counts = counts.T.tocsr()[:, is_gene]
            cells = [cell.decode() for cell in group["barcodes"][:]]
            genes = [gene.decode() for gene in group["features/id"][:][is_gene]]
            symbols = [gene.decode() for gene in group["features/name"][:][is_gene]]
        table = pd.read_csv(files["cells.csv.gz"], dtype={"cell_id": str}).set_index("cell_id")
    except (OSError, KeyError, ValueError) as error:
        raise BadSample(f"cannot read the Xenium files: {type(error).__name__}: {error}") from error
    absent = [name for name in ("x_centroid", "y_centroid") if name not in table.columns]
    if absent:
        raise BadSample(f"cells.csv.gz has no column {' and no column '.join(absent)}")
    unknown = sum(1 for cell in cells if cell not in table.index)
    if unknown or not table.index.is_unique:
        raise BadSample(f"cells.csv.gz does not have 1 row for each cell of the matrix: {unknown} cells have no row")
    table = table.loc[cells]
    total = np.asarray(counts.sum(axis=1)).ravel()
    keep = total >= min_counts
    if not keep.any():
        raise BadSample(f"no cell has {min_counts} counts or more")
    adata = anndata.AnnData(
        X=counts[keep].astype(np.float32).tocsr(),
        obs=table.loc[keep].drop(columns=["x_centroid", "y_centroid"]),
        var=pd.DataFrame({"symbol": symbols}, index=genes),
    )
    adata.obsm["spatial"] = table[["x_centroid", "y_centroid"]].to_numpy(np.float32)[keep]
    conversion = {
        "min_counts": min_counts,
        "cells_before": len(cells),
        "cells": int(keep.sum()),
        "features_left_out": int((~is_gene).sum()),
    }
    return adata, conversion


def convert_archive(
    archive: Path, work: Path, limit: int, min_counts: int, known: Callable[[str], bool] | None = None
) -> tuple[str, Path, dict | None]:
    """Extract and convert a Xenium archive in the directory `work`, with no Store.

    Return (the SHA-256 of the content and of `min_counts`, the .h5ad file, the conversion). When `known` accepts the
    SHA-256, the sample exists already: there is no file, and the conversion is None.
    """
    files, hashes = members(archive, work, limit)
    sha = hashlib.sha256(f"{hashes[MEMBERS[0]]}:{hashes[MEMBERS[1]]}:{min_counts}".encode()).hexdigest()
    converted = work / "converted.h5ad"
    if known is not None and known(sha):
        return sha, converted, None
    adata, conversion = convert(files, min_counts)
    adata.write_h5ad(converted)
    os.chmod(converted, 0o600)
    return sha, converted, conversion


def add_xenium(settings: Settings, store: Store, archive: Path, sha: str, name: str, min_counts: int) -> dict:
    """Extract, convert, deduplicate, and store a Xenium archive."""

    def existing(content: str) -> dict | None:
        return store.one("SELECT * FROM samples WHERE id = ?", content[:16])

    work = settings.data_dir / "tmp" / f"xenium-{secrets.token_hex(8)}"
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        content, converted, conversion = convert_archive(
            archive, work, settings.max_upload_bytes, min_counts, lambda content: existing(content) is not None
        )
        if conversion is None:
            return format_sample(store, existing(content))
        return store_sample_file(settings, store, content[:16], converted, name, source="xenium", conversion=conversion)
    finally:
        shutil.rmtree(work, ignore_errors=True)
