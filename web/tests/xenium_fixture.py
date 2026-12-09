"""Synthetic Xenium directory and archive builders for tests."""

from __future__ import annotations

import gzip
import io
import tarfile
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix


def write_xenium_dir(directory: Path, *, cells: int = 16, genes: int = 6, controls: int = 2) -> Path:
    """Create synthetic cell_feature_matrix.h5 and cells.csv.gz matching 10x Xenium layout."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    counts = rng.integers(1, 12, size=(cells, genes)).astype(np.int32)
    # First 3 cells have low counts (< 20), remaining cells have >= 20 total counts.
    counts[:3, :] = 1
    counts[3:, :] = np.maximum(counts[3:, :], 5)
    ctrl_counts = rng.integers(0, 3, size=(cells, controls)).astype(np.int32)
    full = np.hstack([counts, ctrl_counts])
    # 10x stores features x barcodes as CSC.
    mat = csc_matrix(full.T)

    barcodes = np.array([f"cell_{i}".encode() for i in range(cells)])
    feat_ids = np.array(
        [f"ENSG{i:011d}".encode() for i in range(genes)] + [f"CTRL_{i}".encode() for i in range(controls)]
    )
    feat_names = np.array(
        [f"GENE{i}".encode() for i in range(genes)] + [f"NegCtrl{i}".encode() for i in range(controls)]
    )
    feat_types = np.array([b"Gene Expression"] * genes + [b"Negative Control Probe"] * controls)

    with h5py.File(directory / "cell_feature_matrix.h5", "w") as h5:
        grp = h5.create_group("matrix")
        grp.create_dataset("data", data=mat.data)
        grp.create_dataset("indices", data=mat.indices)
        grp.create_dataset("indptr", data=mat.indptr)
        grp.create_dataset("shape", data=np.array(mat.shape, dtype=np.int64))
        grp.create_dataset("barcodes", data=barcodes)
        fgrp = grp.create_group("features")
        fgrp.create_dataset("id", data=feat_ids)
        fgrp.create_dataset("name", data=feat_names)
        fgrp.create_dataset("feature_type", data=feat_types)

    table = pd.DataFrame(
        {
            "cell_id": [f"cell_{i}" for i in range(cells)],
            "x_centroid": np.linspace(10.0, 400.0, cells, dtype=np.float32),
            "y_centroid": np.linspace(20.0, 300.0, cells, dtype=np.float32),
            "transcript_counts": counts.sum(axis=1),
            "cell_area": np.full(cells, 45.5, dtype=np.float32),
        }
    )
    with gzip.open(directory / "cells.csv.gz", "wt", encoding="utf-8") as gz:
        table.to_csv(gz, index=False)
    return directory


def pack_zip(src_dir: Path, out: Path, prefix: str = "xenium") -> Path:
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ("cell_feature_matrix.h5", "cells.csv.gz"):
            zf.write(src_dir / name, f"{prefix}/{name}")
        zf.writestr(f"{prefix}/morphology.ome.tif", b"ignored-image-bytes")
    return out


def pack_tar(src_dir: Path, out: Path, *, gz: bool = False, prefix: str = "nested/xenium") -> Path:
    mode = "w:gz" if gz else "w"
    with tarfile.open(out, mode) as tf:
        for name in ("cell_feature_matrix.h5", "cells.csv.gz"):
            tf.add(src_dir / name, arcname=f"{prefix}/{name}")
        extra = tarfile.TarInfo(f"{prefix}/transcripts.parquet")
        data = b"ignored-transcripts"
        extra.size = len(data)
        tf.addfile(extra, io.BytesIO(data))
    return out
