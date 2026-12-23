"""Write the golden files of the Go exports (server/internal/export/testdata).

    uv run python scripts/write_export_goldens.py

The Python functions are the reference, and the Go tests compare with their bytes. `hot/` has the objects of the hot
bucket, by key. `expected/` has the answers. tests/test_export_goldens.py fails when this script gives other bytes.
"""

from __future__ import annotations

import base64
import json
import sys
import tempfile
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse

from singlomers_web.clamps import sample_genes
from singlomers_web.runs import ARGUMENTS, TASK_ARGUMENTS
from singlomers_web.samples import format_sample, sample_column, summarize, write_csc
from singlomers_web.worker_cli import build_sample_artifacts

TESTDATA = Path(__file__).resolve().parents[2] / "server" / "internal" / "export" / "testdata"


def dumps(value: object) -> bytes:
    return (json.dumps(value, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode()


def odd_sample() -> anndata.AnnData:
    """6 cells and 5 genes with each form of a name and of a missing value."""
    x = np.array(
        [[0, 1.5, 0, 0, 2], [0, 0, 0, 3, 0], [1, 0, 0, 0, 0.25], [0, 2, 0, 0, 0], [0.1, 0, 0, 7, 0], [0, 0, 0, 0, 1]],
        dtype=np.float32,
    )
    var = pd.DataFrame(
        {
            "ensembl": ["ENSG1", "ENSG2", "ENSG2", "ENSG4", "ENSG5"],  # an ID that repeats
            "gene_names": pd.Categorical(["TP53", "MALAT1", "MALAT1", np.nan, ""]),
            "feature_name": ["not", "the", "first", "symbol", "column"],
        },
        index=["g1", "g2", "g3", "g/4", "g:5"],
    )
    obs = pd.DataFrame(
        {
            "x": [9, 8, 7, 6, 5, 4],  # not the coordinate
            "a score": np.array([0.1, 2, -3.5, 1e-7, 123456.789, np.nan]),
            "layer": pd.Categorical(["L2", "L1", "L3", "L1", "L2", "L3"], categories=["L3", "L1", "L2"]),
            "type": pd.Categorical(["T", np.nan, "B", "T", np.nan, "B"]),
            "none": pd.Categorical([np.nan] * 6, categories=["never"]),
            "tumour": [True, False, True, True, False, False],
        },
        index=[f"cell {i}" for i in range(6)],
    )
    obsm = {
        "X_umap": np.arange(12, dtype=np.float32).reshape(6, 2),
        "spatial": np.linspace(-1, 1, 18).reshape(6, 3),
    }
    return anndata.AnnData(X=scipy.sparse.csr_matrix(x), obs=obs, var=var, obsm=obsm)


class OneRow:
    """The part of Store that format_sample() uses: the number of runs."""

    def one(self, *_: object) -> dict:
        return {"n": 2}


def sample_rows(path: Path) -> list[dict]:
    """Rows of the table samples with the object of format_sample()."""
    base = {"name": "odd.h5ad", "source": "h5ad", "bytes": 1234, "cells": 6, "genes": 5, "conversion": None}
    base |= {"created_at": "2026-12-01T10:00:00+00:00", "parent_sample_id": None, "preprocessing": None}
    base["summary"] = json.dumps(summarize(path))
    old = {"checks": [{"check": "normalization", "level": "warning", "message": "raw"}], "preview": []}
    broken = {"checks": [{"code": "nan", "level": "error"}], "detected_scale": "log1p_cp10k", "preview": [[1.5, 2.0]]}
    rows = [
        base | {"id": "odd"},
        base | {"id": "old", "summary": json.dumps(old)},
        base | {"id": "broken", "summary": json.dumps(broken)},
        base
        | {
            "id": "derived",
            "source": "preprocessed",
            "summary": json.dumps({"checks": [], "detected_scale": "log1p_cp10k_subset", "preview": []}),
            "parent_sample_id": "odd",
            "preprocessing": json.dumps({"preset": "default", "report": {"cells_after": 6}}),
            "conversion": json.dumps({"min_counts": 20, "cells_read": 9}),
        },
    ]
    return [{"row": row, "sample": format_sample(OneRow(), row)} for row in rows]


def sample_columns(directory: Path) -> dict[str, str]:
    """The bytes of sample_column() by the query of the route."""
    names = ["x", "y", "obs:x", "obs:a score", "obs:layer", "obs:type", "obs:none", "obs:tumour"]
    names += ["gene:g1", "gene:g2", "gene:g3", "gene:g/4", "gene:g:5"]
    queries = [(name, key) for name in names for key in ([None, "X_umap"] if name in ("x", "y") else [None])]
    return {
        name + (f"?coordinates_key={key}" if key else ""): base64.b64encode(
            sample_column(directory, name, key or "spatial")
        ).decode()
        for name, key in queries
    }


def sample_goldens(tmp: Path) -> dict[str, bytes]:
    adata, path = odd_sample(), tmp / "sample.h5ad"
    adata.write_h5ad(path)
    adata = anndata.read_h5ad(path)
    _, objects = build_sample_artifacts(adata, "gen/odd-gen")
    out = {f"hot/{key}": raw for key, raw in objects.items() if not key.endswith(".h5ad")}
    out["expected/sample_genes.json"] = dumps(
        {key: sample_genes(path, key) for key in ("index", "ensembl", "gene_names", "feature_name")}
    )
    write_csc(tmp / "columns" / "X.csc", adata.X)
    out["expected/sample_columns.json"] = dumps(sample_columns(tmp))
    out["expected/sample_rows.json"] = dumps(sample_rows(path))
    return out


def argument_types() -> dict:
    """The answer of /api/config for the arguments of a run."""
    return {
        "arguments": {name: kind.__name__ for name, kind in ARGUMENTS.items()},
        "task_arguments": {
            task: {n: kind.__name__ for n, kind in args.items()} for task, args in TASK_ARGUMENTS.items()
        },
    }


def goldens() -> dict[str, bytes]:
    """Each golden file by its path in testdata."""
    with tempfile.TemporaryDirectory() as tmp:
        out = sample_goldens(Path(tmp))
    out["expected/argument_types.json"] = dumps(argument_types())
    return out


def main() -> None:
    files = goldens()
    for path in sorted(TESTDATA.rglob("*")):
        if path.is_file() and path.relative_to(TESTDATA).as_posix() not in files:
            path.unlink()
    for name, raw in files.items():
        path = TESTDATA / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    print(f"{len(files)} files in {TESTDATA}", file=sys.stderr)


if __name__ == "__main__":
    main()
