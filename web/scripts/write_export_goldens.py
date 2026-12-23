"""Write the golden files of the Go exports (server/internal/export/testdata).

    uv run python scripts/write_export_goldens.py

The Python functions are the reference, and the Go tests compare with their bytes. `hot/` has the objects of the hot
bucket, by key. `expected/` has the answers. tests/test_export_goldens.py fails when this script gives other bytes.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse

from singlomers_web.clamps import sample_genes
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
    obs = pd.DataFrame(index=[f"cell {i}" for i in range(6)])
    return anndata.AnnData(X=scipy.sparse.csr_matrix(x), obs=obs, var=var)


def sample_goldens(tmp: Path) -> dict[str, bytes]:
    adata, path = odd_sample(), tmp / "sample.h5ad"
    adata.write_h5ad(path)
    adata = anndata.read_h5ad(path)
    _, objects = build_sample_artifacts(adata, "gen/odd-gen")
    out = {f"hot/{key}": raw for key, raw in objects.items() if not key.endswith(".h5ad")}
    out["expected/sample_genes.json"] = dumps(
        {key: sample_genes(path, key) for key in ("index", "ensembl", "gene_names", "feature_name")}
    )
    return out


def goldens() -> dict[str, bytes]:
    """Each golden file by its path in testdata."""
    with tempfile.TemporaryDirectory() as tmp:
        return sample_goldens(Path(tmp))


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
