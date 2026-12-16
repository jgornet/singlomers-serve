"""Shared pytest fixtures for synthetic h5ad samples and test apps."""

from __future__ import annotations

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse


def make_h5ad(
    path: Path,
    *,
    cells: int = 24,
    genes: int = 8,
    raw_counts: bool = False,
    dense: bool = False,
    with_spatial: bool = True,
    spatial_cols: int = 2,
    ensembl_ids: bool = True,
    negative: bool = False,
    all_zero: bool = False,
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    if all_zero:
        arr = np.zeros((cells, genes), dtype=np.float32)
    elif raw_counts:
        arr = rng.integers(0, 12, size=(cells, genes)).astype(np.float32)
        arr[0, 0] = 5.0
    else:  # CP10K log1p, the scale that a run needs
        linear = rng.uniform(0.0, 5.0, size=(cells, genes))
        arr = np.log1p(linear / linear.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)
    if negative:
        arr[0, 0] = -1.0
    matrix = arr if dense else scipy.sparse.csr_matrix(arr)
    var_index = [f"ENSG{i:011d}" for i in range(genes)] if ensembl_ids else [f"GENE_{i}" for i in range(genes)]
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical([f"type_{i % 3}" for i in range(cells)]),
            "score": np.linspace(0.0, 1.0, cells, dtype=np.float32),
            "tissue": [f"section_{i % 2}" for i in range(cells)],
        },
        index=[f"cell_{i}" for i in range(cells)],
    )
    var = pd.DataFrame(
        {"symbol": [f"SYM{i}" for i in range(genes)]},
        index=pd.Index(var_index),
    )
    obsm = {}
    if with_spatial:
        obsm["spatial"] = rng.uniform(0.0, 500.0, size=(cells, spatial_cols)).astype(np.float32)
    adata = anndata.AnnData(X=matrix, obs=obs, var=var, obsm=obsm)
    adata.write_h5ad(path)
    return path


@pytest.fixture
def sample_h5ad(tmp_path: Path) -> Path:
    return make_h5ad(tmp_path / "sample.h5ad")
