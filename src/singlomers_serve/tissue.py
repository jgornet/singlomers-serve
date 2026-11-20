"""Conversion between HTTP bodies and the objects of the pipelines, in memory."""

import io

import numpy as np

H5AD = "application/x-hdf5"
NPY = "application/x-npy"


def read_h5ad(data: bytes):
    """Read an h5ad file from bytes. No file is written."""
    import anndata
    import h5py

    with h5py.File(io.BytesIO(data), "r") as file:
        return anndata.io.read_elem(file["/"])


def write_h5ad(adata) -> bytes:
    """Write an `AnnData` as h5ad bytes. No file is written."""
    import anndata
    import h5py

    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        anndata.io.write_elem(file, "/", adata)
    return buffer.getvalue()


def write_npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def synthetic_tissue(num_genes: int, num_cells: int = 512, seed: int = 0):
    """A tissue of 1 sample with random expressions and coordinates, for the warm-up pass.

    The cells are on a square of 200 x 200 units, so a radius of 20 gives about 16 neighbors for each cell.
    """
    import anndata
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.3, size=(num_cells, num_genes)).astype(np.float32)
    counts[counts.sum(axis=1) == 0, 0] = 1.0
    totals = counts.sum(axis=1, keepdims=True)
    expressions = np.log1p(counts / totals * 1e4).astype(np.float32)
    adata = anndata.AnnData(X=csr_matrix(expressions))
    adata.obsm["spatial"] = rng.uniform(0.0, 200.0, size=(num_cells, 2)).astype(np.float32)
    return adata
