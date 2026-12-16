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


def synthetic_tissue(num_genes: int, num_cells: int = 128, seed: int = 0):
    """A tissue of 1 sample with random expressions and coordinates, for the warm-up pass.

    The density is 1 cell for each 78 square units, so a radius of 20 gives about 16 neighbors for each cell.
    128 cells on all the 18,289 genes of the cifm-v1-100m model need about 1 GB of GPU memory at the peak, in the
    deterministic mode too. 512 cells need 14 GB, and more than 23 GB in the deterministic mode.
    """
    import anndata
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.3, size=(num_cells, num_genes)).astype(np.float32)
    counts[counts.sum(axis=1) == 0, 0] = 1.0
    totals = counts.sum(axis=1, keepdims=True)
    expressions = np.log1p(counts / totals * 1e4).astype(np.float32)
    adata = anndata.AnnData(X=csr_matrix(expressions))
    side = 200.0 * (num_cells / 512) ** 0.5
    adata.obsm["spatial"] = rng.uniform(0.0, side, size=(num_cells, 2)).astype(np.float32)
    return adata
