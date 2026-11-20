"""A tiny seeded model and a tiny tissue. The tests run on the CPU."""

import numpy as np
import pytest
import torch

NUM_GENES = 16
NUM_CELLS = 200
GENES = [f"G{index}" for index in range(NUM_GENES)]


def make_tissue(num_cells: int = NUM_CELLS, seed: int = 0):
    import anndata
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.0, size=(num_cells, NUM_GENES)).astype(np.float32)
    counts[counts.sum(axis=1) == 0, 0] = 1.0
    expressions = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)
    adata = anndata.AnnData(X=csr_matrix(expressions))
    adata.var_names = GENES
    adata.obs["sample"] = np.where(np.arange(num_cells) % 2 == 0, "a", "b")
    adata.obs["label"] = np.where(rng.random(num_cells) < 0.5, "x", "y")
    adata.obsm["spatial"] = rng.uniform(0.0, 100.0, size=(num_cells, 2)).astype(np.float32)
    return adata


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    from singlomers import CIFMConfig, CIFMForMaskedCellModeling

    torch.manual_seed(0)
    config = CIFMConfig(
        num_genes=NUM_GENES,
        hidden_size=32,
        num_hidden_layers=2,
        num_mlp_layers=2,
        gene_vocabulary=[[gene] for gene in GENES],
    )
    model = CIFMForMaskedCellModeling(config).eval()
    directory = tmp_path_factory.mktemp("models") / "tiny-cifm"
    model.save_pretrained(directory)
    return directory


@pytest.fixture(scope="session")
def tissue_adata():
    return make_tissue()


@pytest.fixture(scope="session")
def classifier_path(model_dir, tissue_adata, tmp_path_factory):
    from singlomers import fit_tissue_classifier, pipeline, save_tissue_classifier

    from singlomers_serve.server import Server

    model = Server.load(model_dir, ["embedding"], "cpu").model
    embeddings = pipeline("microenvironment-embedding", model=model, device="cpu")(
        tissue_adata, sample_key="sample", radius=30.0, with_centre_cells=False, num_workers=0
    )
    classifier = fit_tissue_classifier(embeddings, tissue_adata.obs["label"].to_numpy())
    path = tmp_path_factory.mktemp("classifier") / "classifier.skops"
    save_tissue_classifier(classifier, path)
    return path
