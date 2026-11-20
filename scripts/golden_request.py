"""Send a fixed tissue of 1,000 cells to a running server and save the output of each task.

    python scripts/golden_request.py <port> <config.json of the model> <output prefix>

The tissue has 2,000 genes of the model's vocabulary, chosen with a fixed seed. Each output goes to
<prefix>.<task>. 1 JSON line for each task goes to stdout.
"""

import json
import sys
import time
import urllib.request

import anndata
import numpy as np
from scipy.sparse import csr_matrix

from singlomers_serve import tissue


def golden_tissue(config_path: str, num_cells: int = 1000, num_genes: int = 2000):
    with open(config_path) as file:
        vocabulary = [gene[0] for gene in json.load(file)["gene_vocabulary"]]
    rng = np.random.default_rng(1)
    genes = list(rng.choice(vocabulary, size=num_genes, replace=False))
    counts = rng.poisson(0.5, size=(num_cells, num_genes)).astype(np.float32)
    counts[counts.sum(axis=1) == 0, 0] = 1.0
    adata = anndata.AnnData(X=csr_matrix(np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)))
    adata.var_names = genes
    adata.obsm["spatial"] = rng.uniform(0.0, 300.0, (num_cells, 2)).astype(np.float32)
    return adata


def main(port: str, config_path: str, prefix: str, tasks=("embedding", "simulation")) -> None:
    body = tissue.write_h5ad(golden_tissue(config_path))
    query = "gene_key=index&radius=20&min_cells_per_sample=1"
    for task in tasks:
        start = time.perf_counter()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/tissue/{task}?{query}", data=body, headers={"content-type": tissue.H5AD}
        )
        with urllib.request.urlopen(request) as response:
            output = response.read()
            status = response.status
        with open(f"{prefix}.{task}", "wb") as file:
            file.write(output)
        seconds = round(time.perf_counter() - start, 3)
        print(json.dumps({"task": task, "status": status, "bytes": len(output), "seconds": seconds}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
