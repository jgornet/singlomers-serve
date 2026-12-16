"""Run the 3 tasks of a singlomers-serve server on a public tumour and score what each task gives.

    python scripts/demo_tasks.py --model /models/cifm-v1-100m-data-v1-23m
    python scripts/demo_tasks.py --url http://127.0.0.1:8000
    INFERENCE_KEY=<key> python scripts/demo_tasks.py --token-factory cifm-v1-100m-data-v1-23m
    INFERENCE_KEY=<key> python scripts/demo_tasks.py --url https://<host>/v1/models/<logical model>

The data are the 10x Genomics Xenium FFPE human breast cancer sections of Janesick et al. 2023: 2 sections of 1
tumour, 313 genes, the position of each cell in micrometres, and a cell type for each cell. The script downloads
5 files, 44 MB. Section 1 is the reference: the script uses its cell types. Section 2 is the query: the script
sends no cell type of it to the server, and uses its cell types only to score.

| Task           | Use                                                  | Score on the query                      |
|----------------|------------------------------------------------------|-----------------------------------------|
| embedding      | Describe the neighbourhood of each cell              | R2 of the classes of the cells within   |
|                |                                                      | 50 um, from a linear model              |
| classification | Give the class at a position from its neighbours     | Accuracy against the cell type of 10x   |
| simulation     | Predict the expression of a cell from its neighbours | Pearson r with the measured expression  |

Each score has a control or a baseline beside it. The script exits with status 1 when a check fails.

The data have 1 row for each cell, because the model `cifm-v1-100m-data-v1-23m` reads cells that are about 20 um
apart. Its output for Visium spots, which are 100 um apart, has no relation to the measured expression.

With --model, the script starts a server on a free port. A server loads its classifier when it starts, so the
script starts the server again with the classifier that it fits.

With --url, the script uses an endpoint that runs: a server, or the path of a model on Switchyard, on any host. The
script appends `/v1/tissue/<task>` to the URL. When `INFERENCE_KEY` is set, each request has the header
`Authorization: Bearer <key>`, and the script sends the key only over HTTPS or to this machine. For a server
certificate of a private certificate authority, set `REQUESTS_CA_BUNDLE` to the CA file. Classification needs an
endpoint that was started with `--classifier <out>/classifier.skops`, the file of an earlier run.

With --token-factory, the script calls a Model with `engine: singlomers` of a Cedana Token Factory cluster through
its Switchyard, at `SWITCHYARD_URL` (default `http://127.0.0.1:30400`). `INFERENCE_KEY` is a key of the Secret
`tokenfactory-keys`. The script first checks that Switchyard lists the model as a pass-through model. A parked model
wakes on the first request. When Switchyard answers 503 with `Retry-After`, the script sends the request again. The
default tasks are embedding and simulation: a Model has no place for the file of a fitted classifier.
"""

import argparse
import io
import json
import os
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import anndata
import h5py
import numpy as np
import pandas as pd
import requests
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SECTION_URL = (
    "https://cf.10xgenomics.com/samples/xenium/1.0.1/"
    "Xenium_FFPE_Human_Breast_Cancer_{section}/Xenium_FFPE_Human_Breast_Cancer_{section}_{file}"
)
CELL_TYPES_URL = (
    "https://cdn.10xgenomics.com/raw/upload/v1695234604/Xenium%20Preview%20Data/Cell_Barcode_Type_Matrices.xlsx"
)
SECTIONS = {"Rep1": "Xenium R1 Fig1-5 (supervised)", "Rep2": "Xenium R2 Fig1-5 (supervised)"}
# The 20 cell types of 10x in 8 classes. The script does not use a cell with another type, such as "Unlabeled".
CLASS_OF = {
    "Invasive_Tumor": "Invasive tumour",
    "Prolif_Invasive_Tumor": "Invasive tumour",
    "DCIS_1": "DCIS",
    "DCIS_2": "DCIS",
    "Myoepi_ACTA2+": "Myoepithelial",
    "Myoepi_KRT15+": "Myoepithelial",
    "Stromal": "Stromal",
    "Perivascular-Like": "Stromal",
    "Endothelial": "Endothelial",
    "CD4+_T_Cells": "T cell",
    "CD8+_T_Cells": "T cell",
    "B_Cells": "B cell",
    "Macrophages_1": "Myeloid",
    "Macrophages_2": "Myeloid",
    "IRF7+_DCs": "Myeloid",
    "LAMP3+_DCs": "Myeloid",
    "Mast_Cells": "Myeloid",
}
CLASSES = sorted(set(CLASS_OF.values()))
TASKS = ("embedding", "simulation", "classification")
H5AD = "application/x-hdf5"
SPREADSHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELATIONSHIP = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

# The checks. Each one compares the server with a control that has less information.
MIN_R2_GAIN = 0.10  # embedding: R2 above the R2 of the expression of the cell alone
MIN_ACCURACY_GAIN = 0.10  # classification: accuracy above the share of the most frequent class
MIN_GENE_R = 0.15  # simulation: median Pearson r of a gene
MAX_CONTROL_GENE_R = 0.05  # simulation: the same, with the positions of the cells shuffled


class TaskFailed(Exception):
    """A request that the server refused."""

    def __init__(self, status: int | None, message: str):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status


# The data


def download(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    print(f"download {url}", flush=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(partial, "wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
    partial.rename(path)


def fetch(directory: Path) -> None:
    for section in SECTIONS:
        for file in ("cell_feature_matrix.h5", "cells.csv.gz"):
            download(SECTION_URL.format(section=section, file=file), directory / section / file)
    download(CELL_TYPES_URL, directory / "cell_types" / "Cell_Barcode_Type_Matrices.xlsx")


def read_cell_types(path: Path, sheet: str) -> dict[str, str]:
    """Read 1 sheet of the 10x workbook: the cell type of each cell ID. The standard library reads the file."""
    with zipfile.ZipFile(path) as archive:
        relationships = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.get("Id"): item.get("Target") for item in relationships}
        sheets = ElementTree.fromstring(archive.read("xl/workbook.xml")).iter(SPREADSHEET + "sheet")
        member = "xl/" + next(targets[item.get(RELATIONSHIP)] for item in sheets if item.get("name") == sheet)
        strings = [
            "".join(text.text or "" for text in item.iter(SPREADSHEET + "t"))
            for item in ElementTree.fromstring(archive.read("xl/sharedStrings.xml")).iter(SPREADSHEET + "si")
        ]
        rows = []
        with archive.open(member) as file:
            for _, row in ElementTree.iterparse(file):
                if row.tag != SPREADSHEET + "row":
                    continue
                values = [(cell.get("t"), cell.findtext(SPREADSHEET + "v")) for cell in row]
                rows.append([strings[int(value)] if kind == "s" else value for kind, value in values[:2]])
                row.clear()
    return dict(rows[1:])


def load_section(directory: Path, section: str, box: list[float], min_counts: int) -> anndata.AnnData:
    """Return the cells of a section that are in `box`, as the model reads them.

    `X` is `log1p` of the counts of a cell, normalized to 10,000. `var_names` are the Ensembl IDs.
    `obsm["spatial"]` has the positions in micrometres. `obs["class"]` is the class of a cell, or `""`.
    """
    with h5py.File(directory / section / "cell_feature_matrix.h5", "r") as file:
        group = file["matrix"]
        counts = csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]), shape=group["shape"][:])
        # The other features are control probes.
        is_gene = group["features/feature_type"][:] == b"Gene Expression"
        counts = counts.T.tocsr().astype(np.float64)[:, is_gene]
        cells = [cell.decode() for cell in group["barcodes"][:]]
        genes = [gene.decode() for gene in group["features/id"][:][is_gene]]
        symbols = [gene.decode() for gene in group["features/name"][:][is_gene]]
    table = pd.read_csv(directory / section / "cells.csv.gz", dtype={"cell_id": str}).set_index("cell_id").loc[cells]
    positions = table[["x_centroid", "y_centroid"]].to_numpy(np.float32)
    total = np.asarray(counts.sum(axis=1)).ravel()
    x, y = positions.T
    keep = (x >= box[0]) & (x < box[1]) & (y >= box[2]) & (y < box[3]) & (total >= min_counts)
    matrix = counts[keep].multiply(1e4 / total[keep, None]).tocsr()
    matrix.data = np.log1p(matrix.data)
    cell_types = read_cell_types(directory / "cell_types" / "Cell_Barcode_Type_Matrices.xlsx", SECTIONS[section])
    kept = [cell for cell, kept in zip(cells, keep, strict=True) if kept]
    adata = anndata.AnnData(
        X=matrix.astype(np.float32),
        obs=pd.DataFrame({"class": [CLASS_OF.get(cell_types.get(cell), "") for cell in kept]}, index=kept),
        var=pd.DataFrame({"symbol": symbols}, index=genes),
    )
    adata.obsm["spatial"] = positions[keep]
    return adata


# The requests


def to_h5ad(adata: anndata.AnnData) -> bytes:
    """The body of a request: the expression, the gene IDs and the positions. It has no cell type."""
    body = anndata.AnnData(X=csr_matrix(adata.X), var=pd.DataFrame(index=adata.var_names))
    body.obsm["spatial"] = adata.obsm["spatial"]
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        anndata.io.write_elem(file, "/", body)
    return buffer.getvalue()


def read_h5ad(data: bytes) -> anndata.AnnData:
    with h5py.File(io.BytesIO(data), "r") as file:
        return anndata.io.read_elem(file["/"])


class Client:
    """The task paths of an endpoint: a server, or a model on Switchyard, over HTTP or HTTPS."""

    def __init__(self, url: str, arguments: dict, timeout: float = 3600.0):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"the URL must be http:// or https:// with a host, got {url!r}")
        self.url = url.rstrip("/")
        self.arguments = {"gene_key": "index", "min_cells_per_sample": 1, **arguments}
        # A request on a restored model can wait for the restore, so the read timeout is long.
        self.timeout = (30.0, timeout)
        self.session = requests.Session()
        self.session.headers["content-type"] = H5AD
        if key := os.environ.get("INFERENCE_KEY"):
            if parts.scheme != "https" and parts.hostname not in ("127.0.0.1", "::1", "localhost"):
                raise ValueError(f"INFERENCE_KEY goes only over HTTPS or to this machine, not to {url}")
            self.session.headers["authorization"] = f"Bearer {key}"

    def post(self, task: str, adata: anndata.AnnData, **arguments) -> bytes:
        start = time.perf_counter()
        body = to_h5ad(adata)
        while True:
            try:
                response = self.session.post(
                    f"{self.url}/v1/tissue/{task}",
                    params={**self.arguments, **arguments},
                    data=body,
                    timeout=self.timeout,
                )
            except requests.RequestException as error:
                raise TaskFailed(None, f"{type(error).__name__}: {error}") from error
            # Switchyard answers 503 with Retry-After while a model it queued for is still waking.
            retry = response.headers.get("retry-after", "")
            waited = time.perf_counter() - start
            if response.status_code != 503 or not retry.isdigit() or waited + int(retry) > self.timeout[1]:
                break
            print(f"  {task}: 503 from the endpoint, again in {retry} s", flush=True)
            time.sleep(int(retry))
        if not response.ok:
            raise TaskFailed(response.status_code, response.text[:300])
        body = response.content
        seconds = time.perf_counter() - start
        print(f"  POST {task:14s} {adata.n_obs:6d} cells  {len(body) / 1e6:6.1f} MB out  {seconds:5.1f} s", flush=True)
        return body

    def embed(self, adata: anndata.AnnData, with_centre_cells: bool) -> np.ndarray:
        body = self.post("embedding", adata, with_centre_cells=str(with_centre_cells).lower())
        return np.load(io.BytesIO(body))


class LocalServer:
    """A singlomers-serve process on a free port of this machine."""

    def __init__(self, model: str, device: str | None, log: Path):
        self.model, self.device, self.log, self.process = model, device, log, None

    def start(self, tasks: list[str], classifier: Path | None = None) -> str:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        command = [sys.executable, "-m", "singlomers_serve.cli", "--model", self.model, "--host", "127.0.0.1"]
        command += ["--port", str(port), "--tasks", ",".join(tasks)]
        command += ["--device", self.device] if self.device else []
        command += ["--classifier", str(classifier)] if classifier else []
        print(f"start a server with the tasks {', '.join(tasks)}. The log is {self.log}", flush=True)
        with open(self.log, "ab") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        url = f"http://127.0.0.1:{port}"
        for _ in range(900):
            if self.process.poll() is not None:
                raise RuntimeError(f"the server stopped with status {self.process.returncode}. See {self.log}")
            try:
                if requests.get(f"{url}/v1/models", timeout=5).ok:
                    return url
            except requests.ConnectionError:
                pass
            time.sleep(1)
        raise RuntimeError(f"the server did not start to listen in 900 s. See {self.log}")

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


# The scores


def neighbours(adata: anndata.AnnData, radius: float) -> csr_matrix:
    """The cells within `radius` of each cell, as a matrix of 0 and 1. A cell is not its own neighbour."""
    pairs = cKDTree(adata.obsm["spatial"]).query_pairs(radius, output_type="ndarray")
    rows, columns = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    return coo_matrix((np.ones(rows.size, np.float32), (rows, columns)), shape=(adata.n_obs, adata.n_obs)).tocsr()


def neighbour_mean(adata: anndata.AnnData, radius: float, with_cell: bool = False) -> np.ndarray:
    """`log1p` of the mean normalized counts of the cells within `radius`. This is the baseline with no model."""
    graph = neighbours(adata, radius)
    counts = np.expm1(adata.X.toarray())
    number = np.asarray(graph.sum(axis=1)).ravel() + with_cell
    return np.log1p((graph @ counts + with_cell * counts) / np.maximum(number, 1)[:, None])


def composition(adata: anndata.AnnData, radius: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
    """The share of each class in the cells within `radius`, and the cells that have 5 such cells or more."""
    labels = adata.obs["class"].to_numpy()
    counts = neighbours(adata, radius) @ np.stack([labels == name for name in CLASSES], axis=1).astype(np.float32)
    total = counts.sum(axis=1)
    return counts / np.maximum(total, 1)[:, None], total >= 5


def gene_correlation(predicted: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """The Pearson r of each gene over the cells. A gene with 1 value in a matrix has no r."""
    predicted, measured = predicted - predicted.mean(axis=0), measured - measured.mean(axis=0)
    norm = np.sqrt((predicted**2).sum(axis=0) * (measured**2).sum(axis=0))
    return np.divide((predicted * measured).sum(axis=0), norm, out=np.full(norm.shape, np.nan), where=norm > 0)


def fit_classifier(features: np.ndarray, labels: np.ndarray):
    """Fit a logistic regression on scaled features.

    The SGD classifier of `singlomers.fit_tissue_classifier()` reads features that are not scaled. On these data
    its accuracy changes with its seed, from 0.50 to 0.69 for 5 seeds.
    """
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)).fit(features, labels)


def run_embedding(client: Client, reference, query, radius: float, panels: list) -> dict:
    """A linear model reads the classes of the cells near a cell from the embedding of the cell."""
    embeddings = {name: client.embed(adata, True) for name, adata in (("reference", reference), ("query", query))}
    assert embeddings["query"].shape[0] == query.n_obs and np.isfinite(embeddings["query"]).all()
    target, known = composition(reference)
    query_target, query_known = composition(query)
    field = 2 * radius  # 2 hops of the graph
    features = {
        "embedding": (embeddings["reference"], embeddings["query"]),
        "expression of the cell": (reference.X.toarray(), query.X.toarray()),
        f"mean expression within {field:.0f} um": (
            neighbour_mean(reference, field, True),
            neighbour_mean(query, field, True),
        ),
    }
    scores = {}
    for name, (fit, test) in features.items():
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(fit[known], target[known])
        prediction = model.predict(test)
        # A class that is rare in the query has almost no variance, so each class counts by its variance.
        r2 = r2_score(query_target[query_known], prediction[query_known], multioutput="variance_weighted")
        scores[name] = float(r2)
        if name == "embedding":
            tumour = CLASSES.index("Invasive tumour")
            panels.append(("Invasive tumour cells within 50 um", query_target[:, tumour]))
            panels.append(("The same, read from the embedding", np.clip(prediction[:, tumour], 0, 1)))
    passed = scores["embedding"] >= scores["expression of the cell"] + MIN_R2_GAIN
    return {
        "task": "embedding",
        "score": "R2 of the share of each class in the cells within 50 um",
        "cells": int(query_known.sum()),
        "hidden_size": int(embeddings["query"].shape[1]),
        "scores": scores,
        "check": f"embedding >= expression of the cell + {MIN_R2_GAIN}",
        "passed": bool(passed),
    }


def run_simulation(client: Client, query, radius: float, panels: list) -> dict:
    """The server predicts each cell from its neighbours. The prediction is compared with the measured cell."""
    output = read_h5ad(client.post("simulation", query))
    assert output.n_obs == query.n_obs and list(output.var_names) == list(query.var_names)
    shuffled = query.copy()
    shuffled.obsm["spatial"] = query.obsm["spatial"][np.random.default_rng(0).permutation(query.n_obs)]
    measured = query.X.toarray()
    matrices = {
        "server": (output.X.toarray(), query),
        "server, positions shuffled": (read_h5ad(client.post("simulation", shuffled)).X.toarray(), shuffled),
        "mean of the neighbours": (neighbour_mean(query, radius), query),
    }
    scores = {}
    for name, (predicted, tissue) in matrices.items():
        # A cell with no neighbour has nothing to be predicted from.
        cells = np.asarray(neighbours(tissue, radius).sum(axis=1)).ravel() > 0
        by_gene = gene_correlation(predicted[cells], measured[cells])
        by_cell = gene_correlation(predicted[cells].T, measured[cells].T)
        scores[name] = {"gene_r": float(np.nanmedian(by_gene)), "cell_r": float(np.nanmedian(by_cell))}
        if name == "server":
            gene = list(query.var["symbol"]).index("ERBB2") if "ERBB2" in set(query.var["symbol"]) else 0
            symbol = query.var["symbol"].iloc[gene]
            panels.append((f"{symbol}, measured", measured[:, gene]))
            panels.append((f"{symbol}, predicted from the neighbours (r = {by_gene[gene]:.2f})", predicted[:, gene]))
            cells_scored = int(cells.sum())
    passed = (
        scores["server"]["gene_r"] >= MIN_GENE_R
        and scores["server, positions shuffled"]["gene_r"] <= MAX_CONTROL_GENE_R
    )
    return {
        "task": "simulation",
        "score": "median Pearson r of a gene over the cells, and of a cell over the genes",
        "cells": cells_scored,
        "genes": query.n_vars,
        "scores": scores,
        "check": f"server gene_r >= {MIN_GENE_R} and shuffled gene_r <= {MAX_CONTROL_GENE_R}",
        "passed": bool(passed),
    }


def fit_and_save_classifier(client: Client, reference, path: Path) -> None:
    """Fit the classifier on the reference: the embeddings with the centre cells masked, and the classes."""
    import skops.io

    embeddings = client.embed(reference, False)
    known = reference.obs["class"].to_numpy() != ""
    classifier = fit_classifier(embeddings[known], reference.obs["class"].to_numpy()[known].astype(str))
    skops.io.dump(classifier, path)
    print(
        f"  the classifier of {int(known.sum())} reference cells and {len(classifier.classes_)} classes is {path}",
        flush=True,
    )


def run_classification(client: Client, reference, query, radius: float, panels: list) -> dict:
    """The server gives the class of each query cell from its neighbours. The classes of 10x score it."""
    output = json.loads(client.post("classification", query))
    if set(output["labels"]) != set(CLASSES):
        raise TaskFailed(409, f"the classifier of the server has other classes: {output['labels'][:8]}")
    predicted = np.asarray(output["labels"])[np.argmax(np.asarray(output["scores"]), axis=1)]
    labels = query.obs["class"].to_numpy().astype(str)
    known = labels != ""
    reference_labels = reference.obs["class"].to_numpy().astype(str)
    reference_known = reference_labels != ""
    baseline = fit_classifier(neighbour_mean(reference, radius)[reference_known], reference_labels[reference_known])
    predictions = {
        "server": predicted[known],
        "classifier on the mean of the neighbours": baseline.predict(neighbour_mean(query, radius)[known]),
        "most frequent class": np.full(known.sum(), pd.Series(reference_labels[reference_known]).mode()[0]),
    }
    scores = {
        name: {
            "accuracy": float(accuracy_score(labels[known], prediction)),
            "macro_f1": float(f1_score(labels[known], prediction, average="macro", zero_division=0)),
        }
        for name, prediction in predictions.items()
    }
    panels.append(("Class of 10x", labels))
    panels.append((f"Class from the neighbours (accuracy {scores['server']['accuracy']:.2f})", predicted))
    passed = scores["server"]["accuracy"] >= scores["most frequent class"]["accuracy"] + MIN_ACCURACY_GAIN
    return {
        "task": "classification",
        "score": f"the {len(CLASSES)} classes of the query cells",
        "cells": int(known.sum()),
        "scores": scores,
        "check": f"server accuracy >= most frequent class + {MIN_ACCURACY_GAIN}",
        "passed": bool(passed),
    }


def draw(panels: list, query: anndata.AnnData, path: Path) -> None:
    """Draw each result on the positions of the query cells."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = query.obsm["spatial"].T
    columns = 2
    rows = -(-len(panels) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(7 * columns, 6 * rows), squeeze=False)
    colours = dict(zip(CLASSES, plt.get_cmap("tab10").colors, strict=False))
    for axis, (title, values) in zip(axes.ravel(), panels, strict=False):
        if values.dtype.kind in "US":
            axis.scatter(x, y, s=1.5, c=[colours.get(value, (0.85, 0.85, 0.85)) for value in values], linewidths=0)
            marker = {"marker": "o", "linestyle": ""}
            handles = [plt.Line2D([], [], color=colours[name], label=name, **marker) for name in CLASSES]
            axis.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.9)
        else:
            points = axis.scatter(x, y, s=1.5, c=values, cmap="viridis", linewidths=0)
            figure.colorbar(points, ax=axis, shrink=0.7)
        axis.set_title(title)
        axis.set_aspect("equal")
        axis.invert_yaxis()
        axis.set_xlabel("um")
    for axis in axes.ravel()[len(panels) :]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def report(results: list[dict]) -> None:
    for result in results:
        if "scores" not in result:
            print(f"\n{result['task']}: FAILED\n  {result['error']}")
            continue
        state = "PASS" if result["passed"] else "FAIL"
        print(f"\n{result['task']}: {state}  ({result['cells']} cells, {result['score']})")
        for name, score in result["scores"].items():
            values = score if isinstance(score, dict) else {"R2": score}
            print(f"  {name:42s}" + "  ".join(f"{key} {value:6.3f}" for key, value in values.items()))
        print(f"  check: {result['check']}")


def token_factory_url(model: str) -> str:
    """The Switchyard path of `model`, after a check that Switchyard forwards requests for it."""
    switchyard = os.environ.get("SWITCHYARD_URL", "http://127.0.0.1:30400").rstrip("/")
    key = os.environ.get("INFERENCE_KEY")
    if not key:
        raise ValueError("set INFERENCE_KEY to a key of the Workload")
    try:
        listed = (
            requests.get(f"{switchyard}/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
            .json()
            .get("data", [])
        )
    except (requests.RequestException, ValueError) as error:
        raise ValueError(f"no model list from Switchyard at {switchyard}: {error}") from error
    kinds = {entry.get("id"): entry.get("api_kind") for entry in listed}
    if model not in kinds:
        raise ValueError(f"Switchyard at {switchyard} does not list {model}. Apply its Model, or set SWITCHYARD_URL")
    if kinds[model] != "http":
        raise ValueError(f"{model} is a chat model on Switchyard, not a singlomers Model")
    return f"{switchyard}/v1/models/{model}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--model", help="Directory of a saved singlomers model. The script starts a server.")
    target.add_argument("--url", help="An http:// or https:// endpoint: a server, or a model on Switchyard.")
    target.add_argument(
        "--token-factory", metavar="MODEL",
        help="The logical model of a singlomers Model on a Token Factory cluster, called through its Switchyard.",
    )  # fmt: skip
    parser.add_argument("--tasks", help="Comma-separated tasks. The default is all, or embedding and simulation.")
    parser.add_argument("--data", default="~/.cache/singlomers-serve/demo-data", help="Directory of the downloads.")
    parser.add_argument("--out", default="~/.cache/singlomers-serve/demo-out", help="Directory of the results.")
    parser.add_argument(
        "--box", type=float, nargs=4, default=[1000, 3000, 1000, 3000], metavar=("X0", "X1", "Y0", "Y1"),
        help="The part of each section to use, in micrometres.",
    )  # fmt: skip
    parser.add_argument("--min-counts", type=int, default=20, help="A cell with fewer counts is left out.")
    parser.add_argument("--radius", type=float, default=20.0, help="The radius of the graph, in micrometres.")
    parser.add_argument("--cells-per-batch", type=int, help="The centre cells of a model call.")
    parser.add_argument("--device", help="The device of the server that the script starts.")
    parser.add_argument("--timeout", type=float, default=3600.0, help="The read timeout of a request, in seconds.")
    args = parser.parse_args()
    if args.token_factory:
        try:
            args.url = token_factory_url(args.token_factory)
        except ValueError as error:
            parser.error(str(error))
        if args.tasks and "classification" in args.tasks.split(","):
            parser.error("a Token Factory Model has no fitted classifier: use the tasks embedding and simulation")
    default = [task for task in TASKS if not (args.token_factory and task == "classification")]
    tasks = [task for task in (args.tasks or ",".join(default)).split(",") if task]
    if unknown := sorted(set(tasks) - set(TASKS)):
        parser.error(f"unknown tasks {unknown}. The tasks are {list(TASKS)}")
    arguments = {"radius": args.radius}
    if args.cells_per_batch:
        arguments["cells_per_batch"] = args.cells_per_batch
    try:
        client = Client(args.url, arguments, args.timeout) if args.url else None
    except ValueError as error:
        parser.error(str(error))

    data, out = Path(args.data).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    fetch(data)
    reference = load_section(data, "Rep1", args.box, args.min_counts)
    query = load_section(data, "Rep2", args.box, args.min_counts)
    for name, adata in (("reference", reference), ("query", query)):
        known = int((adata.obs["class"] != "").sum())
        print(f"{name}: {adata.n_obs} cells, {adata.n_vars} genes, {known} cells with a class", flush=True)

    classifier = out / "classifier.skops"
    server = LocalServer(args.model, args.device, out / "server.log") if args.model else None
    runs = {
        "embedding": lambda: run_embedding(client, reference, query, args.radius, panels),
        "simulation": lambda: run_simulation(client, query, args.radius, panels),
        "classification": lambda: run_classification(client, reference, query, args.radius, panels),
    }
    results, panels = [], []
    try:
        # The fit of the classifier needs the embedding task, so the first server always has it.
        first = sorted({"embedding", *tasks} - {"classification"})
        if server:
            client = Client(server.start(first), arguments, args.timeout)
        for task in tasks:
            try:
                if task == "classification":
                    fit_and_save_classifier(client, reference, classifier)
                    if server:
                        server.stop()
                        client = Client(server.start(["classification"], classifier), arguments, args.timeout)
                results.append(runs[task]())
            except TaskFailed as error:
                needs_classifier = task == "classification" and error.status in (404, 409)
                hint = f" Start the server with --classifier {classifier}." if needs_classifier else ""
                results.append({"task": task, "error": f"{error}.{hint}", "passed": False})
    finally:
        if server:
            server.stop()

    report(results)
    summary = {"box": args.box, "radius": args.radius, "results": results}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    if panels:
        draw(panels, query, out / "query.png")
    print(f"\nThe results are in {out}/results.json" + (f" and {out}/query.png" if panels else ""))
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
