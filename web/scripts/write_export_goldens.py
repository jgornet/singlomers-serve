"""Write the golden files of the Go exports (server/internal/export/testdata).

    uv run python scripts/write_export_goldens.py

The Python functions are the reference, and the Go tests compare with their bytes. `hot/` has the objects of the hot
bucket, by key. `rows.json` has the rows of the database. `expected/` has the answers. tests/test_export_goldens.py
fails when this script gives other bytes.
"""

from __future__ import annotations

import base64
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse

from singlomers_web.app import _iter_table_csv
from singlomers_web.batch_derive import compare_batch_classification_obs, gene_leaderboard
from singlomers_web.batches import download_name, iter_batch_summary_csv, iter_batch_table_csv
from singlomers_web.clamps import sample_genes
from singlomers_web.derive import compare_classification_obs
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
        index=["cell 0", "c,1", 'c"2"', " c3 ", "c\n4", "zelle_ä5"],
    )
    obsm = {
        "X_umap": np.arange(12, dtype=np.float32).reshape(6, 2),
        "spatial": np.linspace(-1, 1, 18).reshape(6, 3),
    }
    return anndata.AnnData(X=scipy.sparse.csr_matrix(x), obs=obs, var=var, obsm=obsm)


def cohort_samples() -> dict[str, anndata.AnnData]:
    """The members of the batches. `two` has other genes, and `three` has no column `type`."""
    two = anndata.AnnData(
        X=scipy.sparse.csr_matrix(np.array([[1, 0, 2], [0, 0, 1], [3, 0, 0], [0, 0, 0], [0.5, 0, 4]], np.float32)),
        obs=pd.DataFrame(
            {"type": ["B", "T", "T", "B", "NK"], "tumour": [True, True, False, False, True], "section": list("aabbb")},
            index=[f"b{i}" for i in range(5)],
        ),
        var=pd.DataFrame({"symbol": ["TP53", "MALAT1", "SOX2"]}, index=["g1", "g3", "g9"]),
        obsm={"spatial": np.array([[0, 0], [1.25, 2], [3, 1e5], [-4, 0.00005], [7, 8]], np.float32)},
    )
    three = anndata.AnnData(
        X=scipy.sparse.csr_matrix(np.eye(4, 2, dtype=np.float32)),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame(index=["g2", "g1"]),
        obsm={"spatial": np.arange(8, dtype=np.float32).reshape(4, 2) / 3},
    )
    return {"odd": odd_sample(), "two": two, "three": three}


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


def sample_goldens(directory: Path) -> dict[str, bytes]:
    path = directory / "sample.h5ad"
    return {
        "expected/sample_genes.json": dumps(
            {key: sample_genes(path, key) for key in ("index", "ensembl", "gene_names", "feature_name")}
        ),
        "expected/sample_columns.json": dumps(sample_columns(directory)),
        "expected/sample_rows.json": dumps(sample_rows(path)),
    }


LABELS = ["B", "T", 'T, "naive"']


class World:
    """1 data directory of the FastAPI application, with the same files as objects of the hot bucket.

    Run r is member (r - 1) % 3 of batch (r + 2) // 3: 1 to 3 embedding, 4 to 6 simulation, 7 to 9 classification. Run
    10 is a simulation of an older release, with 1 step. The numbers are fixed values, so each computer gives the same.
    """

    def __init__(self, data_dir: Path):
        self.settings = SimpleNamespace(data_dir=data_dir)
        self.objects: dict[str, bytes] = {}
        self.samples: dict[str, dict] = {}
        self.runs: dict[int, dict] = {}
        self.batches: dict[int, dict] = {}
        for name, adata in cohort_samples().items():
            self.add_sample(name, adata)
        for run_id in range(1, 11):
            task = ("embedding", "simulation", "classification", "simulation")[(run_id - 1) // 3]
            self.add_run(run_id, task, ("odd", "two", "three")[(run_id - 1) % 3])
        for batch_id, task in enumerate(("embedding", "simulation", "classification"), start=1):
            self.add_batch(batch_id, task)

    def add_sample(self, name: str, adata: anndata.AnnData) -> None:
        folder = self.settings.data_dir / "samples" / name
        folder.mkdir(parents=True)
        adata.write_h5ad(folder / "sample.h5ad")
        adata = anndata.read_h5ad(folder / "sample.h5ad")
        write_csc(folder / "columns" / "X.csc", adata.X)
        _, objects = build_sample_artifacts(adata, f"gen/{name}-gen")
        self.objects |= {key: raw for key, raw in objects.items() if not key.endswith(".h5ad")}
        self.samples[name] = {
            "id": name,
            "name": f"{name} sample.h5ad",
            "source": "h5ad",
            "bytes": 1000,
            "cells": adata.n_obs,
            "genes": adata.n_vars,
            "summary": json.dumps(summarize(folder / "sample.h5ad")),
        }

    def put(self, folder: Path, generation: str, files: dict[str, bytes], kind: str) -> None:
        """The files of a run or a batch, in the folder and as objects with a manifest."""
        for name, raw in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(raw)
            self.objects[f"gen/{generation}/{name}"] = raw
        listed = {name: f"gen/{generation}/{name}" for name in files}
        self.objects[f"gen/{generation}/manifest.json"] = dumps({"version": 1, "kind": kind, "files": listed})

    def add_run(self, run_id: int, task: str, name: str) -> None:
        sample = self.samples[name]
        cells = sample["cells"]
        with h5py.File(self.settings.data_dir / "samples" / name / "sample.h5ad") as file:
            var = anndata.io.read_elem(file["var"])
        symbols = next((var[c].tolist() for c in ("symbol", "gene_names") if c in var), [None] * len(var))
        genes = [
            {"id": gene, "symbol": None if pd.isna(symbol) or symbol == "" else symbol}
            for gene, symbol in zip(var.index, symbols, strict=True)
        ]
        view = {"cells": cells, "task": task, "genes": genes}
        files = {f"columns/{key}.bin": raw for key, raw in getattr(self, task)(run_id, cells, view).items()}
        files["view.json"] = json.dumps(view).encode()
        self.put(self.settings.data_dir / "runs" / str(run_id), f"run-{run_id}", files, "run")
        self.runs[run_id] = {
            "id": run_id,
            "sample_id": name,
            "batch_id": (run_id + 2) // 3 if run_id < 10 else None,
            "batch_order": (run_id - 1) % 3,
            "model": "cifm-v1",
            "task": task,
            "input": json.dumps({"coordinates_key": "X_umap" if run_id == 1 else "spatial", "gene_key": "index"}),
            "arguments": json.dumps({"num_steps": "2"} if task == "simulation" and run_id < 10 else {}),
            "state": "done",
        }

    def embedding(self, run_id: int, cells: int, view: dict) -> dict[str, bytes]:
        view["clusters"] = {"count": 3, "resolution": 1.0}
        values = np.array(FLOATS, dtype="<f4")
        out = {"cluster": np.resize([0, 2, 1, 0], cells).astype("<u2").tobytes()}
        for i, name in enumerate(("umap_1", "umap_2", "pca_1", "pca_2")):
            out[name] = np.roll(values, -(i * 6 + run_id))[:cells].tobytes()
        return out

    def simulation(self, run_id: int, cells: int, view: dict) -> dict[str, bytes]:
        def scores(shift: int) -> list[float | None]:
            values = [0.1234, None, 1.0, -0.05, 0.5, 1e-05, 0.7501, 0.33335]
            return [values[(i * 3 + shift) % len(values)] for i in range(len(view["genes"]))]

        view["gene_r"] = {"model": scores(run_id), "baseline": scores(run_id + 5)}
        if run_id < 10:
            view["num_steps"] = 2
            view["gene_r"]["mean"] = [round(0.7 * i + run_id / 7, 4) for i in range(len(view["genes"]))]
            view["steps"] = [{"step": s, "gene_r": {"model": scores(run_id + 4 - 2 * s)}} for s in (1, 2)]
        return {}

    def classification(self, run_id: int, cells: int, view: dict) -> dict[str, bytes]:
        view["classification"] = {"labels": LABELS}
        out = {"pred_class": np.resize([0, 1, 2, 1, 1], cells).astype("<u2").tobytes()}
        for i, name in enumerate(("confidence", "margin", "prob_0", "prob_1", "prob_2")):
            out[name] = (np.arange(cells, dtype="<f4") / 7 + i / 3 + run_id / 1e6).astype("<f4").tobytes()
        return out

    def members(self, batch_id: int) -> list[dict]:
        """batch_members() of batch_derive.py."""
        runs = [run for run in self.runs.values() if run["batch_id"] == batch_id]
        return [
            run | {f"sample_{key}": self.samples[run["sample_id"]][key] for key in ("name", "cells", "summary")}
            for run in runs
        ]

    def add_batch(self, batch_id: int, task: str) -> None:
        members, offset, samples = self.members(batch_id), 0, []
        for member in members:
            names = {"run_id": member["id"], "sample_id": member["sample_id"], "sample_name": member["sample_name"]}
            samples.append(names | {"cells": member["sample_cells"], "offset": offset})
            offset += member["sample_cells"]
        view = {"task": task, "cells": offset, "num_samples": len(members), "samples": samples}
        values = np.array(FLOATS, dtype="<f4")
        files = {name: np.resize(values, offset).tobytes() for name in ("x", "y")}
        files["sample"] = np.repeat(np.arange(3), [s["cells"] for s in samples]).astype("<u2").tobytes()
        if task == "embedding":
            view["cluster_by_sample"], view["mixing_entropy"] = [[4, 2, 0], [2, 3, 4]], [0.5794, None]
            files["cluster"] = np.resize([1, 0], offset).astype("<u2").tobytes()
            for i, name in enumerate(("umap_1", "umap_2", "pca_1", "pca_2")):
                files[name] = np.roll(np.resize(values, offset), i + 1).tobytes()
        elif task == "simulation":
            keys = ("scored_cells", "model_gene_r", "baseline_gene_r", "gain_gene_r", "model_cell_r", "baseline_cell_r")
            scores = [
                [6, 0.8954594545383491, -0.25, 1.1454594545383491, 0.5, None],
                [5, *[None] * 5],
                [0, 1.0, *[0.0] * 4],
            ]
            clamps = [[{"id": "g1", "token": "NKD"}, {"id": "g/4", "token": "1e4"}], [], []]
            view["num_steps"] = 2
            view["per_sample"] = [
                sample | dict(zip(keys, row, strict=True)) | {"clamps": clamp}
                for sample, row, clamp in zip(samples, scores, clamps, strict=True)
            ]
        else:
            view["classification"] = {
                "labels": LABELS,
                "per_sample": [
                    sample
                    | {"counts": [i, 2, 0], "shares": [0.3333, 1.0, 0.0], "low_margin_cells": i}
                    | {"mean_confidence": 1.1002378463745117 if i else None}
                    for i, sample in enumerate(samples)
                ],
            }
            files["pred_class"] = np.resize([2, 0, 1], offset).astype("<u2").tobytes()
            files["confidence"] = np.resize(values, offset).tobytes()
            files["margin"] = np.roll(np.resize(values, offset), 5).tobytes()
        files = {f"columns/{name}.bin": raw for name, raw in files.items()}
        files["view.json"] = json.dumps(view).encode()
        self.put(self.settings.data_dir / "batches" / str(batch_id), f"batch-{batch_id}", files, "batch")
        self.batches[batch_id] = {
            "id": batch_id,
            "name": f"Cohort {batch_id}, all",
            "model": "cifm-v1",
            "task": task,
            "arguments": "{}",
            "state": "done",
        }

    def rows(self) -> dict:
        """The rows of the database."""
        return {
            "samples": list(self.samples.values()),
            "runs": list(self.runs.values()),
            "batches": list(self.batches.values()),
        }


def powers() -> list[float]:
    """Values around the limits where numpy changes the form of a number."""
    ten = [10.0**e * m for e in range(-38, 38, 3) for m in (1, 1.5, -9.9999)]
    edge = [
        1e-4,
        0.000100000005,
        9.9999e-5,
        0.00012345,
        999999.94,
        1e6,
        1e16,
        9.999999e15,
        16777216,
        16777217,
        123456.789,
        3.4028235e38,
        1e-45,
    ]
    return ten + edge + [0.0, -0.0, 0.1, 1 / 3, 2 / 3, 100, float("nan"), float("inf"), float("-inf"), 0.00005, 2.5]


# The columns of the embedding runs: 30 values with each form of a number.
FLOATS = [1e-7, 123456.789, -3, 1e-4, 1e16, 0.1, -0.0, float("nan"), float("inf"), 16777216, 3.4e38, 2.5, 1 / 3]
FLOATS += [i / 7 - 1 for i in range(17)]


def run_table_goldens(world: World) -> dict[str, bytes]:
    def table(run_id: int, step: int | None = None) -> bytes:
        run = world.runs[run_id]
        rows = _iter_table_csv(world.settings, run, world.samples[run["sample_id"]], step=step)
        return "".join(rows).encode()

    out = {f"expected/run_table_{run_id}.csv": table(run_id) for run_id in world.runs}
    out |= {f"expected/run_table_4_step_{step}.csv": table(4, step) for step in (1, 2)}
    values = np.array(powers(), dtype=np.float32)
    out["expected/float32_text.json"] = dumps([[int(v.view("<u4")), str(v), f"{v:.4f}", f"{v:.6f}"] for v in values])
    names = ["a.h5ad", "a b/c,d.x.h5ad", "Größe (2).tar.gz", ".hidden", "no-suffix", "", "x" * 100 + ".h5ad", "dot."]
    out["expected/download_names.json"] = dumps({name: download_name(name, "embedding", 7, "csv") for name in names})
    return out


def batch_table_goldens(world: World) -> dict[str, bytes]:
    out = {}
    for batch_id, batch in world.batches.items():
        view = json.loads((world.settings.data_dir / "batches" / str(batch_id) / "view.json").read_text())
        out[f"expected/batch_summary_{batch_id}.csv"] = "".join(iter_batch_summary_csv(view)).encode()
        for step in (None, 1, 2) if batch["task"] == "simulation" else (None,):
            rows = iter_batch_table_csv(world.settings, batch, world.members(batch_id), view, step=step)
            name = f"batch_table_{batch_id}" + (f"_step_{step}" if step else "")
            out[f"expected/{name}.csv"] = "".join(rows).encode()
    # The statistics of a gene over 1 to 9 members, with the rounding of Python.
    rng, cases = np.random.default_rng(3), []
    for n in range(1, 10):
        for _ in range(6):
            scores = [None if v < -0.8 else round(float(v), 4) for v in rng.uniform(-1, 1, n)]
            views = [{"genes": [{"id": "g"}], "gene_r": {"model": [v], "baseline": [0.12345]}} for v in scores]
            row = gene_leaderboard(views, list(range(n)))[0]
            keys = ("median_model_r", "iqr_model_r", "median_baseline_r", "median_gain")
            cases.append([scores, ["" if row[key] is None else str(row[key]) for key in keys]])
    out["expected/leaderboard_stats.json"] = dumps(cases)
    return out


def compare_goldens(world: World) -> dict[str, bytes]:
    def run(run_id: int, obs: str) -> dict:
        sample = world.samples[world.runs[run_id]["sample_id"]]
        return compare_classification_obs(world.settings, world.runs[run_id], sample, obs)

    runs = {f"{r}/{obs}": run(r, obs) for r in (7, 8) for obs in ("type", "tumour")}
    runs |= {f"7/{obs}": run(7, obs) for obs in ("layer", "none")} | {"8/section": run(8, "section")}
    batches = {
        obs: compare_batch_classification_obs(world.settings, 3, world.members(3), obs)
        for obs in ("type", "tumour", "section", "layer")
    }
    return {"expected/compare_runs.json": dumps(runs), "expected/compare_batch_3.json": dumps(batches)}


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
        world = World(Path(tmp))
        out = sample_goldens(world.settings.data_dir / "samples" / "odd")
        out |= run_table_goldens(world)
        out |= batch_table_goldens(world)
        out |= compare_goldens(world)
    out |= {f"hot/{key}": raw for key, raw in world.objects.items()}
    out["rows.json"] = dumps(world.rows())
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
