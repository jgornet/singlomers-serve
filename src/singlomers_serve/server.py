"""The model, its pipelines and the tasks that the HTTP paths run."""

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import tissue

logger = logging.getLogger("singlomers_serve")

# The name of each task in the path, and the task of singlomers that it runs.
TASKS = {
    "embedding": "microenvironment-embedding",
    "simulation": "tissue-simulation",
    "classification": "tissue-classification",
}
BACKENDS = ("torch", "jax")
# The limit of open question 28 on 1 v5e chip. A longer warm-up goes to the log.
WARM_UP_LIMIT_SECONDS = 180.0
GRAPH_ARGUMENTS = {
    "sample_key": str,
    "radius": float,
    "knn": int,
    "knn_radius": int,
    "min_cells_per_sample": int,
    "coordinates_key": str,
}
CALL_ARGUMENTS = {"cells_per_batch": int, "num_hops": int}
WARM_UP_ARGUMENTS = {"radius": 20.0, "min_cells_per_sample": 1}


class TaskError(Exception):
    """A request that the pipeline refused. The message goes to the client, with the failed checks when there are."""

    def __init__(self, status: int, message: str, checks: list[dict] | None = None):
        super().__init__(message)
        self.status = status
        self.checks = checks


@dataclass
class Result:
    body: bytes
    media_type: str
    cells: int


@dataclass
class Metrics:
    """Counters for `/metrics`. Protected by a lock: the tasks run in a worker thread."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    in_flight: int = 0
    requests: dict = field(default_factory=dict)
    cells: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)

    def record(self, task: str, status: int, cells: int, seconds: float) -> None:
        with self.lock:
            key = (task, status)
            self.requests[key] = self.requests.get(key, 0) + 1
            self.cells[task] = self.cells.get(task, 0) + cells
            total, count = self.seconds.get(task, (0.0, 0))
            self.seconds[task] = (total + seconds, count + 1)

    def render(self) -> str:
        with self.lock:
            lines = [
                "# TYPE singlomers_requests_in_flight gauge",
                f"singlomers_requests_in_flight {self.in_flight}",
                "# TYPE singlomers_requests_total counter",
            ]
            lines += [
                f'singlomers_requests_total{{task="{task}",status="{status}"}} {count}'
                for (task, status), count in sorted(self.requests.items())
            ]
            lines.append("# TYPE singlomers_cells_total counter")
            lines += [f'singlomers_cells_total{{task="{task}"}} {count}' for task, count in sorted(self.cells.items())]
            lines.append("# TYPE singlomers_request_seconds summary")
            for task, (total, count) in sorted(self.seconds.items()):
                lines.append(f'singlomers_request_seconds_sum{{task="{task}"}} {total:.6f}')
                lines.append(f'singlomers_request_seconds_count{{task="{task}"}} {count}')
        return "\n".join(lines) + "\n"


class Server:
    """1 model on 1 device, with 1 pipeline for each task that it serves."""

    def __init__(
        self,
        model,
        model_id: str,
        tasks: list[str],
        device: str,
        classifier=None,
        backend: str = "torch",
        buckets=None,
    ):
        from singlomers import pipeline

        unknown = sorted(set(tasks) - set(TASKS))
        if unknown:
            raise ValueError(f"unknown tasks {unknown}. The tasks are {sorted(TASKS)}")
        wants_classification = "classification" in tasks
        if classifier is None:
            tasks = [task for task in tasks if task != "classification"]
        self.model_id = model_id
        self.model = model
        self.classifier = classifier
        self.backend = backend
        self.buckets = buckets
        target = model
        if backend == "jax":
            from singlomers.pipelines.base import FlaxPipelineModel

            target = FlaxPipelineModel(model, buckets)
        self.pipelines = {task: pipeline(TASKS[task], model=target, device=device) for task in tasks}
        # Keep a reusable classification pipeline for per-request URI-form classifiers even without startup --classifier.
        self._classification_pipeline = (
            self.pipelines["classification"]
            if "classification" in self.pipelines
            else (pipeline(TASKS["classification"], model=target, device=device) if wants_classification else None)
        )
        self.metrics = Metrics()

    @classmethod
    def load(
        cls,
        path: str | Path,
        tasks: list[str],
        device: str,
        model_id: str | None = None,
        classifier_path: str | Path | None = None,
        backend: str = "torch",
        buckets=None,
    ) -> "Server":
        """Raises `ValueError` for an unknown backend, or for a jax backend with another architecture."""
        import singlomers

        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}. The backends are {list(BACKENDS)}")
        config = singlomers.CIFMConfig.from_pretrained(path)
        architecture = (config.architectures or ["CIFMForMaskedCellModeling"])[0]
        if backend == "jax":
            if architecture != "CIFMForMaskedCellModeling":
                raise ValueError(f"the jax backend has CIFMForMaskedCellModeling only, and {path} is {architecture}")
            from singlomers.models.cifm.modeling_flax_cifm import FlaxCIFMForMaskedCellModeling

            model = FlaxCIFMForMaskedCellModeling.from_pretrained(str(path))
        else:
            model = getattr(singlomers, architecture).from_pretrained(path).eval()
        classifier = singlomers.load_tissue_classifier(classifier_path) if classifier_path else None
        # The image links /models/current to the model directory. The id is the name of the directory.
        model_id = model_id or Path(str(path)).resolve().name
        return cls(model, model_id, tasks, device, classifier, backend, buckets)

    def warm_up(self) -> None:
        """Run each task 1 time on a synthetic tissue. A mint then holds the CUDA context, the cuBLAS handles and
        the allocator pools, so the first request after a restore is as fast as the next ones. With the jax backend,
        first compile the forwards on each bucket, so a mint holds each program and a wake compiles nothing."""
        if self.backend == "jax":
            from singlomers.generation.flax_simulation import compile_buckets

            total = 0.0
            for shape, seconds in compile_buckets(self.model, self.buckets):
                logger.info("bucket %s: compiled in %.1f s", shape, seconds)
                total += seconds
            if total > WARM_UP_LIMIT_SECONDS:
                logger.warning("the buckets compiled in %.1f s, more than %.0f s", total, WARM_UP_LIMIT_SECONDS)
        adata = tissue.synthetic_tissue(self.model.config.num_genes)
        for task in self.pipelines:
            self._call(task, adata, dict(WARM_UP_ARGUMENTS))

    def run(self, task: str, data: bytes, arguments: dict, *, classifier=None) -> Result:
        """Run a task on an h5ad body. Raises `TaskError` for a request that the pipeline refuses."""
        try:
            adata = tissue.read_h5ad(data)
        except Exception as error:
            raise TaskError(400, f"the body is not an h5ad file: {error}") from error
        return self.run_adata(task, adata, arguments, classifier=classifier)

    def run_adata(self, task: str, adata, arguments: dict, *, classifier=None) -> Result:
        pipe = self.pipelines.get(task)
        if pipe is None and task == "classification" and classifier is not None:
            pipe = self._classification_pipeline
        if pipe is None:
            raise TaskError(404, f"this server does not serve the task {task!r}")
        arguments = dict(arguments)
        gene_key = arguments.pop("gene_key", None)
        if gene_key is not None:
            arguments["gene_vocabulary"] = _gene_ids(adata, gene_key)
        self._check_input(adata, arguments, gene_key)
        try:
            # The input check ran above, and the output check runs below (consideration 27).
            output = self._call(task, adata, {**arguments, "sanity_mode": "off"}, classifier=classifier, pipe=pipe)
        except (ValueError, KeyError, IndexError) as error:
            raise TaskError(422, str(error)) from error
        self._check_output(task, output)
        if task == "embedding":
            return Result(tissue.write_npy(output), tissue.NPY, adata.n_obs)
        if task == "simulation":
            return Result(tissue.write_h5ad(output), tissue.H5AD, adata.n_obs)
        body = {"labels": [str(label) for label in output["labels"]], "scores": output["scores"].tolist()}
        return Result(json.dumps(body).encode(), "application/json", adata.n_obs)

    def _check_input(self, adata, arguments: dict, gene_key: str | None) -> None:
        """Raise `TaskError(422)` with the failed checks for an input that the model cannot read."""
        from dataclasses import asdict

        from singlomers.data.sanity import check_inference_inputs, scan_h5ad_stats

        stats = scan_h5ad_stats(
            adata,
            coordinates_key=arguments.get("coordinates_key", "spatial"),
            sample_key=arguments.get("sample_key"),
            gene_key=gene_key or "index",
            discover_layers=False,
            scale_rows=50_000,
        )
        report = check_inference_inputs(
            stats,
            # With no gene_key the genes are in the order of the model, and no ID is compared.
            target_vocabulary=self.model.config.gene_vocabulary if gene_key is not None else None,
            min_cells_per_sample=arguments.get("min_cells_per_sample", 100),
            radius=None if arguments.get("knn") or arguments.get("knn_radius") else arguments.get("radius", 20.0),
        )
        errors = [asdict(item) for item in report.checks if item.level == "error"]
        if errors:
            raise TaskError(422, "; ".join(item["message"] for item in errors), checks=errors)

    @staticmethod
    def _check_output(task: str, output) -> None:
        """Raise `TaskError(500)` for an output that is not finite: a fault of the server, not of the input."""
        from dataclasses import asdict

        from singlomers.data.sanity import check_inference_outputs

        values = output if task == "embedding" else output.X if task == "simulation" else None
        if values is None:
            return
        bad = [asdict(item) for item in check_inference_outputs(task, values) if item.level == "error"]
        if bad:
            raise TaskError(500, "; ".join(item["message"] for item in bad), checks=bad)

    def _call(self, task: str, adata, arguments: dict, *, classifier=None, pipe=None):
        active_pipe = pipe or self.pipelines[task]
        extra = (
            {"classifier": classifier if classifier is not None else self.classifier}
            if task == "classification"
            else {}
        )
        try:
            # 0 workers: a DataLoader worker is a process, and a dump during a request would copy it.
            return active_pipe(adata, num_workers=0, **arguments, **extra)
        finally:
            release_gpu_cache()


def release_gpu_cache() -> None:
    """Give the free blocks of the allocator cache back to the driver.

    1 request of 1,000 cells on the cifm-v1-100m model leaves about 11 GB in the cache, and a mint copies all of
    it. The next request allocates again, which costs less than 1 % of its time.
    """
    import torch

    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _gene_ids(adata, gene_key: str) -> list[str]:
    if gene_key == "index":
        return [str(gene) for gene in adata.var_names]
    if gene_key not in adata.var:
        raise TaskError(422, f"adata.var has no column {gene_key!r}")
    return [str(gene) for gene in adata.var[gene_key]]


def parse_arguments(task: str, query: dict) -> dict:
    """The pipeline arguments of a request, from its query string. Raises `TaskError` for a bad value."""
    types = {**GRAPH_ARGUMENTS, **CALL_ARGUMENTS, "gene_key": str}
    if task == "embedding":
        types["with_centre_cells"] = _boolean
    unknown = sorted(set(query) - set(types))
    if unknown:
        raise TaskError(400, f"unknown arguments {unknown}. The arguments are {sorted(types)}")
    try:
        return {name: types[name](value) for name, value in query.items()}
    except ValueError as error:
        raise TaskError(400, f"bad argument: {error}") from error


def _boolean(value: str) -> bool:
    if value.lower() in ("1", "true", "yes"):
        return True
    if value.lower() in ("0", "false", "no"):
        return False
    raise ValueError(f"{value!r} is not a boolean")


def timed(metrics: Metrics, task: str, function):
    """Run `function` and record it in `metrics`. Returns its result or raises its error."""
    start = time.perf_counter()
    status, cells = 500, 0
    try:
        result = function()
        status, cells = 200, result.cells
        return result
    except TaskError as error:
        status = error.status
        raise
    finally:
        metrics.record(task, status, cells, time.perf_counter() - start)
