"""Training orchestration, registered LMDB datasets, `.skops` classifiers, and Token Factory Model deployment."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import re
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import anndata
import h5py
import numpy as np
from singlomers.data.sanity import (
    SanityCheckItem,
    SanityReport,
    check_lmdb_cache_inputs,
    check_training_inputs,
    valid_label_mask,
)

from singlomers_web.client import EndpointClient, RunFailed
from singlomers_web.objects import ObjectStore
from singlomers_web.runs import DeriveGate
from singlomers_web.samples import read_obs_labels, request_body, stats_for_chosen_keys
from singlomers_web.settings import Settings
from singlomers_web.store import END_STATES, Store
from singlomers_web.vocab import resolve_model_vocabulary

RECIPES = ("fine-tune", "als-finetune", "als-pretrain", "classifier-fit")
DEFAULT_BUDGET_SECONDS = {
    "fine-tune": 14400,
    "als-finetune": 28800,
    "als-pretrain": 28800,
    "classifier-fit": 3600,
}
MAX_RECOVERIES = 2
_SLUG_RE = re.compile(r"[^a-z0-9-]+")


class TrainingError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def is_1b_model(name: str) -> bool:
    low = name.lower()
    return "-1b-" in low or low.endswith("-1b") or "_1b_" in low


def slugify_alias(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    if not slug:
        slug = "model"
    if not slug.startswith("ft-"):
        slug = f"ft-{slug}"
    return slug[:63].rstrip("-")


def validate_skops_bytes(raw: bytes) -> tuple[int, list[str], str]:
    """Validate uploaded `.skops` bytes: zero untrusted types, `predict_proba`, `classes_`, and `n_features_in_`."""
    import skops.io as sio

    buf = io.BytesIO(raw)
    try:
        untrusted = sio.get_untrusted_types(file=buf)
    except Exception as error:
        raise TrainingError(400, f"invalid skops file: {error}") from error
    if untrusted:
        raise TrainingError(400, f"skops classifier contains untrusted types: {sorted(untrusted)}")
    buf.seek(0)
    try:
        clf = sio.load(buf)
    except Exception as error:
        raise TrainingError(400, f"cannot load skops classifier: {error}") from error
    if not hasattr(clf, "predict_proba") or not hasattr(clf, "classes_"):
        raise TrainingError(400, "classifier must expose predict_proba and classes_")
    n_features = int(getattr(clf, "n_features_in_", 0))
    if n_features <= 0:
        raise TrainingError(400, "classifier is missing n_features_in_")
    classes = [str(c) for c in clf.classes_]
    return n_features, classes, hashlib.sha256(raw).hexdigest()


def labeled_slides(
    data_dir: Path, runs: list[dict], label_key: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list, list]:
    """(x, y, group, skipped sample names, slides) of the valid labels of embedding runs {id, sample_id, name}.

    `group` is the index of the slide in `slides` ({sample_id, sample_name} of each run, in the order of `runs`).
    """
    xs, ys, groups, skipped = [], [], [], []
    for group, run in enumerate(runs):
        path = data_dir / "samples" / run["sample_id"] / "sample.h5ad"
        with h5py.File(path, "r") as file:
            obs = anndata.io.read_elem(file["obs"])
        if label_key not in obs.columns:
            skipped.append(run["name"])
            continue
        emb = np.load(data_dir / "runs" / str(run["id"]) / "output.npy", mmap_mode="r")
        if emb.shape[0] != len(obs):
            raise TrainingError(
                400,
                f"the embedding run {run['id']} has {emb.shape[0]} rows and the sample has {len(obs)} cells; "
                "use the GPU classifier-fit or a run that keeps each cell",
            )
        valid = valid_label_mask(obs[label_key])  # 1 definition of a valid label with train.py
        xs.append(np.asarray(emb[valid], dtype=np.float32))  # only the labeled rows leave the memory map
        ys.append(obs[label_key].astype(str).str.strip().to_numpy()[valid])
        groups.append(np.full(int(valid.sum()), group))
    if not xs:
        raise TrainingError(400, f"no slide of the source has an obs column {label_key!r}")
    slides = [{"sample_id": run["sample_id"], "sample_name": run["name"]} for run in runs]
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(groups), skipped, slides


def validate_by_slide(make, x: np.ndarray, y: np.ndarray, groups: np.ndarray, slides: list[dict]) -> dict:
    """Out-of-fold metrics by slide groups, or the cell-stratified 80/20 split as the fallback."""
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split

    count = np.unique(groups).size
    spread = [c for c in np.unique(y) if np.unique(groups[y == c]).size >= 2]
    if count >= 3 and len(spread) >= 2:
        pred = np.empty_like(y)
        folds = StratifiedGroupKFold(n_splits=min(5, count), shuffle=True, random_state=0)
        for train, test in folds.split(x, y, groups):
            pred[test] = make().fit(x[train], y[train]).predict(x[test])
        per_sample = [
            {
                **slides[g],
                "cells": int((groups == g).sum()),
                "accuracy": float(accuracy_score(y[groups == g], pred[groups == g])),
                "macro_f1": float(f1_score(y[groups == g], pred[groups == g], average="macro", zero_division=0)),
            }
            for g in np.unique(groups)
        ]
        single = [str(c) for c in sorted(set(np.unique(y)) - set(spread))]  # out of the macro-F1, in the refit
        return {
            "val_split_mode": "slide_grouped",
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=spread, average="macro", zero_division=0)),
            "per_sample_val": per_sample,
            "single_slide_classes": single,
            "y_val": y,
            "pred_val": pred,
        }
    x_tr, x_va, y_tr, y_va = train_test_split(x, y, test_size=0.2, random_state=0, stratify=y)
    pred = make().fit(x_tr, y_tr).predict(x_va)
    return {
        "val_split_mode": "cell_stratified",
        "accuracy": float(accuracy_score(y_va, pred)),
        "macro_f1": float(f1_score(y_va, pred, average="macro", zero_division=0)),
        "y_val": y_va,
        "pred_val": pred,
    }


def fit_classifier_cpu_from_paths(data_dir: Path, runs: list[dict], hyper: dict) -> tuple[bytes, dict]:
    """Fit a verified `.skops` classifier on CPU from `with_centre_cells=False` embeddings of 1 run or 1 batch.

    `data_dir` has `samples/{id}/sample.h5ad` and `runs/{id}/output.npy`. The validation splits by slide groups when it
    can (open questions 18 and 24). The exported model is fit on 100 % of the valid labeled cells.
    """
    import skops.io as sio
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.metrics import confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    label_key = str(hyper["label_key"])
    algo = str(hyper.get("classifier_algo", "logreg"))
    x, y, groups, skipped, slides = labeled_slides(data_dir, runs, label_key)
    classes, counts = np.unique(y, return_counts=True)
    if classes.size < 2 or int(counts.min()) < 2:
        raise TrainingError(400, "classifier-fit needs at least 2 classes with >= 2 cells each")

    def make():
        if algo == "sgd":
            return SGDClassifier(random_state=0, loss="log_loss", early_stopping=True, class_weight="balanced")
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0),
        )

    validation = validate_by_slide(make, x, y, groups, slides)
    clf = make().fit(x, y)  # the exported model: all valid labeled cells (open question 18)
    buf = io.BytesIO()
    sio.dump(clf, buf)
    raw = buf.getvalue()
    hidden_size, label_list, sha256 = validate_skops_bytes(raw)
    y_val, pred_val = validation.pop("y_val"), validation.pop("pred_val")
    metrics = {
        "algo": algo,
        "mode": "cpu_embedding_reuse",
        "embedding_run_id": hyper.get("embedding_run_id"),
        "embedding_batch_id": hyper.get("embedding_batch_id"),
        "hidden_size": hidden_size,
        "classes": label_list,
        **validation,
        "confusion_matrix": confusion_matrix(y_val, pred_val, labels=label_list).tolist(),
        "skipped_samples": skipped,
        "classifier_sha256": sha256,
    }
    return raw, metrics


def default_hyperparams(recipe: str, hyper: dict) -> dict:
    """The hyperparameters of a job with the defaults of its recipe. create_job() and the check read this 1 source."""
    out = dict(hyper)
    if recipe.startswith("als-"):
        out.setdefault("batch_size", 256)
        out.setdefault("grad_accum_steps", 8)
        out.setdefault("steps_per_epoch", 250)
        out.setdefault("learning_rate", 2.2e-4)
        out.setdefault("optimizer", "muon")
        out.setdefault("lr_schedule", "wsd")
        out.setdefault("warmup_steps", 250)
        out.setdefault("decay_steps", 1000)
        out.setdefault("sampler_mode", "weighted")
        out.setdefault("select_best_on", "holdout")
        out.setdefault("max_nodes", 9000)
        out.setdefault("max_edges", 60000)
        out.setdefault("use_remat", True)
    else:
        out.setdefault("batch_size", 64)
        out.setdefault("grad_accum_steps", 1)
        out.setdefault("learning_rate", 1e-4)
        out.setdefault("optimizer", "muon")
        out.setdefault("lr_schedule", "wsd")
        out.setdefault("sampler_mode", "shuffled")
    out.setdefault("min_cells_per_sample", 100)
    return out


def format_training_job(row: dict, store: Store | None = None) -> dict:
    out = dict(row)
    out["sanity_report"] = json.loads(row["sanity_report"]) if row.get("sanity_report") else None
    out["sample_ids"] = json.loads(row["sample_ids"])
    out["hyperparams"] = json.loads(row["hyperparams"])
    out["progress"] = json.loads(row["progress"]) if row.get("progress") else None
    out["metrics"] = json.loads(row["metrics"]) if row.get("metrics") else None
    clf = store.one("SELECT id FROM classifiers WHERE job_id = ? LIMIT 1", row["id"]) if store else None
    out["classifier_id"] = clf["id"] if clf else None
    return out


class TrainingManager:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        client: EndpointClient,
        objects: ObjectStore | None = None,
        derive_gate: DeriveGate | None = None,
    ):
        self.settings = settings
        self.store = store
        self.client = client
        self.objects = objects or (ObjectStore(settings) if settings.s3_bucket else None)
        self.derive_gate = derive_gate or DeriveGate()  # the app gives the gate of the RunQueue
        self._slot_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()

    def _now(self) -> str:
        return datetime.now(UTC).isoformat(timespec="seconds")

    def active_gpu_jobs(self) -> list[dict]:
        return self.store.all(
            "SELECT * FROM training_jobs "
            "WHERE state IN ('queued','starting','running','preempted','recovering','uploading') "
            "ORDER BY id ASC"
        )

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def stop(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        for t in list(self._tasks):
            with contextlib.suppress(asyncio.CancelledError):
                await t

    async def create_job(self, body: dict) -> dict:
        recipe = str(body.get("recipe") or "")
        if recipe not in RECIPES:
            raise TrainingError(400, f"unknown recipe {recipe!r}. Allowed: {list(RECIPES)}")
        name = str(body.get("name") or "").strip()
        if not name or len(name) > 80:
            raise TrainingError(400, "name must be 1 to 80 characters")

        hyper = dict(body.get("hyperparams") or {})
        embedding_run_id = hyper.get("embedding_run_id")
        embedding_batch_id = hyper.get("embedding_batch_id")
        is_cpu_cls = recipe == "classifier-fit" and (embedding_run_id is not None or embedding_batch_id is not None)

        if not is_cpu_cls and not self.settings.training_enabled:
            raise TrainingError(503, "training requires SPOKE_URL and S3_BUCKET to be configured")

        base_model = str(body.get("base_model") or "")
        if recipe != "als-pretrain" and not base_model:
            raise TrainingError(400, "base_model is required")
        if recipe in ("fine-tune", "als-finetune") and is_1b_model(base_model):
            raise TrainingError(400, f"{base_model} exceeds single-GPU VRAM for full fine-tuning")

        epochs = int(hyper.get("epochs", 20 if recipe.startswith("als-") else 10))
        if recipe != "classifier-fit" and not 1 <= epochs <= 100:
            raise TrainingError(400, "epochs must be between 1 and 100")

        default_budget = DEFAULT_BUDGET_SECONDS[recipe]
        max_gpu_seconds = int(hyper.get("max_gpu_seconds", default_budget))
        if not 60 <= max_gpu_seconds <= self.settings.max_gpu_seconds_cap:
            raise TrainingError(400, f"max_gpu_seconds must be between 60 and {self.settings.max_gpu_seconds_cap}")
        hyper["epochs"] = epochs
        hyper["max_gpu_seconds"] = max_gpu_seconds
        hyper.setdefault("promote_checkpoint", body.get("promote_checkpoint") or "best_spearman")
        hyper.setdefault("run_als_eval", bool(body.get("run_als_eval", recipe.startswith("als-"))))
        hyper.setdefault("preempt_mode", self.settings.preempt_mode)
        hyper = default_hyperparams(recipe, hyper)

        dataset_id = body.get("dataset_id") or None
        sample_ids = [str(s) for s in (body.get("sample_ids") or [])]

        if is_cpu_cls and embedding_batch_id is not None:
            batch = self.store.one("SELECT * FROM batches WHERE id = ? AND state = 'done'", int(embedding_batch_id))
            if not batch or batch["task"] != "embedding":
                raise TrainingError(400, f"embedding_batch_id {embedding_batch_id} is not a done embedding batch")
            if json.loads(batch["arguments"]).get("with_centre_cells") != "false":
                raise TrainingError(400, "CPU classifier-fit requires an embedding batch with with_centre_cells=false")
            if not hyper.get("label_key"):
                raise TrainingError(400, "classifier-fit requires hyperparams.label_key")
            members = self.store.all(
                "SELECT r.sample_id, s.cells FROM runs r JOIN samples s ON s.id = r.sample_id "
                "WHERE r.batch_id = ? AND r.state = 'done' ORDER BY r.batch_order",
                batch["id"],
            )
            cells = sum(m["cells"] for m in members)
            if cells > self.settings.max_cpu_fit_cells:  # Measurement, Results (open question 32)
                raise TrainingError(
                    400,
                    f"the batch has {cells} cells, and the CPU fit takes at most "
                    f"{self.settings.max_cpu_fit_cells}; use the GPU classifier-fit",
                )
            sample_ids = [m["sample_id"] for m in members]
            base_model = base_model or batch["model"]
        elif is_cpu_cls:
            emb_run = self.store.one("SELECT * FROM runs WHERE id = ? AND state = 'done'", int(embedding_run_id))
            if not emb_run or emb_run["task"] != "embedding":
                raise TrainingError(400, f"embedding_run_id {embedding_run_id} is not a completed embedding run")
            run_args = json.loads(emb_run["arguments"])
            if run_args.get("with_centre_cells", True) not in (False, "false"):
                raise TrainingError(
                    400, "CPU classifier-fit requires an embedding run computed with with_centre_cells=false"
                )
            if not hyper.get("label_key"):
                raise TrainingError(400, "classifier-fit requires hyperparams.label_key")
            sample_ids = [emb_run["sample_id"]]
            base_model = base_model or emb_run["model"]
        elif dataset_id:
            ds = self.store.get_dataset(str(dataset_id))
            if not ds:
                raise TrainingError(404, f"unknown dataset {dataset_id!r}")
            if ds["state"] != "ready":
                raise TrainingError(
                    409, f"dataset {dataset_id!r} is in state {ds['state']!r}; stage it onto Filestore NFS first"
                )
        else:
            if not sample_ids:
                raise TrainingError(400, "select at least 1 sample or a registered LMDB dataset")
            for sid in sample_ids:
                if not self.store.one("SELECT id FROM samples WHERE id = ?", sid):
                    raise TrainingError(404, f"unknown sample {sid!r}")
            if recipe == "classifier-fit" and not hyper.get("label_key"):
                raise TrainingError(400, "classifier-fit requires hyperparams.label_key")

        report = None
        if not is_cpu_cls:  # the CPU fit reads a finished embedding run, and checks its labels in the fit
            report = await self.check_preflight(
                {
                    "recipe": recipe,
                    "base_model": base_model or None,
                    "dataset_id": dataset_id,
                    "sample_ids": sample_ids,
                    "hyperparams": hyper,
                }
            )
            if not report.passed:
                errors = "; ".join(c.message for c in report.checks if c.level == "error")
                raise TrainingError(400, f"the training inputs failed the checks: {errors}")
        base_image = self._resolve_base_image(base_model)
        created = self._now()
        job_id = self.store.run(
            "INSERT INTO training_jobs (name, recipe, base_model, base_image, dataset_id, sample_ids, hyperparams, "
            "state, s3_prefix, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            name,
            recipe,
            base_model or "random-init",
            base_image,
            dataset_id,
            json.dumps(sample_ids),
            json.dumps(hyper),
            "queued",
            f"{self.settings.training_s3_prefix}/pending",
            created,
        )
        prefix = f"{self.settings.training_s3_prefix}/{job_id}"
        self.store.set_training_job(job_id, s3_prefix=prefix)
        if report is not None:
            self.store.set_training_job(job_id, sanity_report=json.dumps(report.to_dict(include_stats=False)))
        self._spawn(self.submit(job_id))
        return format_training_job(self.store.get_training_job(job_id), self.store)

    async def check_preflight(self, payload: dict) -> SanityReport:
        """The checks of a training form: the .h5ad samples, or the files of a registered NFS LMDB dataset."""
        recipe = str(payload.get("recipe") or "")
        if recipe not in RECIPES:
            raise TrainingError(400, f"unknown recipe {recipe!r}. Allowed: {list(RECIPES)}")
        hyper = default_hyperparams(recipe, payload.get("hyperparams") or {})
        base_model = payload.get("base_model") or None  # als-pretrain has none
        vocabulary = await resolve_model_vocabulary(self, base_model)
        if payload.get("dataset_id"):
            dataset = self.store.get_dataset(str(payload["dataset_id"]))
            if not dataset:
                raise TrainingError(404, f"unknown dataset {payload['dataset_id']!r}")
            # nfs_path is the path in the training pod. The web pod sees the datasets under --datasets-nfs-dir.
            nfs_dir = self.settings.datasets_nfs_dir
            root = nfs_dir / dataset["id"] if nfs_dir is not None else None
            if root is None or not root.is_dir():
                message = "the web cannot read the dataset directory; the training job checks the cache at its start"
                item = SanityCheckItem("dataset_unchecked", "warning", "training", message)
                return SanityReport(True, "training", "unknown", [item], {"dataset_id": dataset["id"]})
            return await asyncio.to_thread(
                check_lmdb_cache_inputs,
                root / "train",
                vocabulary,
                hyper["sampler_mode"],
                root / "train_sample_weights.json",
            )
        sample_ids = [str(s) for s in payload.get("sample_ids") or []]
        if not sample_ids:
            raise TrainingError(400, "select at least 1 sample or a registered LMDB dataset")
        return await asyncio.to_thread(self._check_samples, sample_ids, recipe, hyper, vocabulary, base_model)

    def _check_samples(self, sample_ids, recipe, hyper, vocabulary, base_model) -> SanityReport:
        stats_list, labels = [], []
        for sid in sample_ids:
            sample = self.store.one("SELECT * FROM samples WHERE id = ?", sid)
            if not sample:
                raise TrainingError(404, f"unknown sample {sid!r}")
            chosen = {
                "coordinates_key": hyper.get("coordinates_key"),
                "gene_key": hyper.get("gene_key") or json.loads(sample["summary"]).get("gene_key") or "index",
                "sample_key": hyper.get("sample_key"),
            }
            stats_list.append(stats_for_chosen_keys(self.settings, self.store, sample, chosen))
            if recipe == "classifier-fit" and hyper.get("label_key"):
                labels.append(read_obs_labels(self.settings, sid, str(hyper["label_key"])))
        return check_training_inputs(
            stats_list,
            recipe=recipe,
            normalize_raw_counts=False,
            target_vocabulary=vocabulary,
            vocabulary_known=vocabulary is not None or base_model is None,
            target_model=base_model,
            min_cells_per_sample=int(hyper.get("min_cells_per_sample", 100)),
            labels_per_sample=labels if recipe == "classifier-fit" else None,
        )

    def _resolve_base_image(self, base_model: str) -> str:
        state = self.client._states_cache.get(base_model) or {}
        image = self.settings.default_train_image or state.get("image")
        return image or "singlomers-serve@sha256:" + "0" * 64

    async def submit(self, job_id: int) -> None:
        job = self.store.get_training_job(job_id)
        if not job or job["state"] != "queued":
            return
        hyper = json.loads(job["hyperparams"])
        if job["recipe"] == "classifier-fit" and (
            hyper.get("embedding_run_id") is not None or hyper.get("embedding_batch_id") is not None
        ):
            try:
                async with self.derive_gate.slot("bulk"):  # 1 CPU job at a time in the pod (open question 33)
                    self.store.set_training_job(job_id, state="running", started_at=self._now())
                    await asyncio.to_thread(self.fit_classifier_cpu, job_id)
            except Exception as error:
                self.store.set_training_job(job_id, state="failed", error=str(error)[:500])
            return

        async with self._slot_lock:
            job = self.store.get_training_job(job_id)
            if not job or job["state"] != "queued":
                return
            try:
                input_uris = await self._upload_inputs(job)
                sc_name = f"train-{job_id}"
                base_spec = await self._base_model_scheduling(job["base_model"])
                spec = self._build_scavenger_spec(
                    job, sc_name, input_uris=input_uris, resume_uri=None, scheduling=base_spec
                )
                self.store.set_training_job(job_id, state="starting", scavenger_name=sc_name, started_at=self._now())
                await self.client.create_scavenger(sc_name, spec)
            except Exception as error:
                self.store.set_training_job(job_id, state="failed", error=str(error)[:500])

    async def _base_model_scheduling(self, base_model: str) -> dict:
        if not base_model or base_model == "random-init" or not self.settings.spoke_url:
            return {}
        try:
            row = await self.client.get_model(base_model)
        except Exception:
            return {}
        spec = (row or {}).get("spec") if isinstance(row, dict) else None
        if not isinstance(spec, dict):
            return {}
        out: dict[str, object] = {}
        if spec.get("nodeSelector"):
            out["nodeSelector"] = spec["nodeSelector"]
        if spec.get("tolerations"):
            out["tolerations"] = spec["tolerations"]
        return out

    async def _upload_inputs(self, job: dict) -> list[str]:
        if job["dataset_id"]:
            return []
        assert self.objects is not None
        sample_ids = json.loads(job["sample_ids"])
        hyper = json.loads(job["hyperparams"])
        uris: list[str] = []
        total_bytes = 0
        for sid in sample_ids:
            sample = self.store.one("SELECT * FROM samples WHERE id = ?", sid)
            assert sample is not None
            summary = json.loads(sample["summary"])
            req_path = self.settings.data_dir / "tmp" / f"train-{job['id']}-{sid}.h5ad"
            try:
                coords = summary.get("coordinates") or ["spatial"]
                coord_key = hyper.get("coordinates_key") or coords[0]
                gene_key = hyper.get("gene_key") or summary.get("gene_key") or "index"
                sample_key = hyper.get("sample_key") or None
                extra_obs = (
                    [hyper["label_key"]] if job["recipe"] == "classifier-fit" and hyper.get("label_key") else None
                )
                size = await asyncio.to_thread(
                    request_body,
                    self.settings.data_dir / "samples" / sid / "sample.h5ad",
                    req_path,
                    coord_key,
                    gene_key,
                    sample_key,
                    False,  # the sample is CP10K log1p: the pre-flight check blocked each other scale
                    keep_obs_keys=extra_obs,
                )
                total_bytes += size
                if total_bytes > self.settings.max_uri_bytes:
                    raise TrainingError(413, "total training input exceeds max_uri_bytes")
                key = f"{job['s3_prefix']}/inputs/{sid}.h5ad"
                await asyncio.to_thread(self.objects.put, req_path, key)
                uris.append(self.objects.uri_for(key))
            finally:
                req_path.unlink(missing_ok=True)
        return uris

    def _build_scavenger_spec(
        self,
        job: dict,
        sc_name: str,
        *,
        input_uris: list[str],
        resume_uri: str | None,
        scheduling: dict | None = None,
    ) -> dict:
        assert self.objects is not None
        hyper = json.loads(job["hyperparams"])
        out_uri = self.objects.uri_for(job["s3_prefix"])
        cmd_args = [
            "--recipe",
            job["recipe"],
            "--output-prefix-uri",
            out_uri,
            "--s3-credentials",
            "/var/run/s3/credentials",
            "--work-dir",
            "/tmp/work",
            "--xla-cache-dir",
            "/mnt/xla-cache",
            "--preempt-mode",
            str(hyper.get("preempt_mode", self.settings.preempt_mode)),
            "--promote-checkpoint",
            str(hyper.get("promote_checkpoint", "best_spearman")),
            "--epochs",
            str(hyper["epochs"]),
            "--batch-size",
            str(hyper.get("batch_size", 64)),
            "--grad-accum-steps",
            str(hyper.get("grad_accum_steps", 1)),
            "--learning-rate",
            str(hyper.get("learning_rate", 2.2e-4)),
            "--optimizer",
            str(hyper.get("optimizer", "muon")),
            "--lr-schedule",
            str(hyper.get("lr_schedule", "wsd")),
            "--precision",
            str(hyper.get("precision", "bf16")),
            "--max-gpu-seconds",
            str(hyper["max_gpu_seconds"]),
        ]
        if self.settings.s3_endpoint:
            cmd_args.extend(["--s3-endpoint", self.settings.s3_endpoint])
        if self.settings.s3_region:
            cmd_args.extend(["--s3-region", self.settings.s3_region])
        if hyper.get("run_als_eval"):
            cmd_args.append("--run-als-eval")
        if hyper.get("use_remat"):
            cmd_args.append("--use-remat")
        if hyper.get("steps_per_epoch"):
            cmd_args.extend(["--steps-per-epoch", str(hyper["steps_per_epoch"])])
        if hyper.get("max_nodes"):
            cmd_args.extend(["--max-nodes", str(hyper["max_nodes"])])
        if hyper.get("max_edges"):
            cmd_args.extend(["--max-edges", str(hyper["max_edges"])])
        if hyper.get("sampler_mode"):
            cmd_args.extend(["--sampler-mode", str(hyper["sampler_mode"])])
        if hyper.get("select_best_on"):
            cmd_args.extend(["--select-best-on", str(hyper["select_best_on"])])
        if not json.loads(job["sample_ids"] or "[]"):  # an LMDB dataset; a sample is preprocessed in the web
            if hyper.get("normalize_raw_counts"):
                cmd_args.append("--normalize-raw-counts")
            if hyper.get("coord_scale_pitch"):
                cmd_args.extend(["--coord-scale-pitch", str(hyper["coord_scale_pitch"])])
        if hyper.get("label_key"):
            cmd_args.extend(["--label-key", str(hyper["label_key"])])
        if hyper.get("classifier_algo"):
            cmd_args.extend(["--classifier-algo", str(hyper["classifier_algo"])])
        preempt_mode = str(hyper.get("preempt_mode", self.settings.preempt_mode))
        if resume_uri:
            cmd_args.extend(["--resume-from-uri", resume_uri])
        elif preempt_mode == "graceful_sigterm" and self.objects is not None and job.get("s3_prefix"):
            cmd_args.extend(["--resume-from-uri", self.objects.uri_for(f"{job['s3_prefix']}/checkpoints/latest.json")])

        mounts = [
            {"name": "s3", "mountPath": "/var/run/s3", "readOnly": True},
            {"name": "work", "mountPath": "/tmp/work"},
            {"name": "xla-cache", "mountPath": "/mnt/xla-cache"},
            {"name": "dshm", "mountPath": "/dev/shm"},
        ]
        volumes = [
            {"name": "s3", "secret": {"secretName": "singlomers-s3"}},
            {"name": "work", "emptyDir": {}},
            {
                "name": "xla-cache",
                "hostPath": {"path": f"{self.settings.nfs_host_path}/xla-cache", "type": "DirectoryOrCreate"},
            },
            {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "4Gi"}},
        ]
        if job["dataset_id"]:
            ds = self.store.get_dataset(job["dataset_id"])
            assert ds is not None
            cmd_args.extend(["--dataset-dir", ds["nfs_path"]])
            mounts.append({"name": "dataset", "mountPath": ds["nfs_path"], "readOnly": True})
            volumes.append(
                {
                    "name": "dataset",
                    "hostPath": {
                        "path": f"{self.settings.nfs_host_path}/datasets/{job['dataset_id']}",
                        "type": "Directory",
                    },
                }
            )
        elif input_uris:
            cmd_args.extend(["--input-uris", ",".join(input_uris)])

        pod_template: dict[str, object] = {
            "imagePullSecrets": [{"name": "singlomers-pull"}],
            "containers": [
                {
                    "name": "main",
                    "image": job["base_image"],
                    "command": ["singlomers-train"],
                    "args": cmd_args,
                    "env": [
                        {"name": "XLA_PYTHON_CLIENT_PREALLOCATE", "value": "false"},
                        {"name": "XLA_FLAGS", "value": "--xla_gpu_enable_command_buffer="},
                        {"name": "CEDANA_RUN", "value": f"singlomers-train-{job['id']}"},
                    ],
                    "resources": {"limits": {"nvidia.com/gpu": "1"}, "requests": {"nvidia.com/gpu": "1"}},
                    "volumeMounts": mounts,
                }
            ],
            "volumes": volumes,
        }
        if preempt_mode == "graceful_sigterm":
            pod_template["runtimeClassName"] = "nvidia"
        if scheduling:
            if scheduling.get("nodeSelector"):
                pod_template["nodeSelector"] = scheduling["nodeSelector"]
            if scheduling.get("tolerations"):
                pod_template["tolerations"] = scheduling["tolerations"]

        return {
            "labels": {
                "cedana.ai/run": f"singlomers-train-{job['id']}",
                "cedana.ai/job-id": str(job["id"]),
            },
            "priority": 0,
            "preemptIdleModels": True,
            "wakeGPUPool": True,
            "preemptMode": preempt_mode,
            "podTemplate": pod_template,
        }

    def fit_classifier_cpu(self, job_id: int) -> dict:
        """fit_classifier_cpu_from_paths() on the source of a training job. Store the model and the metrics."""
        job = self.store.get_training_job(job_id)
        assert job is not None
        hyper = json.loads(job["hyperparams"])
        if hyper.get("embedding_batch_id") is not None:
            runs = self.store.all(
                "SELECT r.id, r.sample_id, s.name FROM runs r JOIN samples s ON s.id = r.sample_id "
                "WHERE r.batch_id = ? AND r.state = 'done' ORDER BY r.batch_order",
                int(hyper["embedding_batch_id"]),
            )
        else:
            runs = self.store.all(
                "SELECT r.id, r.sample_id, s.name FROM runs r JOIN samples s ON s.id = r.sample_id WHERE r.id = ?",
                int(hyper["embedding_run_id"]),
            )
        raw, metrics = fit_classifier_cpu_from_paths(self.settings.data_dir, runs, hyper)
        hidden_size, label_list, sha256 = metrics["hidden_size"], metrics["classes"], metrics["classifier_sha256"]
        key = f"{job['s3_prefix']}/classifier/classifier.skops"
        if self.objects is not None:
            cls_uri = self.objects.put_bytes(key, raw, "application/octet-stream")
            self.objects.put_bytes(f"{job['s3_prefix']}/metrics.json", json.dumps(metrics).encode(), "application/json")
        else:
            local_dir = self.settings.data_dir / "training" / str(job_id)
            local_dir.mkdir(parents=True, exist_ok=True)
            (local_dir / "classifier.skops").write_bytes(raw)
            cls_uri = f"file://{local_dir / 'classifier.skops'}"

        self.store.upsert_classifier(
            id=sha256[:16],
            name=job["name"],
            source="job",
            job_id=job_id,
            base_model=job["base_model"],
            hidden_size=hidden_size,
            classes=json.dumps(label_list),
            s3_uri=cls_uri,
            sha256=sha256,
            created_at=self._now(),
        )
        self.store.set_training_job(
            job_id,
            state="done",
            model_uri=cls_uri,
            model_sha256=sha256,
            metrics=json.dumps(metrics),
            progress=json.dumps({"status": "done", "mode": "cpu_embedding_reuse"}),
        )
        return metrics

    async def poll_once(self) -> None:
        if not self.settings.training_enabled:
            return
        active = self.store.all(
            "SELECT * FROM training_jobs WHERE state IN ('starting','running','preempted','recovering','uploading') "
            "AND scavenger_name IS NOT NULL"
        )
        for job in active:
            await self._reconcile_one(job)

    async def poll_forever(self, interval: float = 5.0) -> None:
        while True:
            try:
                await self.poll_once()
            except Exception:
                pass
            await asyncio.sleep(interval)

    async def recover_on_startup(self) -> None:
        await self.poll_once()

    async def _reconcile_one(self, job: dict) -> None:
        assert self.objects is not None
        sc = await self.client.get_scavenger(job["scavenger_name"])
        progress = await asyncio.to_thread(self.objects.read_json_optional, f"{job['s3_prefix']}/progress.json")
        if progress:
            self.store.set_training_job(job["id"], progress=json.dumps(progress))
        if sc is None:
            return
        st = sc.get("state")
        preemptions = int(sc.get("preemptions", job.get("preemptions") or 0))
        if st in ("suspending", "suspended", "restoring"):
            self.store.set_training_job(job["id"], state="preempted", preemptions=preemptions)
        elif st == "running":
            self.store.set_training_job(job["id"], state="running", preemptions=preemptions)
        elif st == "completed":
            await self._finalize_completed(job, preemptions)
        elif st == "failed":
            await self._handle_failure_or_recover(job, sc.get("errorMessage") or "scavenger failed", preemptions)

    async def _finalize_completed(self, job: dict, preemptions: int) -> None:
        assert self.objects is not None
        metrics = await asyncio.to_thread(self.objects.read_json_optional, f"{job['s3_prefix']}/metrics.json")
        if not metrics:
            self.store.set_training_job(
                job["id"], state="failed", preemptions=preemptions, error="completed without metrics.json in S3"
            )
            return
        if job["recipe"] == "classifier-fit":
            cls_uri = self.objects.uri_for(f"{job['s3_prefix']}/classifier/classifier.skops")
            sha = str(metrics.get("classifier_sha256") or "")
            self.store.upsert_classifier(
                id=sha[:16] or f"job-{job['id']}",
                name=job["name"],
                source="job",
                job_id=job["id"],
                base_model=job["base_model"],
                hidden_size=int(metrics.get("hidden_size", 0)),
                classes=json.dumps(metrics.get("classes", [])),
                s3_uri=cls_uri,
                sha256=sha,
                created_at=self._now(),
            )
            self.store.set_training_job(
                job["id"],
                state="done",
                preemptions=preemptions,
                model_uri=cls_uri,
                model_sha256=sha,
                metrics=json.dumps(metrics),
            )
            return
        model_uri = self.objects.uri_for(f"{job['s3_prefix']}/model")
        self.store.set_training_job(
            job["id"],
            state="done",
            preemptions=preemptions,
            model_uri=model_uri,
            model_sha256=str(metrics.get("model_sha256") or ""),
            metrics=json.dumps(metrics),
        )

    async def _handle_failure_or_recover(self, job: dict, error_msg: str, preemptions: int) -> None:
        assert self.objects is not None
        is_restore = "restore" in error_msg.lower()
        recoveries = int(job.get("recoveries") or 0)
        latest_ptr = await asyncio.to_thread(
            self.objects.read_json_optional, f"{job['s3_prefix']}/checkpoints/latest.json"
        )
        if is_restore and latest_ptr and recoveries < MAX_RECOVERIES:
            next_rec = recoveries + 1
            old_sc = job["scavenger_name"]
            new_sc = f"train-{job['id']}-r{next_rec}"
            self.store.set_training_job(job["id"], state="recovering", recoveries=next_rec, preemptions=preemptions)
            await self.client.delete_scavenger(old_sc)
            resume_uri = self.objects.uri_for(f"{job['s3_prefix']}/checkpoints/latest.json")
            input_uris = (
                []
                if job["dataset_id"]
                else [
                    self.objects.uri_for(f"{job['s3_prefix']}/inputs/{sid}.h5ad")
                    for sid in json.loads(job["sample_ids"])
                ]
            )
            spec = self._build_scavenger_spec(job, new_sc, input_uris=input_uris, resume_uri=resume_uri)
            self.store.set_training_job(job["id"], state="starting", scavenger_name=new_sc)
            await self.client.create_scavenger(new_sc, spec)
            return
        self.store.set_training_job(job["id"], state="failed", preemptions=preemptions, error=error_msg[:500])

    async def cancel(self, job_id: int) -> dict:
        job = self.store.get_training_job(job_id)
        if not job:
            raise TrainingError(404, f"no training job {job_id}")
        if job["state"] in END_STATES:
            raise TrainingError(409, f"training job {job_id} is already {job['state']}")
        self.store.set_training_job(job_id, state="cancelled")
        if job.get("scavenger_name") and self.settings.spoke_url:
            await self.client.delete_scavenger(job["scavenger_name"])
        return format_training_job(self.store.get_training_job(job_id), self.store)

    async def delete(self, job_id: int) -> None:
        job = self.store.get_training_job(job_id)
        if not job:
            raise TrainingError(404, f"no training job {job_id}")
        if job["state"] not in END_STATES:
            raise TrainingError(409, "cancel the training job before deleting it")
        if job.get("deployed_model"):
            raise TrainingError(409, f"undeploy {job['deployed_model']} before deleting job {job_id}")
        active_cls = self.store.one(
            "SELECT r.id FROM runs r JOIN classifiers c ON r.classifier_id = c.id "
            "WHERE c.job_id = ? AND r.state NOT IN ('done','failed','cancelled') LIMIT 1",
            job_id,
        )
        if active_cls:
            raise TrainingError(409, "a classification run using this job's classifier is still active")
        if self.objects is not None and job.get("s3_prefix"):
            await asyncio.to_thread(self.objects.delete, job["s3_prefix"])
        self.store.run("DELETE FROM classifiers WHERE job_id = ?", job_id)
        self.store.run("DELETE FROM training_jobs WHERE id = ?", job_id)

    async def deploy_model(self, job_id: int, alias: str | None = None) -> dict:
        job = self.store.get_training_job(job_id)
        if not job:
            raise TrainingError(404, f"no training job {job_id}")
        if job["state"] != "done" or job["recipe"] == "classifier-fit":
            raise TrainingError(409, "only completed model training jobs can be deployed")
        if not job.get("model_uri") or not job.get("model_sha256") or len(job["model_sha256"]) < 40:
            raise TrainingError(409, "training job has no verified model_uri and model_sha256")
        target = slugify_alias(alias or job["name"])
        engine_args = [
            "--model-id",
            target,
            "--model-uri",
            job["model_uri"],
            "--model-sha256",
            job["model_sha256"],
        ]
        if self.settings.s3_endpoint:
            engine_args.extend(["--s3-endpoint", self.settings.s3_endpoint])
        if self.settings.s3_region:
            engine_args.extend(["--s3-region", self.settings.s3_region])
        spec: dict[str, object] = {
            "engine": "singlomers",
            "repo": f"trained/{target}",
            "revision": job["model_sha256"][:40],
            "image": job["base_image"],
            "gpus": 1,
            "engineArgs": engine_args,
        }
        base_sched = await self._base_model_scheduling(job["base_model"])
        if base_sched.get("nodeSelector"):
            spec["nodeSelector"] = base_sched["nodeSelector"]
        tolerations = list(base_sched.get("tolerations") or [])
        if not any(isinstance(t, dict) and t.get("key") == "nvidia.com/gpu" for t in tolerations):
            tolerations.append({"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"})
        spec["tolerations"] = tolerations
        await self.client.create_model(target, spec, start=True)
        self.store.set_training_job(job_id, deployed_model=target)
        return format_training_job(self.store.get_training_job(job_id), self.store)

    async def undeploy_model(self, job_id: int) -> dict:
        job = self.store.get_training_job(job_id)
        if not job:
            raise TrainingError(404, f"no training job {job_id}")
        alias = job.get("deployed_model")
        if not alias:
            raise TrainingError(409, f"training job {job_id} is not deployed")
        await self.client.delete_model(alias)
        self.store.set_training_job(job_id, deployed_model=None)
        return format_training_job(self.store.get_training_job(job_id), self.store)

    def build_download_tarball(self, job_id: int) -> tuple[Path, str]:
        job = self.store.get_training_job(job_id)
        if not job or job["state"] != "done":
            raise TrainingError(404, f"no completed training job {job_id}")
        if self.objects is None:
            raise TrainingError(503, "S3_BUCKET is not configured")
        out_path = self.settings.data_dir / "tmp" / f"training-{job_id}.tar.gz"
        files = (
            ("classifier/classifier.skops", "metrics.json")
            if job["recipe"] == "classifier-fit"
            else ("model/config.json", "model/model.safetensors", "model/training_manifest.json", "metrics.json")
        )
        with tarfile.open(out_path, "w:gz") as tar:
            for rel in files:
                try:
                    raw = self.objects.get_bytes(f"{job['s3_prefix']}/{rel}")
                except RunFailed:
                    continue
                info = tarfile.TarInfo(name=Path(rel).name)
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))
        return out_path, f"training-{job_id}-{slugify_alias(job['name'])}.tar.gz"
