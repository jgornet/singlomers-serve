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
import numpy as np

from singlomers_web.client import EndpointClient, RunFailed
from singlomers_web.objects import ObjectStore
from singlomers_web.samples import request_body
from singlomers_web.settings import Settings
from singlomers_web.store import END_STATES, Store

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


def format_training_job(row: dict) -> dict:
    out = dict(row)
    out["sample_ids"] = json.loads(row["sample_ids"])
    out["hyperparams"] = json.loads(row["hyperparams"])
    out["progress"] = json.loads(row["progress"]) if row.get("progress") else None
    out["metrics"] = json.loads(row["metrics"]) if row.get("metrics") else None
    return out


class TrainingManager:
    def __init__(self, settings: Settings, store: Store, client: EndpointClient, objects: ObjectStore | None = None):
        self.settings = settings
        self.store = store
        self.client = client
        self.objects = objects or (ObjectStore(settings) if settings.s3_bucket else None)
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
        is_cpu_cls = recipe == "classifier-fit" and embedding_run_id is not None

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
        if recipe.startswith("als-"):
            hyper.setdefault("batch_size", 256)
            hyper.setdefault("grad_accum_steps", 8)
            hyper.setdefault("steps_per_epoch", 250)
            hyper.setdefault("learning_rate", 2.2e-4)
            hyper.setdefault("optimizer", "muon")
            hyper.setdefault("lr_schedule", "wsd")
            hyper.setdefault("warmup_steps", 250)
            hyper.setdefault("decay_steps", 1000)
            hyper.setdefault("sampler_mode", "weighted")
            hyper.setdefault("select_best_on", "holdout")
            hyper.setdefault("max_nodes", 9000)
            hyper.setdefault("max_edges", 60000)
            hyper.setdefault("use_remat", True)
        else:
            hyper.setdefault("batch_size", 64)
            hyper.setdefault("grad_accum_steps", 1)
            hyper.setdefault("learning_rate", 1e-4)
            hyper.setdefault("optimizer", "muon")
            hyper.setdefault("lr_schedule", "wsd")

        dataset_id = body.get("dataset_id") or None
        sample_ids = [str(s) for s in (body.get("sample_ids") or [])]

        if is_cpu_cls:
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
                sample = self.store.one("SELECT * FROM samples WHERE id = ?", sid)
                if not sample:
                    raise TrainingError(404, f"unknown sample {sid!r}")
                summary = json.loads(sample["summary"])
                if any(c.get("level") == "error" for c in summary.get("checks", [])):
                    raise TrainingError(400, f"sample {sample['name']!r} failed validation checks")
            if recipe == "classifier-fit" and not hyper.get("label_key"):
                raise TrainingError(400, "classifier-fit requires hyperparams.label_key")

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
        self._spawn(self.submit(job_id))
        return format_training_job(self.store.get_training_job(job_id))

    def _resolve_base_image(self, base_model: str) -> str:
        state = self.client._states_cache.get(base_model) or {}
        image = self.settings.default_train_image or state.get("image")
        return image or "singlomers-serve@sha256:" + "0" * 64

    async def submit(self, job_id: int) -> None:
        job = self.store.get_training_job(job_id)
        if not job or job["state"] != "queued":
            return
        hyper = json.loads(job["hyperparams"])
        if job["recipe"] == "classifier-fit" and hyper.get("embedding_run_id") is not None:
            self.store.set_training_job(job_id, state="running", started_at=self._now())
            try:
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
                self.store.set_training_job(
                    job_id, state="starting", scavenger_name=sc_name, started_at=self._now()
                )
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
                if job["recipe"] == "classifier-fit":
                    # Classifier-fit needs the obs label column too.
                    src = self.settings.data_dir / "samples" / sid / "sample.h5ad"
                    size = src.stat().st_size
                    total_bytes += size
                    if total_bytes > self.settings.max_uri_bytes:
                        raise TrainingError(413, "total training input exceeds max_uri_bytes")
                    key = f"{job['s3_prefix']}/inputs/{sid}.h5ad"
                    await asyncio.to_thread(self.objects.put, src, key)
                    uris.append(self.objects.uri_for(key))
                else:
                    req_in = {
                        "coordinates_key": hyper.get("coordinates_key") or summary.get("coordinates_key") or "spatial",
                        "gene_key": hyper.get("gene_key") or "index",
                        "sample_key": hyper.get("sample_key"),
                        "normalize": False,  # Flax trainer handles normalize_raw_counts after gene alignment
                    }
                    size = await asyncio.to_thread(
                        request_body,
                        self.settings.data_dir / "samples" / sid / "sample.h5ad",
                        req_path,
                        req_in,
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
        """Fit a verified `.skops` classifier directly on CPU from an existing `with_centre_cells=False` embedding."""
        import skops.io as sio
        from sklearn.linear_model import LogisticRegression, SGDClassifier
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        job = self.store.get_training_job(job_id)
        assert job is not None
        hyper = json.loads(job["hyperparams"])
        emb_run_id = int(hyper["embedding_run_id"])
        label_key = str(hyper["label_key"])
        algo = str(hyper.get("classifier_algo", "logreg"))

        emb_run = self.store.one("SELECT * FROM runs WHERE id = ?", emb_run_id)
        assert emb_run is not None
        emb = np.load(self.settings.data_dir / "runs" / str(emb_run_id) / "output.npy")
        adata = anndata.read_h5ad(self.settings.data_dir / "samples" / emb_run["sample_id"] / "sample.h5ad")
        if label_key not in adata.obs.columns:
            raise TrainingError(400, f"sample has no obs column {label_key!r}")
        valid = adata.obs[label_key].notna().to_numpy()
        x = np.asarray(emb[valid], dtype=np.float32)
        y = adata.obs[label_key].iloc[valid].astype(str).to_numpy()
        classes, counts = np.unique(y, return_counts=True)
        if classes.size < 2 or int(counts.min()) < 2:
            raise TrainingError(400, "classifier-fit needs at least 2 classes with >= 2 cells each")

        x_tr, x_va, y_tr, y_va = train_test_split(x, y, test_size=0.2, random_state=0, stratify=y)
        if algo == "sgd":
            clf = SGDClassifier(random_state=0, loss="log_loss", early_stopping=True, class_weight="balanced")
        else:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0),
            )
        clf.fit(x_tr, y_tr)

        buf = io.BytesIO()
        sio.dump(clf, buf)
        raw = buf.getvalue()
        hidden_size, label_list, sha256 = validate_skops_bytes(raw)
        preds = clf.predict(x_va)
        metrics = {
            "algo": algo,
            "mode": "cpu_embedding_reuse",
            "embedding_run_id": emb_run_id,
            "hidden_size": hidden_size,
            "classes": label_list,
            "accuracy": float(accuracy_score(y_va, preds)),
            "macro_f1": float(f1_score(y_va, preds, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_va, preds, labels=label_list).tolist(),
            "classifier_sha256": sha256,
        }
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
        return format_training_job(self.store.get_training_job(job_id))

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
        return format_training_job(self.store.get_training_job(job_id))

    async def undeploy_model(self, job_id: int) -> dict:
        job = self.store.get_training_job(job_id)
        if not job:
            raise TrainingError(404, f"no training job {job_id}")
        alias = job.get("deployed_model")
        if not alias:
            raise TrainingError(409, f"training job {job_id} is not deployed")
        await self.client.delete_model(alias)
        self.store.set_training_job(job_id, deployed_model=None)
        return format_training_job(self.store.get_training_job(job_id))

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
