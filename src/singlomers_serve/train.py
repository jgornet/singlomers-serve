"""`singlomers-train`: CRIU-safe Flax training (ALS + ad-hoc fine-tune) and `.skops` classifier fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .process import prepare_process
from .storage import S3Session, S3Settings, split_uri

logger = logging.getLogger("singlomers_serve.train")

RECIPES = ("fine-tune", "als-finetune", "als-pretrain", "classifier-fit")
MAX_SINGLE_GPU_PARAMS = 350_000_000
MIN_MATCHED_GENES = 50
FLAX_CHECKPOINT_FILES = ("config.json", "model.safetensors", "optimizer.safetensors", "trainer_state.json")


def parse_train_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="singlomers-train", description=__doc__)
    parser.add_argument("--recipe", required=True, choices=RECIPES)
    parser.add_argument("--base-model", default="/models/current")
    parser.add_argument("--base-model-uri")
    parser.add_argument("--base-model-sha256")
    parser.add_argument("--allowed-model-prefix")
    parser.add_argument("--input-uris", help="Comma-separated s3:// URIs of .h5ad files.")
    parser.add_argument("--dataset-dir", help="Read-only Filestore LMDB dataset directory.")
    parser.add_argument("--output-prefix-uri", required=True, help="s3://bucket/training/<job-id> prefix.")
    parser.add_argument("--resume-from-uri", help="s3://.../checkpoints/latest.json pointer.")
    parser.add_argument("--s3-credentials", type=Path)
    parser.add_argument("--s3-endpoint")
    parser.add_argument("--s3-region")
    parser.add_argument("--work-dir", default="/tmp/work")
    parser.add_argument("--xla-cache-dir")
    parser.add_argument("--preempt-mode", choices=("criu", "graceful_sigterm"), default="criu")
    parser.add_argument("--promote-checkpoint", choices=("best_spearman", "best_loss"), default="best_spearman")
    parser.add_argument("--run-als-eval", action="store_true")
    parser.add_argument("--allow-large-model", action="store_true")
    parser.add_argument("--sample-key")
    parser.add_argument("--gene-id-column")
    parser.add_argument("--normalize-raw-counts", action="store_true")
    parser.add_argument("--coord-scale-pitch", type=float)
    parser.add_argument("--radius", type=float, default=20.0)
    parser.add_argument("--knn", type=int)
    parser.add_argument("--num-hops", type=int, default=2)
    parser.add_argument("--min-cells-per-sample", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2.2e-4)
    parser.add_argument("--optimizer", choices=("adam", "adafactor", "muon"), default="muon")
    parser.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="wsd")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--decay-steps", type=int, default=0)
    parser.add_argument("--end-factor", type=float, default=0.0)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--use-remat", action="store_true")
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--max-edges", type=int)
    parser.add_argument("--sampler-mode", default="shuffled")
    parser.add_argument("--select-best-on", choices=("val", "holdout"), default="val")
    parser.add_argument("--save-every-n-epochs", type=int, default=1)
    parser.add_argument("--max-gpu-seconds", type=int, default=14400)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--num-threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    # Classifier-fit arguments
    parser.add_argument("--label-key")
    parser.add_argument("--classifier-algo", choices=("logreg", "sgd"), default="logreg")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--device")
    # Internal epoch-sync hook flag
    parser.add_argument("--_sync-epoch", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def canonical_model_sha256(model_dir: Path) -> str:
    """Canonical SHA-256 of (config.json || model.safetensors) for immutable Model deployment."""
    hasher = hashlib.sha256()
    for fname in ("config.json", "model.safetensors"):
        path = model_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"missing {path} in model directory")
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def count_model_parameters(model_dir: Path) -> int:
    """Read parameter count from safetensors header without allocating GPU memory."""
    sf_path = model_dir / "model.safetensors"
    if sf_path.is_file():
        from safetensors import safe_open

        total = 0
        with safe_open(str(sf_path), framework="numpy") as f:
            for key in f.keys():
                shape = f.get_slice(key).get_shape()
                n = 1
                for dim in shape:
                    n *= int(dim)
                total += n
        return total
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    hidden = int(cfg.get("hidden_size", 512))
    layers = int(cfg.get("num_hidden_layers", 12))
    genes = int(cfg.get("num_genes", 18289))
    return layers * 12 * hidden * hidden + 2 * genes * hidden


def enforce_param_limit(base_dir: Path, *, allow_large: bool = False, max_params: int = MAX_SINGLE_GPU_PARAMS) -> int:
    params = count_model_parameters(base_dir)
    if params > max_params and not allow_large:
        raise ValueError(
            f"base model at {base_dir} has {params:,} parameters, exceeding the single-GPU limit of "
            f"{max_params:,}; pass --allow-large-model to override"
        )
    return params


def check_allowed_prefix(uri: str, allowed_prefix: str | None) -> None:
    split_uri(uri)
    if allowed_prefix and not uri.startswith(allowed_prefix):
        raise ValueError(f"{uri!r} is outside allowed prefix {allowed_prefix!r}")


def resolve_base_model(args: argparse.Namespace, s3_cfg: S3Settings, work: Path) -> Path:
    if not args.base_model_uri:
        return Path(args.base_model)
    check_allowed_prefix(args.base_model_uri, args.allowed_model_prefix)
    dest = work / "base-model"
    dest.mkdir(parents=True, exist_ok=True)
    with S3Session(s3_cfg) as s3:
        for fname in ("config.json", "model.safetensors"):
            (dest / fname).write_bytes(s3.read(f"{args.base_model_uri.rstrip('/')}/{fname}"))
    if args.base_model_sha256:
        actual = canonical_model_sha256(dest)
        if actual != args.base_model_sha256:
            raise ValueError(f"base model SHA-256 mismatch: expected {args.base_model_sha256}, got {actual}")
    return dest


def validate_h5ad_gene_overlap(
    adata_paths: list[Path],
    base_gene_ids: list[str] | None,
    gene_id_column: str | None,
    min_genes: int = MIN_MATCHED_GENES,
) -> dict[str, int]:
    """Fail fast before allocating GPU optimizer state when a sample matches fewer than `min_genes`."""
    import anndata

    counts: dict[str, int] = {}
    vocab = set(base_gene_ids) if base_gene_ids else None
    for path in adata_paths:
        adata = anndata.read_h5ad(path, backed="r")
        try:
            if gene_id_column:
                if gene_id_column not in adata.var.columns:
                    raise ValueError(f"{path.name}: adata.var has no column {gene_id_column!r}")
                genes = [str(g) for g in adata.var[gene_id_column].tolist()]
            else:
                genes = [str(g) for g in adata.var_names.tolist()]
        finally:
            if getattr(adata, "file", None) is not None:
                adata.file.close()
        matched = len(set(genes) & vocab) if vocab is not None else len(set(genes))
        counts[path.name] = matched
        if matched < min_genes:
            raise ValueError(f"{path.name}: matched {matched} genes against base model (minimum {min_genes})")
    return counts


def _flat_ids(vocabulary) -> list[str] | None:
    """The gene IDs of a vocabulary of `config.json`: 1 list of IDs for each channel, or 1 ID for each channel."""
    if not vocabulary:
        return None
    return [str(g) for entry in vocabulary for g in ([entry] if isinstance(entry, str) else entry)]


def _scan_inputs(paths: list[Path], args: argparse.Namespace) -> list[dict]:
    from singlomers.data.sanity import scan_h5ad_stats

    key = args.gene_id_column or "index"
    return [
        {**scan_h5ad_stats(p, sample_key=args.sample_key, gene_key=key, discover_layers=False), "name": p.name}
        for p in paths
    ]


def upload_epoch_atomic(
    s3_cfg: S3Settings,
    prefix_uri: str,
    epoch: int,
    latest_dir: Path,
    progress: dict,
) -> None:
    """Upload immutable Flax epoch checkpoint, then flip latest.json and progress.json, and prune epoch-2."""
    base = prefix_uri.rstrip("/")
    epoch_uri = f"{base}/checkpoints/epoch-{epoch}"
    with S3Session(s3_cfg) as s3:
        for fname in FLAX_CHECKPOINT_FILES:
            fpath = latest_dir / fname
            if fpath.is_file():
                if hasattr(s3, "upload_file"):
                    s3.upload_file(fpath, f"{epoch_uri}/{fname}", "application/octet-stream")
                else:
                    s3.write(f"{epoch_uri}/{fname}", fpath.read_bytes(), "application/octet-stream")
        s3.write(
            f"{base}/checkpoints/latest.json",
            json.dumps({"epoch": epoch, "prefix": epoch_uri}).encode(),
            "application/json",
        )
        s3.write(f"{base}/progress.json", json.dumps(progress).encode(), "application/json")
        if epoch >= 2:
            s3.delete_prefix(f"{base}/checkpoints/epoch-{epoch - 2}/")


def restore_flax_latest_from_s3(resume_uri: str, s3_cfg: S3Settings, dest_latest_dir: Path) -> int | None:
    """Download the Flax latest checkpoint referenced by `latest.json` into `dest_latest_dir`.

    Returns ``None`` if `latest.json` does not exist yet (first generation of a `graceful_sigterm` job).
    """
    from .server import TaskError

    dest_latest_dir.mkdir(parents=True, exist_ok=True)
    with S3Session(s3_cfg) as s3:
        try:
            raw = s3.read(resume_uri)
        except TaskError as exc:
            msg = str(exc)
            if "status 404" in msg or "NoSuchKey" in msg or "NotFound" in msg:
                logger.info("No existing resume pointer at %s; starting fresh from epoch 0", resume_uri)
                return None
            raise
        pointer = json.loads(raw.decode("utf-8"))
        epoch_prefix = str(pointer["prefix"]).rstrip("/")
        for fname in FLAX_CHECKPOINT_FILES:
            dest = dest_latest_dir / fname
            if hasattr(s3, "download_file"):
                s3.download_file(f"{epoch_prefix}/{fname}", dest)
            else:
                dest.write_bytes(s3.read(f"{epoch_prefix}/{fname}"))
    return int(pointer["epoch"])


def _locate_singlomers_script(rel_path: str) -> Path:
    import singlomers

    pkg_root = Path(singlomers.__file__).resolve().parents[2]
    candidate = pkg_root / rel_path
    if candidate.is_file():
        return candidate
    for env_var in ("SINGLOMERS_REPO", "SINGLOMERS_EXAMPLES_DIR"):
        if val := os.environ.get(env_var):
            p = Path(val) / rel_path
            if p.is_file():
                return p
    raise FileNotFoundError(f"could not locate {rel_path} relative to {pkg_root}")


def _upload_directory(s3: S3Session, local_dir: Path, s3_prefix: str, files: tuple[str, ...]) -> None:
    base = s3_prefix.rstrip("/")
    for fname in files:
        fpath = local_dir / fname
        if fpath.is_file():
            if hasattr(s3, "upload_file"):
                s3.upload_file(fpath, f"{base}/{fname}", "application/octet-stream")
            else:
                s3.write(f"{base}/{fname}", fpath.read_bytes(), "application/octet-stream")


def _flax_dtype(precision: str) -> str:
    return "bfloat16" if precision in ("bf16", "fp16") else "float32"


def build_flax_argv(
    args: argparse.Namespace,
    base_dir: Path,
    out_dir: Path,
    local_inputs: list[Path],
    post_epoch_cmd: str | None = None,
) -> list[str]:
    num_threads = args.num_threads if args.num_threads is not None else (1 if args.preempt_mode == "criu" else 4)
    argv = [
        "--model_name_or_path",
        str(base_dir),
        "--output_dir",
        str(out_dir),
        "--optimizer",
        args.optimizer,
        "--lr_schedule",
        args.lr_schedule,
        "--learning_rate",
        str(args.learning_rate),
        "--warmup_steps",
        str(args.warmup_steps),
        "--decay_steps",
        str(args.decay_steps),
        "--end_factor",
        str(args.end_factor),
        "--dtype",
        _flax_dtype(args.precision),
        "--batch_size",
        str(args.batch_size),
        "--grad_accum_steps",
        str(args.grad_accum_steps),
        "--num_epochs",
        str(args.epochs),
        "--save_every_n_epochs",
        str(args.save_every_n_epochs),
        "--select_best_on",
        args.select_best_on,
        "--sampler_mode",
        args.sampler_mode,
        "--num_threads",
        str(num_threads),
        "--seed",
        str(args.seed),
        "--on_overflow",
        "clip",
    ]
    if args.recipe == "als-pretrain":
        argv.append("--random_init")
    if args.use_remat:
        argv.append("--use_remat")
    if args.steps_per_epoch is not None:
        argv.extend(["--steps_per_epoch", str(args.steps_per_epoch)])
    if args.max_nodes is not None:
        argv.extend(["--max_nodes", str(args.max_nodes)])
    if args.max_edges is not None:
        argv.extend(["--max_edges", str(args.max_edges)])
    if args.xla_cache_dir:
        argv.extend(["--xla_cache_dir", str(args.xla_cache_dir)])
    if args.dataset_dir:
        ds = Path(args.dataset_dir)
        argv.extend(["--train_cache_dir", str(ds / "train")])
        if (ds / "val").is_dir():
            argv.extend(["--val_cache_dir", str(ds / "val")])
        if (ds / "holdout").is_dir():
            argv.extend(["--holdout_cache_dir", str(ds / "holdout")])
        weights_file = ds / "train_sample_weights.json"
        if weights_file.is_file() and args.sampler_mode == "weighted":
            argv.extend(["--sample_weights_path", str(weights_file)])
    else:
        argv.extend(["--adata_path", ",".join(str(p) for p in local_inputs)])
        if args.sample_key:
            argv.extend(["--sample_key", args.sample_key])
        if args.gene_id_column:
            argv.extend(["--gene_id_column", args.gene_id_column])
        if args.normalize_raw_counts:
            argv.append("--normalize_raw_counts")
        if args.coord_scale_pitch is not None:
            argv.extend(["--coord_scale_pitch", str(args.coord_scale_pitch)])
        if args.knn is not None:
            argv.extend(["--knn", str(args.knn)])
        else:
            argv.extend(["--radius", str(args.radius)])
        argv.extend(["--num_hops", str(args.num_hops), "--min_cells_per_sample", str(args.min_cells_per_sample)])
    if post_epoch_cmd:
        argv.extend(["--post_epoch_cmd", post_epoch_cmd])
    argv.extend(["--sanity_mode", "off"])  # run_flax_train() ran the checks before the trainer starts
    return argv


def run_als_eval_subprocess(
    base_dir: Path,
    promoted_dir: Path,
    dataset_dir: Path,
    out_json: Path,
    device: str | None = None,
) -> dict:
    """Invoke `examples/als/evaluate_als.py` in a fresh subprocess after JAX exits."""
    eval_script = _locate_singlomers_script("examples/als/evaluate_als.py")
    cmd = [
        sys.executable,
        str(eval_script),
        "--baseline-model",
        str(base_dir),
        "--trained-model",
        str(promoted_dir),
        "--cache-root",
        str(dataset_dir),
        "--output",
        str(out_json),
    ]
    if device:
        cmd.extend(["--device", device])
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def fit_classifier_arrays(
    embeddings,
    labels,
    *,
    algo: str = "logreg",
    val_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[object, dict]:
    """Fit a skops-safe tissue classifier (`StandardScaler + LogisticRegression` default, or `SGDClassifier`)."""
    import io

    import numpy as np
    import skops.io as sio
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray([str(v) for v in labels])
    classes, counts = np.unique(y, return_counts=True)
    if classes.size < 2:
        raise ValueError(f"classifier-fit requires at least 2 distinct classes, got {classes.tolist()}")
    if int(counts.min()) < 2:
        raise ValueError(f"every class needs at least 2 cells; smallest class has {int(counts.min())}")

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=val_fraction, random_state=seed, stratify=y
    )
    if algo == "sgd":
        clf = SGDClassifier(
            random_state=seed,
            loss="log_loss",
            early_stopping=True,
            validation_fraction=0.1,
            class_weight="balanced",
        )
    else:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
        )
    clf.fit(x_train, y_train)
    buf = io.BytesIO()
    sio.dump(clf, buf)
    buf.seek(0)
    untrusted = sio.get_untrusted_types(file=buf)
    if untrusted:
        raise ValueError(f"fitted classifier has untrusted skops types: {sorted(untrusted)}")

    preds = clf.predict(x_val)
    label_list = [str(c) for c in clf.classes_]
    prec, rec, f1, sup = precision_recall_fscore_support(y_val, preds, labels=label_list, zero_division=0)
    metrics = {
        "algo": algo,
        "hidden_size": int(x.shape[1]),
        "classes": label_list,
        "train_cells": int(x_train.shape[0]),
        "val_cells": int(x_val.shape[0]),
        "accuracy": float(accuracy_score(y_val, preds)),
        "macro_f1": float(f1_score(y_val, preds, average="macro", zero_division=0)),
        "per_class": {
            lbl: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i, lbl in enumerate(label_list)
        },
        "confusion_matrix": confusion_matrix(y_val, preds, labels=label_list).tolist(),
    }
    return clf, metrics


def run_classifier_fit(args: argparse.Namespace, s3_cfg: S3Settings, work: Path) -> dict:
    """Embed uploaded tissue sample(s) with `with_centre_cells=False` and fit a verified `.skops` classifier."""
    import io

    import anndata
    import numpy as np
    import skops.io as sio
    import torch

    from .server import Server

    if not args.label_key:
        raise ValueError("classifier-fit requires --label-key")
    if not args.input_uris:
        raise ValueError("classifier-fit requires --input-uris")
    base_dir = resolve_base_model(args, s3_cfg, work)
    in_dir = work / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    input_uris = [u.strip() for u in args.input_uris.split(",") if u.strip()]
    local_paths: list[Path] = []
    with S3Session(s3_cfg) as s3:
        for idx, uri in enumerate(input_uris):
            p = in_dir / f"input_{idx}.h5ad"
            p.write_bytes(s3.read(uri))
            local_paths.append(p)

    from singlomers.data.sanity import check_training_inputs, valid_label_mask
    from singlomers.data.tissue_graph import build_tissue_graph

    from .server import _gene_ids

    base_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    base_vocab = base_cfg.get("gene_vocabulary") or base_cfg.get("gene_ids")
    adatas = [anndata.read_h5ad(p) for p in local_paths]
    for p, adata in zip(local_paths, adatas, strict=True):
        if args.label_key not in adata.obs.columns:
            raise ValueError(f"{p.name}: adata.obs has no column {args.label_key!r}")
    check_training_inputs(
        _scan_inputs(local_paths, args),
        recipe="classifier-fit",
        target_vocabulary=base_vocab,
        min_cells_per_sample=args.min_cells_per_sample,
        labels_per_sample=[adata.obs[args.label_key].tolist() for adata in adatas],
    ).raise_if_failed()

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    server = Server.load(str(base_dir), ["embedding"], device, model_id="base")
    base_vocab_of_model = server.model.config.gene_vocabulary
    all_emb, all_labels = [], []
    for adata in adatas:
        # The whole tissue first: an unlabelled cell is a neighbour of a labelled cell (open question 25).
        graph = build_tissue_graph(
            adata,
            sample_key=args.sample_key,
            radius=None if args.knn is not None else args.radius,
            knn=args.knn,
            min_cells_per_sample=args.min_cells_per_sample,
            sanity_mode="off",
        )
        emb = server.pipelines["embedding"](
            graph,
            num_workers=0,
            with_centre_cells=False,
            num_hops=args.num_hops,
            # A model with no vocabulary reads the genes in its own order, as the pipeline does with no IDs.
            gene_vocabulary=_gene_ids(adata, args.gene_id_column or "index") if base_vocab_of_model else None,
            sanity_mode="off",
        )
        labels = adata.obs[args.label_key].iloc[graph.cells.numpy()]  # graph.cells holds input rows, in order
        valid = valid_label_mask(labels)
        all_emb.append(np.asarray(emb, dtype=np.float32)[valid])
        all_labels.extend(labels.astype(str).str.strip().to_numpy()[valid].tolist())

    clf, metrics = fit_classifier_arrays(
        np.concatenate(all_emb, axis=0),
        all_labels,
        algo=args.classifier_algo,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    buf = io.BytesIO()
    sio.dump(clf, buf)
    skops_bytes = buf.getvalue()
    sha256 = hashlib.sha256(skops_bytes).hexdigest()
    metrics["classifier_sha256"] = sha256
    base = args.output_prefix_uri.rstrip("/")
    with S3Session(s3_cfg) as s3:
        s3.write(f"{base}/classifier/classifier.skops", skops_bytes, "application/octet-stream")
        s3.write(f"{base}/metrics.json", json.dumps(metrics).encode(), "application/json")
        s3.write(f"{base}/progress.json", json.dumps({"status": "done", "metrics": metrics}).encode(), "application/json")
    return metrics


def _handle_epoch_hook(args: argparse.Namespace, s3_cfg: S3Settings) -> None:
    kind = os.environ.get("SINGLOMERS_ARTIFACT_KIND", "")
    artifact_path = Path(os.environ.get("SINGLOMERS_ARTIFACT_PATH", ""))
    epoch = int(os.environ.get("SINGLOMERS_EPOCH", "0"))
    if kind != "latest" or not artifact_path.is_dir():
        return
    state_file = artifact_path / "trainer_state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    history = state.get("history", [])
    latest_entry = history[-1] if history else {}
    progress = {
        "status": "running",
        "epoch": epoch + 1,
        "total_epochs": args.epochs,
        "best_loss": state.get("best_loss"),
        "best_spearman": state.get("best_spearman"),
        "best_holdout_loss": state.get("best_holdout_loss"),
        "best_holdout_spearman": state.get("best_holdout_spearman"),
        "clip_count": state.get("clip_count", 0),
        "latest": latest_entry,
        "history": history,
    }
    upload_epoch_atomic(s3_cfg, args.output_prefix_uri, epoch + 1, artifact_path, progress)
    try:
        (artifact_path.parent / ".last_uploaded_epoch").write_text(str(epoch + 1), encoding="utf-8")
    except OSError:
        pass


def run_flax_train(args: argparse.Namespace, s3_cfg: S3Settings, work: Path) -> dict:
    """Run Flax training (`fine-tune`, `als-finetune`, or `als-pretrain`) and upload final artifacts."""
    import importlib.util

    base_dir = resolve_base_model(args, s3_cfg, work)
    enforce_param_limit(base_dir, allow_large=args.allow_large_model)

    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    base_vocab = cfg.get("gene_vocabulary") or cfg.get("gene_ids")  # CIFM configs hold gene_vocabulary

    local_inputs: list[Path] = []
    if not args.dataset_dir:
        if not args.input_uris:
            raise ValueError(f"{args.recipe} requires --input-uris or --dataset-dir")
        in_dir = work / "inputs"
        in_dir.mkdir(parents=True, exist_ok=True)
        with S3Session(s3_cfg) as s3:
            for idx, uri in enumerate(u.strip() for u in args.input_uris.split(",") if u.strip()):
                p = in_dir / f"input_{idx}.h5ad"
                p.write_bytes(s3.read(uri))
                local_inputs.append(p)
        from singlomers.data.sanity import check_training_inputs

        check_training_inputs(
            _scan_inputs(local_inputs, args),
            recipe=args.recipe,
            normalize_raw_counts=args.normalize_raw_counts,
            target_vocabulary=base_vocab,
            min_cells_per_sample=args.min_cells_per_sample,
        ).raise_if_failed()
        validate_h5ad_gene_overlap(local_inputs, _flat_ids(base_vocab), args.gene_id_column)
    else:
        from singlomers.data.sanity import check_lmdb_cache_inputs

        dataset = Path(args.dataset_dir)
        check_lmdb_cache_inputs(
            dataset / "train", base_vocab, args.sampler_mode, dataset / "train_sample_weights.json"
        ).raise_if_failed()

    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_from_uri:
        restore_flax_latest_from_s3(args.resume_from_uri, s3_cfg, out_dir / "latest")

    # Install SIGTERM handler for graceful_sigterm preemption mode.
    def _on_sigterm(signum, frame):
        latest_dir = out_dir / "latest"
        if latest_dir.is_dir() and (latest_dir / "trainer_state.json").is_file():
            state = json.loads((latest_dir / "trainer_state.json").read_text(encoding="utf-8"))
            ep = int(state.get("epoch", 0)) + 1
            marker = out_dir / ".last_uploaded_epoch"
            already = int(marker.read_text().strip()) if marker.is_file() else 0
            progress = {
                "status": "preempted",
                "epoch": ep,
                "total_epochs": args.epochs,
                "history": state.get("history", []),
            }
            if ep <= already:
                with S3Session(s3_cfg) as s3:
                    s3.write(
                        f"{args.output_prefix_uri.rstrip('/')}/progress.json",
                        json.dumps(progress).encode(),
                        "application/json",
                    )
            else:
                upload_epoch_atomic(s3_cfg, args.output_prefix_uri, ep, latest_dir, progress)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)

    hook_parts = [
        sys.executable,
        "-m",
        "singlomers_serve.train",
        "--_sync-epoch",
        "--recipe",
        args.recipe,
        "--output-prefix-uri",
        args.output_prefix_uri,
        "--epochs",
        str(args.epochs),
    ]
    if args.s3_credentials:
        hook_parts.extend(["--s3-credentials", str(args.s3_credentials)])
    if args.s3_endpoint:
        hook_parts.extend(["--s3-endpoint", args.s3_endpoint])
    if args.s3_region:
        hook_parts.extend(["--s3-region", args.s3_region])
    hook_cmd = " ".join(hook_parts)

    flax_script = _locate_singlomers_script("examples/flax/pretrain_cifm.py")
    spec = importlib.util.spec_from_file_location("singlomers_pretrain_cifm", flax_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    started = time.perf_counter()
    flax_argv = build_flax_argv(args, base_dir, out_dir, local_inputs, post_epoch_cmd=hook_cmd)
    trainer_values = mod.main(flax_argv)
    elapsed = time.perf_counter() - started

    promoted_name = args.promote_checkpoint
    promoted_dir = out_dir / promoted_name
    if not (promoted_dir / "model.safetensors").is_file():
        promoted_dir = out_dir / "latest"
        promoted_name = "latest"
    model_sha256 = canonical_model_sha256(promoted_dir)

    als_eval = None
    if args.run_als_eval and args.dataset_dir and (Path(args.dataset_dir) / "als_manifest.csv").is_file():
        als_eval = run_als_eval_subprocess(
            base_dir,
            promoted_dir,
            Path(args.dataset_dir),
            work / "als_eval.json",
            device=args.device,
        )

    def _clean_float(val):
        import math

        return None if (isinstance(val, float) and not math.isfinite(val)) else val

    manifest = {
        "recipe": args.recipe,
        "promoted_checkpoint": promoted_name,
        "model_sha256": model_sha256,
        "elapsed_seconds": round(elapsed, 2),
        "epochs_completed": int(trainer_values.get("epoch", -1)) + 1,
        "best_loss": _clean_float(trainer_values.get("best_loss")),
        "best_spearman": _clean_float(trainer_values.get("best_spearman")),
        "best_holdout_loss": _clean_float(trainer_values.get("best_holdout_loss")),
        "best_holdout_spearman": _clean_float(trainer_values.get("best_holdout_spearman")),
    }
    metrics = {
        **manifest,
        "history": trainer_values.get("history", []),
    }
    if als_eval is not None:
        metrics["als_eval"] = als_eval

    base_uri = args.output_prefix_uri.rstrip("/")
    with S3Session(s3_cfg) as s3:
        _upload_directory(s3, promoted_dir, f"{base_uri}/model", ("config.json", "model.safetensors"))
        s3.write(f"{base_uri}/model/training_manifest.json", json.dumps(manifest).encode(), "application/json")
        for ckpt_name in ("best_spearman", "best_loss"):
            cdir = out_dir / ckpt_name
            if cdir.is_dir():
                _upload_directory(s3, cdir, f"{base_uri}/{ckpt_name}", ("config.json", "model.safetensors", "trainer_state.json"))
        s3.write(f"{base_uri}/metrics.json", json.dumps(metrics).encode(), "application/json")
        s3.write(
            f"{base_uri}/progress.json",
            json.dumps({"status": "done", "epoch": manifest["epochs_completed"], "total_epochs": args.epochs, "history": metrics["history"]}).encode(),
            "application/json",
        )
    return metrics


def main(argv=None) -> None:
    args = parse_train_args(argv)
    # Before importing torch or jax: prevent 75% VRAM preallocation and fix thread count for CRIU.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    prepare_process(args.threads)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    s3_cfg = S3Settings(args.s3_credentials, args.s3_endpoint, args.s3_region)
    if args._sync_epoch:
        _handle_epoch_hook(args, s3_cfg)
        return

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if args.recipe == "classifier-fit":
        run_classifier_fit(args, s3_cfg, work)
    else:
        run_flax_train(args, s3_cfg, work)


if __name__ == "__main__":
    main()
