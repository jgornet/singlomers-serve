"""CLI entry point for singlomers-web."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from singlomers_web.app import create_app
from singlomers_web.settings import Settings


def build_settings(argv: list[str] | None = None, env: dict[str, str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(prog="singlomers-web")
    environ = os.environ if env is None else env
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(environ.get("SINGLOMERS_WEB_DATA", "~/.local/share/singlomers-web")),
    )
    parser.add_argument("--switchyard-url", default=environ.get("SWITCHYARD_URL", "http://127.0.0.1:30400"))
    parser.add_argument("--endpoint", action="append", default=[], metavar="NAME=URL")
    parser.add_argument("--spoke-url", default=environ.get("SPOKE_URL"))
    parser.add_argument("--spoke-token-file", type=Path)
    parser.add_argument("--spoke-namespace", default=environ.get("SPOKE_NAMESPACE", "cedana-inference"))
    parser.add_argument("--s3-bucket", default=environ.get("S3_BUCKET"))
    parser.add_argument("--s3-prefix", default=environ.get("S3_PREFIX", "runs"))
    parser.add_argument("--s3-endpoint", default=environ.get("S3_ENDPOINT"))
    parser.add_argument("--s3-region", default=environ.get("S3_REGION"))
    parser.add_argument("--s3-credentials", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--allowed-host", action="append", default=[])
    parser.add_argument("--request-timeout", type=float, default=3600.0)
    parser.add_argument("--max-upload-bytes", type=int, default=4 * 2**30)
    parser.add_argument("--max-uri-bytes", type=int, default=8 * 2**30)
    parser.add_argument("--max-data-bytes", type=int, default=50 * 2**30)
    parser.add_argument(
        "--max-preprocess-nnz",
        type=int,
        default=int(environ.get("MAX_PREPROCESS_NNZ", "240000000")),
        help="the most stored values of the matrix of 1 Preprocess & QC call; set it with the memory limit",
    )
    parser.add_argument("--insecure-key", action="store_true")
    parser.add_argument("--training-s3-prefix", default=environ.get("TRAINING_S3_PREFIX", "training"))
    parser.add_argument("--datasets-s3-prefix", default=environ.get("DATASETS_S3_PREFIX", "datasets"))
    parser.add_argument("--classifiers-s3-prefix", default=environ.get("CLASSIFIERS_S3_PREFIX", "classifiers"))
    parser.add_argument("--nfs-host-path", default=environ.get("TRAINING_NFS_HOST_PATH", "/mnt/cedana-csx"))
    parser.add_argument(
        "--datasets-nfs-dir",
        type=Path,
        default=Path(environ["DATASETS_NFS_DIR"]) if environ.get("DATASETS_NFS_DIR") else None,
    )
    parser.add_argument("--max-concurrent-training", type=int, default=int(environ.get("MAX_CONCURRENT_TRAINING", "1")))
    parser.add_argument("--max-gpu-seconds-cap", type=int, default=int(environ.get("MAX_GPU_SECONDS_CAP", "43200")))
    parser.add_argument("--preempt-mode", default=environ.get("TRAINING_PREEMPT_MODE", "criu"))
    parser.add_argument("--default-train-image", default=environ.get("DEFAULT_TRAIN_IMAGE"))
    args = parser.parse_args(argv)
    endpoints: dict[str, str] = {}
    for item in args.endpoint:
        name, separator, url = item.partition("=")
        if not separator or not name or "/" in name:
            parser.error(f"--endpoint needs NAME=URL with no / in NAME, got {item!r}")
        endpoints[name] = url.rstrip("/")
    settings = Settings(
        data_dir=args.data_dir.expanduser(),
        switchyard_url=args.switchyard_url.rstrip("/"),
        key=environ.get("INFERENCE_KEY") or None,
        endpoints=endpoints,
        spoke_url=args.spoke_url.rstrip("/") if args.spoke_url else None,
        spoke_token=environ.get("SPOKE_TOKEN") or None,
        spoke_token_file=args.spoke_token_file,
        spoke_namespace=args.spoke_namespace,
        s3_bucket=args.s3_bucket,
        s3_prefix=args.s3_prefix.strip("/"),
        s3_endpoint=args.s3_endpoint,
        s3_region=args.s3_region,
        s3_credentials=args.s3_credentials,
        host=args.host,
        port=args.port,
        allowed_hosts=tuple(args.allowed_host) or ("localhost", "127.0.0.1", "[::1]"),
        request_timeout=args.request_timeout,
        max_upload_bytes=args.max_upload_bytes,
        max_uri_bytes=args.max_uri_bytes,
        max_data_bytes=args.max_data_bytes,
        max_preprocess_nnz=args.max_preprocess_nnz,
        insecure_key=args.insecure_key,
        training_s3_prefix=args.training_s3_prefix.strip("/"),
        datasets_s3_prefix=args.datasets_s3_prefix.strip("/"),
        classifiers_s3_prefix=args.classifiers_s3_prefix.strip("/"),
        nfs_host_path=args.nfs_host_path.rstrip("/"),
        datasets_nfs_dir=args.datasets_nfs_dir,
        max_concurrent_training=args.max_concurrent_training,
        max_gpu_seconds_cap=args.max_gpu_seconds_cap,
        preempt_mode=args.preempt_mode,
        default_train_image=args.default_train_image,
    )
    try:
        settings.check()
    except ValueError as error:
        parser.error(str(error))
    return settings


def main(argv: list[str] | None = None) -> None:
    settings = build_settings(argv)
    # numba keeps what it compiles for the neighbour search. It reads the variable at its import, in the derive step.
    os.environ.setdefault("NUMBA_CACHE_DIR", str(settings.data_dir / "cache" / "numba"))
    # 1 process and 1 event loop: the process owns web.db and the run queue.
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, workers=1, log_level="info")
