"""`singlomers-serve`: load 1 model, run 1 warm-up pass, then serve HTTP."""

import argparse
import logging
import os
import time
from pathlib import Path

from .process import apply_torch_threads, prepare_process

logger = logging.getLogger("singlomers_serve")


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="singlomers-serve", description=__doc__)
    parser.add_argument("--model", required=True, help="Directory of a saved singlomers model.")
    parser.add_argument("--model-uri", help="Optional s3:// prefix of trained model weights to download on cold start.")
    parser.add_argument("--model-sha256", help="64-character lowercase hex SHA-256 required with --model-uri.")
    parser.add_argument(
        "--allowed-model-prefix",
        default=os.environ.get("SINGLOMERS_ALLOWED_MODEL_PREFIX"),
        help="Optional allowed s3:// prefix for --model-uri, --classifier-uri, and per-request classifier_uri.",
    )
    parser.add_argument("--model-id", help="The id in GET /v1/models. Defaults to the name of the directory.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tasks", default="embedding,simulation,classification", help="Comma-separated tasks.")
    parser.add_argument("--classifier", help="A skops file of a tissue classifier. Classification needs it.")
    parser.add_argument("--classifier-uri", help="Optional s3:// URI of a .skops classifier to download on cold start.")
    parser.add_argument("--classifier-sha256", help="Optional SHA-256 digest for --classifier-uri.")
    parser.add_argument("--device", help="Defaults to cuda:0 when there is a GPU, else cpu.")
    parser.add_argument("--backend", choices=("torch", "jax"), default="torch", help="The library of the forward.")
    parser.add_argument("--buckets", help="jax only: nodes:edges:centre_cells shapes, separated by commas.")
    parser.add_argument("--threads", type=int, help="CPU threads. Defaults to the CPU limit of the container.")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Deterministic GPU kernels: the same input gives the same bytes, at about 1.5 times the latency.",
    )
    parser.add_argument("--s3-credentials", help="An AWS credentials file for the URI form, read for each request.")
    parser.add_argument("--s3-endpoint", help="The S3 endpoint URL. Defaults to AWS.")
    parser.add_argument("--s3-region", help="The S3 region.")
    parser.add_argument(
        "--max-uri-bytes", type=int, default=8 * 2**30, help="The largest input object of the URI form."
    )
    args = parser.parse_args(argv)
    if args.backend == "jax" and args.device:
        parser.error("--device is for --backend torch. JAX takes its device from JAX_PLATFORMS.")
    if args.backend == "torch" and args.buckets:
        parser.error("--buckets is for --backend jax")
    return args


def parse_buckets(text: str | None):
    """The shapes of --buckets, or `None` for the default of singlomers. Raises `ValueError` for a bad value."""
    if text is None:
        return None
    from singlomers.generation.flax_simulation import PaddedShape

    buckets = []
    for item in text.split(","):
        fields = item.strip().split(":")
        if len(fields) != 3 or not all(field.isdigit() and int(field) > 0 for field in fields):
            raise ValueError(f"bad bucket {item!r}: give nodes:edges:centre_cells, each 1 or more")
        buckets.append(PaddedShape(*(int(field) for field in fields)))
    return tuple(buckets)


def start_jax(text: str | None):
    """Start JAX and parse --buckets. Returns the name of the devices and the buckets. Exits with status 1 when JAX
    has no device, for example with JAX_PLATFORMS=tpu on a node with no TPU, or for a bad --buckets."""
    import jax

    try:
        devices = jax.devices()
    except RuntimeError as error:
        platforms = os.environ.get("JAX_PLATFORMS", "")
        raise SystemExit(f"singlomers-serve: JAX has no device for JAX_PLATFORMS={platforms!r}: {error}") from error
    try:
        return f"{devices[0].platform} x{len(devices)}", parse_buckets(text)
    except ValueError as error:
        raise SystemExit(f"singlomers-serve: --buckets: {error}") from error


def main(argv=None) -> None:
    args = parse(argv)
    # Before torch is imported: OpenMP reads the thread count 1 time.
    threads = prepare_process(args.threads, deterministic=args.deterministic)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch
    import uvicorn

    from .app import create_app
    from .server import Server
    from .storage import S3Settings, download_verified_classifier, download_verified_model

    apply_torch_threads(threads)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    if args.backend == "jax":
        device = "cpu"  # the graph and the collator in torch
        where, buckets = start_jax(args.buckets)
    else:
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        where, buckets = device, None
    tasks = [task for task in args.tasks.split(",") if task]
    s3 = S3Settings(
        Path(args.s3_credentials) if args.s3_credentials else None,
        args.s3_endpoint,
        args.s3_region,
        args.max_uri_bytes,
        args.allowed_model_prefix,
    )

    model_path: str | Path = args.model
    if args.model_uri:
        model_path = download_verified_model(args.model_uri, args.model_sha256, s3, Path("/tmp/model-weights"))
    classifier_path: str | Path | None = args.classifier
    if args.classifier_uri:
        classifier_path = download_verified_classifier(
            args.classifier_uri, args.classifier_sha256, s3, Path("/tmp/model-weights/classifier.skops")
        )

    start = time.perf_counter()
    server = Server.load(model_path, tasks, device, args.model_id, classifier_path, args.backend, buckets)
    loaded = time.perf_counter()
    server.warm_up()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    logger.info(
        "model %s on %s, backend %s, tasks %s, %d threads, deterministic %s: load %.1f s, warm-up %.1f s",
        server.model_id,
        where,
        args.backend,
        sorted(server.pipelines),
        threads,
        args.deterministic,
        loaded - start,
        time.perf_counter() - loaded,
    )
    # 1 process, no reload: there is 1 process to dump.
    uvicorn.run(create_app(server, s3), host=args.host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
