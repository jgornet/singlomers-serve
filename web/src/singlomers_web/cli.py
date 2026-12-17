"""CLI entry point for singlomers-web."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import uvicorn

from singlomers_web.app import create_app
from singlomers_web.settings import Settings
from singlomers_web.store import Store


def _split_csv(items: list[str], raw_env: str | None) -> tuple[str, ...]:
    out: list[str] = []
    for chunk in [*(raw_env.split(",") if raw_env else []), *items]:
        val = chunk.strip().lower()
        if val and val not in out:
            out.append(val)
    return tuple(out)


def _truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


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
    parser.add_argument(
        "--spoke-token-file",
        type=Path,
        default=Path(environ["SPOKE_TOKEN_FILE"]) if environ.get("SPOKE_TOKEN_FILE") else None,
    )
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
    parser.add_argument(
        "--max-batch-embedding-cells",
        type=int,
        default=int(environ.get("MAX_BATCH_EMBEDDING_CELLS", "1000000")),
        help="the most cells of the joint UMAP and Leiden of an embedding batch; above it they use landmarks",
    )
    parser.add_argument(
        "--max-cpu-fit-cells",
        type=int,
        default=int(environ.get("MAX_CPU_FIT_CELLS", "500000")),
        help="the most labeled cells of a CPU classifier-fit from an embedding batch; set it with the memory limit",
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
    parser.add_argument("--public-url", default=environ.get("PUBLIC_URL") or None)
    parser.add_argument("--google-client-id", default=environ.get("GOOGLE_CLIENT_ID") or None)
    parser.add_argument("--github-client-id", default=environ.get("GITHUB_CLIENT_ID") or None)
    parser.add_argument("--admin-email", action="append", default=[])
    parser.add_argument("--admin-github", action="append", default=[])
    parser.add_argument("--revoked-user", action="append", default=[])
    parser.add_argument("--require-auth", action="store_true", default=_truthy(environ.get("AUTH_REQUIRED")))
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
        max_batch_embedding_cells=args.max_batch_embedding_cells,
        max_cpu_fit_cells=args.max_cpu_fit_cells,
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
        public_url=args.public_url.rstrip("/") if args.public_url else None,
        session_secret=environ.get("SESSION_SECRET") or None,
        mcp_key=environ.get("MCP_KEY") or None,
        google_client_id=args.google_client_id or None,
        google_client_secret=environ.get("GOOGLE_CLIENT_SECRET") or None,
        github_client_id=args.github_client_id or None,
        github_client_secret=environ.get("GITHUB_CLIENT_SECRET") or None,
        admin_emails=_split_csv(args.admin_email, environ.get("ADMIN_EMAILS")),
        admin_github_logins=_split_csv(args.admin_github, environ.get("ADMIN_GITHUB_LOGINS")),
        revoked_users=_split_csv(args.revoked_user, environ.get("REVOKED_USERS")),
        require_auth=bool(args.require_auth),
    )
    try:
        settings.check()
    except ValueError as error:
        parser.error(str(error))
    return settings


def _run_users_cli(argv: list[str], environ: dict[str, str] | os._Environ[str]) -> int:
    parser = argparse.ArgumentParser(prog="singlomers-web users")
    default_data = Path(environ.get("SINGLOMERS_WEB_DATA", "~/.local/share/singlomers-web"))
    sub = parser.add_subparsers(dest="action", required=True)

    p_list = sub.add_parser("list", help="list users who have signed in")
    p_list.add_argument("--data-dir", type=Path, default=default_data)
    p_list.add_argument("--json", action="store_true")

    p_rev = sub.add_parser("revoke", help="revoke a user by id, email, or GitHub login")
    p_rev.add_argument("target")
    p_rev.add_argument("--reason", default="")
    p_rev.add_argument("--data-dir", type=Path, default=default_data)

    p_unrev = sub.add_parser("unrevoke", help="restore a revoked user")
    p_unrev.add_argument("target")
    p_unrev.add_argument("--data-dir", type=Path, default=default_data)

    p_adm = sub.add_parser("admin", help="grant or remove administrator privileges")
    p_adm.add_argument("target")
    p_adm.add_argument("--remove", action="store_true")
    p_adm.add_argument("--data-dir", type=Path, default=default_data)

    args = parser.parse_args(argv)
    data_dir = args.data_dir.expanduser()
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    store = Store(data_dir / "web.db")
    try:
        if args.action == "list":
            rows = store.list_users()
            if args.json:
                print(json.dumps(rows, indent=2))
                return 0
            for r in rows:
                status = "REVOKED" if r["revoked"] else ("ADMIN" if r["is_admin"] else "ACTIVE")
                email_part = f" <{r['email']}>" if r["email"] and r["email"] != r["login"] else ""
                print(
                    f"{r['id']}\t{status}\t{r['provider']}:{r['login']}{email_part}\t"
                    f"samples={r['samples_count']} runs={r['runs_count']} last_seen={r['last_seen_at']}"
                )
            return 0
        found = store.find_user(args.target)
        if found is None:
            print(f"error: unknown user {args.target!r}", file=sys.stderr)
            return 1
        uid = int(found["id"])
        if args.action == "revoke":
            updated = store.set_user_revoked(uid, True, args.reason or None)
            assert updated is not None
            print(f"revoked user {uid} ({updated['provider']}:{updated['login']})")
            return 0
        if args.action == "unrevoke":
            updated = store.set_user_revoked(uid, False)
            assert updated is not None
            print(f"restored user {uid} ({updated['provider']}:{updated['login']})")
            return 0
        updated = store.set_user_admin(uid, not args.remove)
        assert updated is not None
        state_word = "removed admin from" if args.remove else "granted admin to"
        print(f"{state_word} user {uid} ({updated['provider']}:{updated['login']})")
        return 0
    finally:
        store.close()


def _run_dataset_cli(argv: list[str], environ: dict[str, str] | os._Environ[str]) -> int:
    parser = argparse.ArgumentParser(prog="singlomers-web dataset")
    default_data = Path(environ.get("SINGLOMERS_WEB_DATA", "~/.local/share/singlomers-web"))
    sub = parser.add_subparsers(dest="action", required=True)
    p_reg = sub.add_parser("register", help="register a staged NFS dataset in web.db")
    p_reg.add_argument("--id", required=True, dest="ds_id")
    p_reg.add_argument("--name", default="")
    p_reg.add_argument("--s3-uri", required=True)
    p_reg.add_argument("--nfs-path", default="")
    p_reg.add_argument("--has-manifest", action="store_true")
    p_reg.add_argument("--has-weights", action="store_true")
    p_reg.add_argument("--ready", action="store_true")
    p_reg.add_argument("--data-dir", type=Path, default=default_data)
    args = parser.parse_args(argv)
    if not args.s3_uri.startswith("s3://"):
        print("error: --s3-uri must start with s3://", file=sys.stderr)
        return 1
    data_dir = args.data_dir.expanduser()
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    store = Store(data_dir / "web.db")
    try:
        store.upsert_dataset(
            id=args.ds_id,
            name=(args.name or args.ds_id).strip(),
            s3_uri=args.s3_uri,
            nfs_path=args.nfs_path or f"/mnt/datasets/{args.ds_id}",
            has_manifest=1 if args.has_manifest else 0,
            has_weights=1 if args.has_weights else 0,
            state="ready" if args.ready else "staging",
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        print(json.dumps(store.get_dataset(args.ds_id)))
        return 0
    finally:
        store.close()


def main(argv: list[str] | None = None) -> None:
    effective = sys.argv[1:] if argv is None else argv
    if effective and effective[0] == "users":
        raise SystemExit(_run_users_cli(effective[1:], os.environ))
    if effective and effective[0] == "dataset":
        raise SystemExit(_run_dataset_cli(effective[1:], os.environ))
    settings = build_settings(argv)
    # numba keeps what it compiles for the neighbour search. It reads the variable at its import, in the derive step.
    os.environ.setdefault("NUMBA_CACHE_DIR", str(settings.data_dir / "cache" / "numba"))
    # 1 process and 1 event loop: the process owns web.db and the run queue.
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, workers=1, log_level="info")
