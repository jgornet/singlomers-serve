"""Start fake Switchyard and singlomers-web (Go + PostgreSQL + ExecDispatcher, or FastAPI) for Playwright E2E."""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import anndata
import numpy as np
import pandas as pd
import scipy.sparse
import uvicorn

# Allow importing tests.fake_switchyard from web/
WEB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WEB_ROOT.parent
if str(WEB_ROOT) not in sys.path:
    sys.path.insert(0, str(WEB_ROOT))

from tests.fake_switchyard import make_fake  # noqa: E402


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def write_fixture_h5ad(path: Path, seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    cells, genes = 48, 8
    linear = rng.uniform(0.2, 4.0, size=(cells, genes))
    x = np.log1p(linear / linear.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)  # CP10K log1p
    # Lay cells out in a 6x8 grid so every cell has neighbours within radius 20 and lasso hits cells reliably
    gx, gy = np.meshgrid(np.linspace(10, 80, 8), np.linspace(10, 60, 6))
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)
    obs = pd.DataFrame(
        {
            "<img src=x onerror=window.__xss=1>": pd.Categorical([f"group_{i % 3}" for i in range(cells)]),
            "score": np.linspace(0.0, 1.0, cells, dtype=np.float32),
        },
        index=[f"cell_{i}" for i in range(cells)],
    )
    var = pd.DataFrame(
        {"symbol": [f"GENE{i}" for i in range(genes)]},
        index=[f"ENSG{i:011d}" for i in range(genes)],
    )
    adata = anndata.AnnData(X=scipy.sparse.csr_matrix(x), obs=obs, var=var)
    adata.obsm["spatial"] = coords
    adata.write_h5ad(path)


class _FakeS3Store:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.objects: dict[tuple[str, str], bytes] = {}


def _start_fake_s3(port: int) -> ThreadingHTTPServer:
    store = _FakeS3Store()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _parse_key(self) -> tuple[str, str]:
            path = urlparse(self.path).path.lstrip("/")
            parts = path.split("/", 1)
            return parts[0], (parts[1] if len(parts) > 1 else "")

        def do_PUT(self) -> None:  # noqa: N802
            bucket, key = self._parse_key()
            copy_src = self.headers.get("x-amz-copy-source")
            if copy_src:
                src_parts = copy_src.lstrip("/").split("/", 1)
                with store.lock:
                    data = store.objects.get((src_parts[0], src_parts[1]), b"")
                    store.objects[(bucket, key)] = data
                etag = hashlib.md5(data).hexdigest()  # noqa: S324
                body = f'<CopyObjectResult><ETag>"{etag}"</ETag></CopyObjectResult>'.encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            length = int(self.headers.get("Content-Length", "0"))
            data = self.rfile.read(length) if length > 0 else b""
            with store.lock:
                store.objects[(bucket, key)] = data
            etag = hashlib.md5(data).hexdigest()  # noqa: S324
            self.send_response(200)
            self.send_header("ETag", f'"{etag}"')
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            bucket, key = self._parse_key()
            with store.lock:
                data = store.objects.get((bucket, key))
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                start_s, end_s = rng_hdr[6:].split("-", 1)
                start = int(start_s)
                end = int(end_s) if end_s else len(data) - 1
                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_HEAD(self) -> None:  # noqa: N802
            bucket, key = self._parse_key()
            with store.lock:
                data = store.objects.get((bucket, key))
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()

        def do_DELETE(self) -> None:  # noqa: N802
            bucket, key = self._parse_key()
            with store.lock:
                store.objects.pop((bucket, key), None)
            self.send_response(204)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def _find_pg_bin() -> Path | None:
    if shutil.which("initdb") and shutil.which("pg_ctl"):
        return Path(shutil.which("initdb") or "").parent
    for base in sorted(Path("/usr/lib/postgresql").glob("*/bin"), reverse=True):
        if (base / "initdb").exists() and (base / "pg_ctl").exists():
            return base
    return None


def _run_go_backend(tmp: Path, web_port: int, fake_port: int, fixture_out: Path) -> None:
    pg_bin = _find_pg_bin()
    db_url = os.environ.get("DATABASE_URL", "")
    pg_dir: Path | None = None
    if not db_url:
        if pg_bin is None:
            raise RuntimeError("DATABASE_URL not set and local PostgreSQL binaries (initdb/pg_ctl) not found")
        pg_dir = tmp / "pgdata"
        pg_port = free_port()
        subprocess.run(
            [str(pg_bin / "initdb"), "-D", str(pg_dir), "-U", "postgres", "-A", "trust", "--no-sync"],
            check=True,
        )
        subprocess.run(
            [
                str(pg_bin / "pg_ctl"),
                "-D",
                str(pg_dir),
                "-o",
                f"-p {pg_port} -k {tmp} -h 127.0.0.1 -F",
                "-l",
                str(tmp / "pg.log"),
                "start",
            ],
            check=True,
        )
        db_url = f"postgres://postgres@127.0.0.1:{pg_port}/postgres?sslmode=disable"

    s3_port = free_port()
    internal_port = free_port()
    s3_srv = _start_fake_s3(s3_port)

    go_bin = os.environ.get("SINGLOMERS_WEB_BIN")
    if not go_bin:
        built = tmp / "singlomers-web"
        subprocess.run(["go", "build", "-o", str(built), "./cmd/singlomers-web"], cwd=REPO_ROOT / "server", check=True)
        go_bin = str(built)

    worker_bin = shutil.which("singlomers-worker") or str(WEB_ROOT / ".venv" / "bin" / "singlomers-worker")
    env = os.environ.copy()
    env.update(
        {
            "DATABASE_URL": db_url,
            "SWITCHYARD_URL": f"http://127.0.0.1:{fake_port}",
            "INFERENCE_KEY": "e2e-key",
            "GCS_ENDPOINT": f"http://127.0.0.1:{s3_port}",
            "GCS_HOT_BUCKET": "singlomers-gke-hot",
            "GCS_HMAC_ACCESS_KEY_ID": "test",
            "GCS_HMAC_SECRET_ACCESS_KEY": "test",
            "WASABI_ENDPOINT": f"http://127.0.0.1:{s3_port}",
            "WASABI_BUCKET": "singlomers-gke",
            "WASABI_ACCESS_KEY_ID": "test",
            "WASABI_SECRET_ACCESS_KEY": "test",
            "S3_FORCE_PATH_STYLE": "true",
            "CACHE_DIR": str(tmp / "lru"),
            "ALLOWED_HOSTS": f"127.0.0.1:{web_port},localhost:{web_port},127.0.0.1,localhost",
            "PUBLIC_URL": f"http://127.0.0.1:{web_port}",
            "JOB_DISPATCHER": "exec",
            "WORKER_BIN": worker_bin,
            "SIGN_BASE_URL": f"http://127.0.0.1:{internal_port}",
        }
    )
    proc = subprocess.Popen(
        [
            go_bin,
            "--addr",
            f"127.0.0.1:{web_port}",
            "--internal-addr",
            f"127.0.0.1:{internal_port}",
        ],
        env=env,
    )
    print(f"E2E_READY http://127.0.0.1:{web_port} {fixture_out}", flush=True)
    try:
        proc.wait()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        s3_srv.shutdown()
        if pg_dir is not None and pg_bin is not None:
            subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(pg_dir), "-m", "immediate", "stop"], check=False)


def main() -> None:
    fake_port = free_port()
    web_port = int(os.environ.get("E2E_PORT", str(free_port())))
    tmp = Path(tempfile.mkdtemp(prefix="singlomers-e2e-"))
    fixture_out = Path(os.environ.get("E2E_FIXTURE", str(tmp / "sample.h5ad")))
    write_fixture_h5ad(fixture_out)
    # 3 slides of 1 cohort for T21. Each seed gives other values, so each file is 1 sample.
    for index in (1, 2, 3):
        write_fixture_h5ad(fixture_out.with_name(f"singlomers-e2e-cohort-{index}.h5ad"), seed=20 + index)

    os.environ.setdefault("NUMBA_CACHE_DIR", str(tmp / "numba-cache"))

    fake = make_fake(key="e2e-key", aliases=("cifm-v1-100m-data-v1-23m",))
    fake_cfg = uvicorn.Config(fake, host="127.0.0.1", port=fake_port, log_level="warning")
    fake_srv = uvicorn.Server(fake_cfg)
    t = threading.Thread(target=fake_srv.run, daemon=True)
    t.start()
    while not fake_srv.started:
        time.sleep(0.05)

    backend = os.environ.get("E2E_BACKEND", "go")
    try:
        if backend == "fastapi":
            from singlomers_web.app import create_app
            from singlomers_web.settings import Settings

            settings = Settings(
                data_dir=tmp / "data",
                switchyard_url=f"http://127.0.0.1:{fake_port}",
                key="e2e-key",
                host="127.0.0.1",
                port=web_port,
                allowed_hosts=("127.0.0.1", "localhost", "[::1]"),
            )
            app = create_app(settings)
            print(f"E2E_READY http://127.0.0.1:{web_port} {fixture_out}", flush=True)
            uvicorn.run(app, host="127.0.0.1", port=web_port, workers=1, log_level="warning")
        else:
            _run_go_backend(tmp, web_port, fake_port, fixture_out)
    finally:
        fake_srv.should_exit = True
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
