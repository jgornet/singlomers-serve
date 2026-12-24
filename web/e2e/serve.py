"""Start fake Switchyard and singlomers-web (Go + PostgreSQL + ExecDispatcher) for Playwright E2E."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from xml.sax.saxutils import escape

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

from singlomers.data.vocabularies import resolve_known_vocabulary  # noqa: E402

from tests.fake_switchyard import make_fake  # noqa: E402
from tests.xenium_fixture import pack_zip, write_xenium_dir  # noqa: E402

MODEL = "cifm-v1-100m-data-v1-23m"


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
            "cell_type": pd.Categorical([("immune", "stroma", "tumour")[i % 3] for i in range(cells)]),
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


def write_raw_h5ad(path: Path) -> None:
    """Raw counts for Preprocess & QC: 60 cells, 10 genes of the model and 2 genes that the model does not have."""
    rng = np.random.default_rng(5)
    cells, genes = 60, 12
    counts = rng.poisson(4.0, size=(cells, genes)).astype(np.float32)
    counts[:, 0] += 1.0
    counts[:4, :] = 0.0
    counts[:4, 0] = 1.0  # 4 cells with 1 count, which QC leaves out
    known = [entry[0] for entry in (resolve_known_vocabulary(MODEL) or [])[: genes - 2]]
    adata = anndata.AnnData(
        X=scipy.sparse.csr_matrix(counts),
        obs=pd.DataFrame({"slide": [f"s{i % 2}" for i in range(cells)]}, index=[f"c{i}" for i in range(cells)]),
        var=pd.DataFrame(
            {"symbol": [f"SYM{i}" for i in range(genes)]}, index=[*known, "ENSG99999999998", "ENSG99999999999"]
        ),
        obsm={"spatial": (rng.random((cells, 2)) * 200).astype(np.float32)},
    )
    adata.write_h5ad(path)


class _FakeS3Store:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: dict[str, tuple[tuple[str, str], dict[int, bytes]]] = {}


def classify(store: _FakeS3Store, payload: dict, task: str) -> int:
    """The classification of the fake model, on objects as the real model has it. It is wrong for the first 3 cells."""
    if task != "classification":
        raise ValueError(f"the fake model has no {task} on objects")

    def target(uri: str) -> tuple[str, str]:
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        return bucket, key

    with store.lock:
        body = store.objects[target(payload["input_uri"])]
        assert target(payload["classifier_uri"]) in store.objects
    truth = anndata.read_h5ad(io.BytesIO(body)).obs["cell_type"].astype("category")
    codes = truth.cat.codes.to_numpy().astype(int)
    codes[:3] = (codes[:3] + 1) % 3
    scores = np.full((len(codes), 3), 0.1, dtype=np.float32)
    scores[np.arange(len(codes)), codes] = 0.8
    output = io.BytesIO()
    np.savez(output, scores=scores, labels=truth.cat.categories.to_numpy().astype(str))
    with store.lock:
        store.objects[target(payload["output_uri"])] = output.getvalue()
    return len(codes)


def _start_fake_s3(port: int, store: _FakeS3Store) -> ThreadingHTTPServer:
    """An S3 stand-in with what the server and the worker use: objects, ranges, copies, lists and multipart uploads."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _target(self) -> tuple[tuple[str, str], dict[str, str]]:
            url = urlparse(self.path)
            bucket, _, key = unquote(url.path).lstrip("/").partition("/")
            query = {name: values[0] for name, values in parse_qs(url.query, keep_blank_values=True).items()}
            return (bucket, key), query

        def _body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length > 0 else b""

        def _answer(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            if status != 204:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _xml(self, status: int, body: str) -> None:
            self._answer(status, body.encode(), {"Content-Type": "application/xml"})

        def _missing(self, code: str = "NoSuchKey") -> None:
            self._xml(404, f"<Error><Code>{code}</Code><Message>not found</Message></Error>")

        def _etag(self, data: bytes) -> str:
            return f'"{hashlib.md5(data).hexdigest()}"'  # noqa: S324

        def do_PUT(self) -> None:  # noqa: N802
            target, query = self._target()
            data = self._body()
            source = self.headers.get("x-amz-copy-source")
            if source:
                bucket, _, key = unquote(source).lstrip("/").partition("/")
                with store.lock:
                    found = store.objects.get((bucket, key))
                if found is None:
                    self._missing()
                    return
                data = found
                span = self.headers.get("x-amz-copy-source-range")
                if span:
                    first, last = span.removeprefix("bytes=").split("-", 1)
                    data = data[int(first) : int(last) + 1]
            if "uploadId" in query:
                with store.lock:
                    upload = store.uploads.get(query["uploadId"])
                    if upload is not None:
                        upload[1][int(query["partNumber"])] = data
                if upload is None:
                    self._missing("NoSuchUpload")
                    return
            else:
                with store.lock:
                    store.objects[target] = data
            if source:
                kind = "CopyPartResult" if "uploadId" in query else "CopyObjectResult"
                self._xml(200, f"<{kind}><ETag>{self._etag(data)}</ETag></{kind}>")
                return
            self._answer(200, headers={"ETag": self._etag(data)})

        def do_POST(self) -> None:  # noqa: N802
            target, query = self._target()
            self._body()  # the complete call lists each part, and this fake keeps only parts that the caller sent
            if "uploads" in query:
                upload_id = uuid.uuid4().hex
                with store.lock:
                    store.uploads[upload_id] = (target, {})
                self._xml(
                    200,
                    f"<InitiateMultipartUploadResult><UploadId>{upload_id}</UploadId></InitiateMultipartUploadResult>",
                )
                return
            with store.lock:
                upload = store.uploads.pop(query.get("uploadId", ""), None)
                if upload is not None:
                    data = b"".join(upload[1][number] for number in sorted(upload[1]))
                    store.objects[target] = data
            if upload is None:
                self._missing("NoSuchUpload")
                return
            self._xml(
                200,
                f"<CompleteMultipartUploadResult><ETag>{self._etag(data)}</ETag></CompleteMultipartUploadResult>",
            )

        def _list(self, bucket: str, prefix: str) -> None:
            with store.lock:
                found = sorted((key, len(data)) for (b, key), data in store.objects.items() if b == bucket)
            rows = "".join(
                f"<Contents><Key>{escape(key)}</Key><Size>{size}</Size>"
                f"<LastModified>{time.strftime('%Y-%m-%dT%H:%M:%S.000Z', time.gmtime())}</LastModified></Contents>"
                for key, size in found
                if key.startswith(prefix)
            )
            self._xml(200, f"<ListBucketResult><IsTruncated>false</IsTruncated>{rows}</ListBucketResult>")

        def do_GET(self) -> None:  # noqa: N802
            target, query = self._target()
            if not target[1]:
                self._list(target[0], query.get("prefix", ""))
                return
            with store.lock:
                data = store.objects.get(target)
            if data is None:
                self._missing()
                return
            span = self.headers.get("Range")
            if span and span.startswith("bytes="):
                first, last = span[6:].split("-", 1)
                start = int(first)
                end = min(int(last) if last else len(data) - 1, len(data) - 1)
                if start > end:
                    self._xml(416, "<Error><Code>InvalidRange</Code><Message>out of range</Message></Error>")
                    return
                self._answer(206, data[start : end + 1], {"Content-Range": f"bytes {start}-{end}/{len(data)}"})
                return
            self._answer(200, data, {"ETag": self._etag(data)})

        def do_HEAD(self) -> None:  # noqa: N802
            target, _ = self._target()
            with store.lock:
                data = store.objects.get(target)
            if data is None:
                self._answer(404)
                return
            self._answer(200, data, {"ETag": self._etag(data)})

        def do_DELETE(self) -> None:  # noqa: N802
            target, query = self._target()
            with store.lock:
                if "uploadId" in query:
                    store.uploads.pop(query["uploadId"], None)
                else:
                    store.objects.pop(target, None)
            self._answer(204)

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


def _run_go_backend(tmp: Path, web_port: int, fake_port: int, fixture_out: Path, objects: _FakeS3Store) -> None:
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
    s3_srv = _start_fake_s3(s3_port, objects)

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
    # The files of the browser cases have other values, so no case finds the sample of another case.
    write_fixture_h5ad(fixture_out.with_name("singlomers-e2e-browser.h5ad"), seed=31)
    for index in (1, 2, 3):
        write_fixture_h5ad(fixture_out.with_name(f"singlomers-e2e-slide-{index}.h5ad"), seed=40 + index)
    write_raw_h5ad(fixture_out.with_name("singlomers-e2e-raw.h5ad"))
    xenium = fixture_out.with_name("singlomers-e2e-xenium.zip")
    pack_zip(write_xenium_dir(tmp / "xenium"), xenium)

    os.environ.setdefault("NUMBA_CACHE_DIR", str(tmp / "numba-cache"))

    fake = make_fake(key="e2e-key", aliases=(MODEL,))
    # The first task call finds no GPU worker, as a scale from zero does. T24 checks that the run waits and then ends.
    fake.state.script = [(503, {"retry-after": "1"})]
    objects = _FakeS3Store()
    fake.state.uri_handler = lambda payload, task: classify(objects, payload, task)
    fake_cfg = uvicorn.Config(fake, host="127.0.0.1", port=fake_port, log_level="warning")
    fake_srv = uvicorn.Server(fake_cfg)
    t = threading.Thread(target=fake_srv.run, daemon=True)
    t.start()
    while not fake_srv.started:
        time.sleep(0.05)

    try:
        _run_go_backend(tmp, web_port, fake_port, fixture_out, objects)
    finally:
        fake_srv.should_exit = True
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
