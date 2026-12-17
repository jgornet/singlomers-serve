"""Start the fake Switchyard and singlomers-web backend on 2 free ports for Playwright E2E tests."""

from __future__ import annotations

import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse
import uvicorn

# Allow importing tests.fake_switchyard from web/
WEB_ROOT = Path(__file__).resolve().parents[1]
if str(WEB_ROOT) not in sys.path:
    sys.path.insert(0, str(WEB_ROOT))

from singlomers_web.app import create_app  # noqa: E402
from singlomers_web.settings import Settings  # noqa: E402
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
    try:
        uvicorn.run(app, host="127.0.0.1", port=web_port, workers=1, log_level="warning")
    finally:
        fake_srv.should_exit = True
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
