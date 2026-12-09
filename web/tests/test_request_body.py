"""Tests for request_body stripping and normalization parity with demo_tasks.load_section (T3)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import anndata
import h5py
import numpy as np
import pytest

from singlomers_web.samples import BadSample, request_body
from singlomers_web.xenium import convert
from tests.conftest import make_h5ad
from tests.xenium_fixture import write_xenium_dir


def _load_demo_tasks():
    script = Path(__file__).resolve().parents[2] / "scripts" / "demo_tasks.py"
    spec = importlib.util.spec_from_file_location("demo_tasks", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_request_body_contains_only_four_groups_and_optional_sample_key(tmp_path: Path) -> None:
    src = make_h5ad(tmp_path / "in.h5ad")
    out_plain = tmp_path / "plain.h5ad"
    size = request_body(src, out_plain, "spatial", "index", sample_key=None, normalized=False)
    assert size == out_plain.stat().st_size
    assert (out_plain.stat().st_mode & 0o777) == 0o600
    with h5py.File(out_plain, "r") as h5:
        non_empty = {k for k in h5.keys() if not isinstance(h5[k], h5py.Group) or len(h5[k]) > 0}
        assert non_empty == {"X", "obs", "var", "obsm"}
        assert list(h5["obsm"].keys()) == ["spatial"]
    plain = anndata.read_h5ad(out_plain)
    assert list(plain.obs.columns) == []
    assert list(plain.var.columns) == []

    out_with_key = tmp_path / "with_key.h5ad"
    request_body(src, out_with_key, "spatial", "symbol", sample_key="tissue", normalized=False)
    with_key = anndata.read_h5ad(out_with_key)
    assert list(with_key.obs.columns) == ["tissue"]
    assert list(with_key.var.index[:2]) == ["SYM0", "SYM1"]

    with pytest.raises(BadSample, match="obsm"):
        request_body(src, tmp_path / "bad.h5ad", "missing", "index", None, False)
    with pytest.raises(BadSample, match="obs"):
        request_body(src, tmp_path / "bad2.h5ad", "spatial", "index", "missing", False)


def test_converted_xenium_normalized_matches_demo_tasks_load_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xenium_dir = write_xenium_dir(tmp_path / "Rep1", cells=16, genes=6, controls=2)
    files = {
        "cell_feature_matrix.h5": xenium_dir / "cell_feature_matrix.h5",
        "cells.csv.gz": xenium_dir / "cells.csv.gz",
    }
    converted, _ = convert(files, min_counts=20)
    raw_h5ad = tmp_path / "converted.h5ad"
    converted.write_h5ad(raw_h5ad)

    req_h5ad = tmp_path / "req.h5ad"
    request_body(raw_h5ad, req_h5ad, "spatial", "index", sample_key=None, normalized=True)
    req = anndata.read_h5ad(req_h5ad)

    demo = _load_demo_tasks()
    monkeypatch.setattr(demo, "read_cell_types", lambda path, sheet: {})
    demo_adata = demo.load_section(tmp_path, "Rep1", [0.0, 1000.0, 0.0, 1000.0], min_counts=20)

    assert list(req.obs_names) == list(demo_adata.obs_names)
    assert list(req.var_names) == list(demo_adata.var_names)
    np.testing.assert_allclose(req.X.toarray(), demo_adata.X.toarray(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(req.obsm["spatial"], demo_adata.obsm["spatial"], rtol=1e-6, atol=1e-6)
