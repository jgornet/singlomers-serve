"""The pre-flight checks of a batch and the estimate of its output bytes (T2, T28)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import httpx
import pytest

from singlomers_web.app import create_app
from singlomers_web.batches import (
    DEFAULT_WIDTH,
    SIMULATION_BYTES_PER_VALUE,
    check_batch_preflight,
    estimated_output_bytes,
    validate_batch_payload,
)
from singlomers_web.samples import add_h5ad, invalidate_used_bytes
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake

BASE = "cifm-v2-100m-data-v1-23m"  # 1024 values in KNOWN_HIDDEN_SIZES


def make_app(tmp_path: Path, **settings):
    fake = make_fake(key="wk-key", aliases=("cifm-test",))
    config = Settings(data_dir=tmp_path / "data", switchyard_url="https://switchyard.test", key="wk-key", **settings)
    return create_app(config, transport=httpx.ASGITransport(app=fake))


def add(app, tmp_path: Path, name: str, **kwargs) -> str:
    path = make_h5ad(tmp_path / name, **kwargs)
    return add_h5ad(app.state.settings, app.state.store, path, f"{name:0<16}", name)["id"]


def classifier(app, cid: str, hidden_size: int, base_model: str | None = None) -> None:
    app.state.store.upsert_classifier(
        id=cid,
        name=cid,
        source="upload",
        job_id=None,
        base_model=base_model,
        hidden_size=hidden_size,
        classes=json.dumps(["a", "b", "c"]),
        s3_uri=f"file:///{cid}.skops",
        sha256="0" * 64,
        created_at="2026-12-17T00:00:00+00:00",
    )


def codes(item: dict) -> dict[str, str]:
    return {c["code"]: c["level"] for c in item["checks"]}


def test_validate_batch_payload() -> None:
    """T2: 2 to 64 distinct samples, a known task, and an explicit min_cells_per_sample."""
    good = {"sample_ids": ["a", "b"], "task": "embedding", "arguments": {}}
    raw, arguments = validate_batch_payload(good)
    assert raw["min_cells_per_sample"] == 100 and arguments["min_cells_per_sample"] == "100"
    assert validate_batch_payload({**good, "arguments": {"min_cells_per_sample": 5}})[1]["min_cells_per_sample"] == "5"
    for bad in (
        {**good, "sample_ids": ["a", "a"]},
        {**good, "sample_ids": ["a"]},
        {**good, "sample_ids": [f"s{i}" for i in range(65)]},
        {**good, "sample_ids": "a,b"},
        {**good, "task": "nope"},
        {**good, "arguments": {"nope": 1}},
    ):
        with pytest.raises(ValueError):
            validate_batch_payload(bad)
    assert validate_batch_payload({**good, "sample_ids": [f"s{i}" for i in range(64)]})


async def test_batch_preflight_checks_each_sample_without_x(tmp_path: Path, monkeypatch) -> None:
    """T2: no part of X is read, min_cells_per_sample, the classifier width, and the clamps of each sample."""
    app = make_app(tmp_path)
    async with app.router.lifespan_context(app):
        state = app.state
        big = add(app, tmp_path, "big.h5ad", cells=150, genes=10)
        small = add(app, tmp_path, "small.h5ad", cells=40, genes=8, seed=3)
        symbols = add(app, tmp_path, "sym.h5ad", cells=150, genes=10, ensembl_ids=False, seed=5)

        opened: list[str] = []
        original = h5py.Group.__getitem__

        def record(self, name):
            node = original(self, name)
            opened.append(str(getattr(node, "name", name)))
            return node

        monkeypatch.setattr(h5py.Group, "__getitem__", record)
        payload = {"sample_ids": [big, small], "model": "cifm-test", "task": "embedding", "input_policy": {}}
        with pytest.raises(LookupError):
            await check_batch_preflight(state, {**payload, "sample_ids": [big, "missing"]})
        result = await check_batch_preflight(state, payload)
        monkeypatch.setattr(h5py.Group, "__getitem__", original)
        assert not [name for name in opened if name == "/X" or name.startswith("/X/")]
        assert result["arguments"]["min_cells_per_sample"] == "100"
        by_id = {item["sample_id"]: item for item in result["items"]}
        assert by_id[big]["passed"] is True
        assert by_id[big]["resolved_input"] == {
            "coordinates_key": "spatial",
            "gene_key": "index",
            "sample_key": None,
            "normalize": False,
        }
        assert by_id[big]["form"] == "body"
        assert by_id[small]["passed"] is False
        assert codes(by_id[small])["sample_min_cells"] == "error"  # an error for embedding, not a warning
        assert result["passed"] is False
        assert result["totals"]["blocked_samples"] == 1 and result["totals"]["samples"] == 2
        assert result["totals"]["cells"] == 190 and result["totals"]["body_runs"] == 2

        # The same small sample is a warning for simulation: the pipeline skips the sub-sample.
        simulation = await check_batch_preflight(
            state, {**payload, "task": "simulation", "arguments": {"min_cells_per_sample": 10}}
        )
        assert simulation["passed"] is True

        # The width of the model blocks a classifier with another width; a base model mismatch warns.
        classifier(app, "narrow", 8)
        classifier(app, "wide", 1024, base_model="cifm-v1-100m-data-v1-23m")
        cls = {**payload, "task": "classification", "model": BASE, "arguments": {"min_cells_per_sample": 10}}
        narrow = await check_batch_preflight(state, {**cls, "classifier_id": "narrow"})
        assert codes(narrow["items"][0])["classifier_dim_mismatch"] == "error"
        assert codes(narrow["items"][0])["no_request_form"] == "error"  # a classifier needs the URI form
        wide = await check_batch_preflight(state, {**cls, "classifier_id": "wide"})
        assert codes(wide["items"][0])["classifier_model_mismatch"] == "warning"
        assert "classifier_dim_mismatch" not in codes(wide["items"][0])
        unknown = await check_batch_preflight(state, {**cls, "model": "cifm-test", "classifier_id": "narrow"})
        assert codes(unknown["items"][0])["classifier_dim_unverified"] == "info"

        # The clamps resolve for each sample: an ID in 1 panel and a symbol in the other, or an error.
        sim = {**payload, "task": "simulation", "arguments": {"min_cells_per_sample": 10, "clamps": "SYM9:NKD"}}
        clamped = await check_batch_preflight(state, {**sim, "sample_ids": [big, symbols]})
        assert clamped["passed"] is True
        assert [item["clamps"] for item in clamped["items"]] == ["ENSG00000000009:NKD", "GENE_9:NKD"]
        missing = await check_batch_preflight(state, {**sim, "sample_ids": [big, small]})
        by_id = {item["sample_id"]: item for item in missing["items"]}
        assert codes(by_id[small])["clamp_gene_invalid"] == "error" and by_id[small]["clamps"] is None
        assert by_id[big]["clamps"] == "ENSG00000000009:NKD"


def test_estimated_output_bytes() -> None:
    """T28: the bytes that 1 member run writes, for each task."""
    assert estimated_output_bytes("embedding", 10, width=None, classes=None, genes=5, steps=1) == 10 * DEFAULT_WIDTH * 4
    assert estimated_output_bytes("embedding", 10, width=16, classes=None, genes=5, steps=1) == 640
    assert estimated_output_bytes("classification", 10, width=16, classes=3, genes=5, steps=1) == 120
    assert estimated_output_bytes("classification", 10, width=16, classes=None, genes=5, steps=1) == 40
    assert (
        estimated_output_bytes("simulation", 10, width=None, classes=None, genes=5, steps=3)
        == 10 * 5 * 3 * SIMULATION_BYTES_PER_VALUE
    )
    with pytest.raises(ValueError):
        estimated_output_bytes("other", 10, width=None, classes=None, genes=5, steps=1)


async def test_data_dir_too_small(tmp_path: Path) -> None:
    """T28: data_dir_too_small when the used bytes and the estimate are above max_data_bytes."""
    app = make_app(tmp_path, max_data_bytes=2 * 2**20)
    async with app.router.lifespan_context(app):
        a = add(app, tmp_path, "a.h5ad", cells=150, genes=10)
        b = add(app, tmp_path, "b.h5ad", cells=150, genes=10, seed=2)
        invalidate_used_bytes(app.state.settings.data_dir)
        payload = {"sample_ids": [a, b], "model": "cifm-test", "task": "embedding"}
        result = await check_batch_preflight(app.state, payload)  # 2 x 150 x 1024 x 4 bytes: about 1.2 MB
        assert result["totals"]["estimated_output_bytes"] == 2 * 150 * DEFAULT_WIDTH * 4
        assert not any(c["code"] == "data_dir_too_small" for c in result["totals"]["checks"])
        steps = estimated_output_bytes("simulation", 150, width=None, classes=None, genes=10, steps=100)
        assert 2 * steps > 2 * 2**20
        sim = await check_batch_preflight(app.state, {**payload, "task": "simulation", "arguments": {"num_steps": 100}})
        assert [c["code"] for c in sim["totals"]["checks"]] == ["data_dir_too_small"]
        assert sim["passed"] is False
