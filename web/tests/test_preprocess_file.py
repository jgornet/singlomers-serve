"""preprocess_file() and convert_archive(): the conversions with no Store (T5 of designs/web-runtime-parity.org)."""

from __future__ import annotations

import json
from pathlib import Path

import anndata
import numpy as np
import pytest
from singlomers.data.vocabularies import resolve_known_vocabulary

from singlomers_web.samples import BadSample, TooLarge, add_h5ad, preprocess_file, preprocess_sample, summarize
from singlomers_web.settings import Settings
from singlomers_web.store import Store
from singlomers_web.xenium import add_xenium, convert_archive
from tests.test_preprocess_api import MODEL, raw_sample
from tests.xenium_fixture import pack_zip, write_xenium_dir


@pytest.fixture
def parent(tmp_path: Path) -> tuple[Settings, Store, dict, Path]:
    settings = Settings(data_dir=tmp_path / "data")
    settings.data_dir.mkdir()
    store = Store(settings.data_dir / "web.db")
    path = raw_sample(tmp_path / "raw.h5ad")
    copy = tmp_path / "upload.h5ad"
    copy.write_bytes(path.read_bytes())
    sample = add_h5ad(settings, store, copy, "a" * 64, "raw.h5ad")
    return settings, store, store.one("SELECT * FROM samples WHERE id = ?", sample["id"]), path


def test_t5_a_run_and_a_dry_run_equal_preprocess_sample(parent, tmp_path: Path) -> None:
    settings, store, row, path = parent
    out, vocabulary = tmp_path / "out.h5ad", resolve_known_vocabulary(MODEL)
    payload = {"preset": "minimal", "sample_key": "sample", "target_model": MODEL, "name": " "}
    run = lambda payload: preprocess_file(path, "raw.h5ad", [], payload, vocabulary, max_nnz=10**6, out=out)  # noqa: E731

    dry = run(payload | {"dry_run": True})
    assert dry == preprocess_sample(settings, store, row, payload | {"dry_run": True}, vocabulary)
    assert dry["report"]["matched_genes"] == 10 and not out.exists()  # a dry run writes nothing

    result = run(payload)
    assert result["name"] == "raw (minimal)"
    derived = preprocess_sample(settings, store, row, payload, vocabulary)
    assert json.loads(json.dumps(result["preprocessing"])) == derived["preprocessing"]
    ours, theirs = (anndata.read_h5ad(p) for p in (out, settings.data_dir / "samples" / derived["id"] / "sample.h5ad"))
    np.testing.assert_array_equal(ours.X.toarray(), theirs.X.toarray())
    assert ours.obs.equals(theirs.obs) and ours.var.equals(theirs.var)
    assert summarize(out)["detected_scale"] == "log1p_cp10k"


def test_t5_the_limit_is_for_the_selected_layer(parent, tmp_path: Path) -> None:
    _, _, _, path = parent
    adata = anndata.read_h5ad(path)
    adata.layers["counts"] = adata.X.copy()
    adata.X.data[adata.X.data > 2] = 0
    adata.X.eliminate_zeros()
    adata.write_h5ad(path)
    small, large = adata.X.nnz, adata.layers["counts"].nnz
    assert small < large

    def run(layer: str | None, limit: int, layers: list[str]) -> dict:
        payload = {"preset": "minimal", "dry_run": True, "qc": {"layer": layer}}
        return preprocess_file(path, "raw.h5ad", layers, payload, None, max_nnz=limit, out=tmp_path / "out.h5ad")

    assert run("counts", large, ["counts"])["dry_run"] and run(None, small, [])["dry_run"]
    with pytest.raises(TooLarge, match=str(large)):
        run("counts", small, ["counts"])
    with pytest.raises(BadSample, match="unknown raw layer"):
        run("counts", large, [])
    for payload in ({"preset": "nope"}, {"qc": {"nope": 1}}, {"normalization": {"assume_scale": "raw_counts"}}):
        with pytest.raises(BadSample):
            preprocess_file(path, "raw.h5ad", [], payload, None, max_nnz=large, out=tmp_path / "out.h5ad")


def test_t5_an_archive_equals_add_xenium(parent, tmp_path: Path) -> None:
    settings, store, _, _ = parent
    archive = pack_zip(write_xenium_dir(tmp_path / "src"), tmp_path / "x.zip")
    sample = add_xenium(settings, store, archive, "", "x.zip", 20)
    work = tmp_path / "work"
    work.mkdir()
    sha, converted, conversion = convert_archive(archive, work, 10**9, 20)
    assert (sha[:16], len(sha), conversion) == (sample["id"], 64, sample["conversion"])
    ours, theirs = (
        anndata.read_h5ad(p) for p in (converted, settings.data_dir / "samples" / sample["id"] / "sample.h5ad")
    )
    np.testing.assert_array_equal(ours.X.toarray(), theirs.X.toarray())
    np.testing.assert_array_equal(ours.obsm["spatial"], theirs.obsm["spatial"])
    assert add_xenium(settings, store, archive, "", "again.zip", 20)["name"] == "x.zip"  # the row that exists
