"""Unit tests T15-T17 for cold-start --model-uri/--classifier-uri and per-request classifier_uri + .npz output_uri."""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from singlomers_serve import storage, tissue
from singlomers_serve.app import CELLS_HEADER, create_app
from singlomers_serve.server import Server, TaskError
from singlomers_serve.storage import S3Settings, download_verified_classifier, download_verified_model
from singlomers_serve.train import canonical_model_sha256

GRAPH = {"sample_key": "sample", "radius": "30"}


class _FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.closed_count = 0

    def patch(self, monkeypatch):
        store = self

        class FakeSession:
            def __init__(self, settings):
                self.settings = settings
                self.client = object()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.client = None
                store.closed_count += 1

            def read(self, uri: str) -> bytes:
                if uri not in store.objects:
                    raise TaskError(502, f"S3 refused {uri}: status 404")
                return store.objects[uri]

            def write(self, uri: str, data: bytes, media_type: str) -> None:
                store.objects[uri] = bytes(data)

        monkeypatch.setattr(storage, "S3Session", FakeSession)
        return store


def test_t15_download_verified_model_and_guards(model_dir, tmp_path, monkeypatch):
    fake = _FakeS3().patch(monkeypatch)
    prefix = "s3://bkt/training/3/model"
    for fname in ("config.json", "model.safetensors"):
        fake.objects[f"{prefix}/{fname}"] = (model_dir / fname).read_bytes()
    sha = canonical_model_sha256(model_dir)
    settings = S3Settings(allowed_model_prefix="s3://bkt/training/")

    dest = download_verified_model(prefix, sha, settings, tmp_path / "dl")
    assert (dest / "model.safetensors").is_file()
    assert fake.closed_count == 1

    with pytest.raises(TaskError) as bad_sha:
        download_verified_model(prefix, "0" * 64, settings, tmp_path / "bad")
    assert bad_sha.value.status == 400

    with pytest.raises(TaskError) as bad_prefix:
        download_verified_model("s3://bkt/secret/model", sha, settings, tmp_path / "bad2")
    assert bad_prefix.value.status == 403


def test_t16_download_verified_classifier_and_body_classification(model_dir, classifier_path, tissue_adata, tmp_path, monkeypatch):
    fake = _FakeS3().patch(monkeypatch)
    raw_cls = classifier_path.read_bytes()
    sha = hashlib.sha256(raw_cls).hexdigest()
    uri = "s3://bkt/training/2/classifier/classifier.skops"
    fake.objects[uri] = raw_cls
    settings = S3Settings(allowed_model_prefix="s3://bkt/training/")

    dl_path = download_verified_classifier(uri, sha, settings, tmp_path / "cls.skops")
    server = Server.load(model_dir, ["embedding", "simulation", "classification"], "cpu", "tiny", dl_path)
    client = TestClient(create_app(server, settings))
    res = client.post(
        "/v1/tissue/classification",
        params=GRAPH,
        content=tissue.write_h5ad(tissue_adata),
        headers={"content-type": tissue.H5AD},
    )
    assert res.status_code == 200, res.text
    assert sorted(res.json()["labels"]) == ["x", "y"]


def test_t17_per_request_classifier_uri_and_npz_output(model_dir, classifier_path, tissue_adata, monkeypatch):
    fake = _FakeS3().patch(monkeypatch)
    in_uri = "s3://bkt/runs/1/in.h5ad"
    cls_uri = "s3://bkt/training/2/classifier/classifier.skops"
    out_uri = "s3://bkt/runs/1/out.npz"
    raw_cls = classifier_path.read_bytes()
    cls_sha = hashlib.sha256(raw_cls).hexdigest()
    fake.objects[in_uri] = tissue.write_h5ad(tissue_adata)
    fake.objects[cls_uri] = raw_cls

    # Server started WITHOUT --classifier still serves per-request classifier_uri in URI form.
    server = Server.load(model_dir, ["embedding", "simulation", "classification"], "cpu", "tiny", classifier_path=None)
    settings = S3Settings(allowed_model_prefix="s3://bkt/training/")
    client = TestClient(create_app(server, settings))

    # Body form without startup classifier still returns 404.
    body_res = client.post(
        "/v1/tissue/classification",
        params=GRAPH,
        content=tissue.write_h5ad(tissue_adata),
        headers={"content-type": tissue.H5AD},
    )
    assert body_res.status_code == 404

    # URI form with classifier_uri + output_uri writes compact .npz.
    res = client.post(
        "/v1/tissue/classification",
        params=GRAPH,
        content=json.dumps(
            {
                "input_uri": in_uri,
                "classifier_uri": cls_uri,
                "classifier_sha256": cls_sha,
                "output_uri": out_uri,
            }
        ),
        headers={"content-type": "application/json"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["output_uri"] == out_uri
    assert body["cells"] == tissue_adata.n_obs
    assert sorted(body["labels"]) == ["x", "y"]
    assert res.headers[CELLS_HEADER] == str(tissue_adata.n_obs)

    npz = np.load(io.BytesIO(fake.objects[out_uri]), allow_pickle=False)
    assert npz["scores"].dtype == np.float32
    assert npz["scores"].shape == (tissue_adata.n_obs, 2)
    assert sorted(npz["labels"].tolist()) == ["x", "y"]

    # URI form without output_uri keeps backward-compatible inline JSON.
    inline_res = client.post(
        "/v1/tissue/classification",
        params=GRAPH,
        content=json.dumps({"input_uri": in_uri, "classifier_uri": cls_uri, "classifier_sha256": cls_sha}),
        headers={"content-type": "application/json"},
    )
    assert inline_res.status_code == 200
    assert len(inline_res.json()["scores"]) == tissue_adata.n_obs

    # Bad classifier_sha256 -> 400; disallowed prefix -> 403.
    bad_sha = client.post(
        "/v1/tissue/classification",
        params=GRAPH,
        content=json.dumps({"input_uri": in_uri, "classifier_uri": cls_uri, "classifier_sha256": "f" * 64}),
        headers={"content-type": "application/json"},
    )
    assert bad_sha.status_code == 400

    bad_prefix = client.post(
        "/v1/tissue/classification",
        params=GRAPH,
        content=json.dumps({"input_uri": in_uri, "classifier_uri": "s3://bkt/other/c.skops"}),
        headers={"content-type": "application/json"},
    )
    assert bad_prefix.status_code == 403
