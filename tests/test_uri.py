"""The URI form, against moto's S3 server on localhost."""

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from singlomers_serve import storage, tissue
from singlomers_serve.app import CELLS_HEADER, create_app
from singlomers_serve.server import Server
from singlomers_serve.storage import S3Settings

GRAPH = {"sample_key": "sample", "radius": "30"}
BUCKET = "tissues"


@pytest.fixture(scope="module")
def s3_endpoint():
    from moto.server import ThreadedMotoServer

    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    host, port = server.get_host_and_port()
    yield f"http://{host}:{port}"
    server.stop()


@pytest.fixture(scope="module")
def credentials(tmp_path_factory):
    path = tmp_path_factory.mktemp("s3") / "credentials"
    path.write_text("[default]\naws_access_key_id = test\naws_secret_access_key = test\n")
    return path


@pytest.fixture(scope="module")
def settings(s3_endpoint, credentials):
    return S3Settings(credentials, s3_endpoint, "us-east-1", max_bytes=10_000_000)


@pytest.fixture(scope="module")
def s3(settings, tissue_adata):
    with storage.S3Session(settings) as session:
        session.client.create_bucket(Bucket=BUCKET)
        session.client.put_object(Bucket=BUCKET, Key="in.h5ad", Body=tissue.write_h5ad(tissue_adata))
        session.client.put_object(Bucket=BUCKET, Key="big.h5ad", Body=b"0" * 10_000_001)
    return settings


@pytest.fixture(scope="module")
def server(model_dir, classifier_path):
    return Server.load(model_dir, ["embedding", "simulation", "classification"], "cpu", "tiny", classifier_path)


@pytest.fixture(scope="module")
def client(server, s3):
    return TestClient(create_app(server, s3))


def post(client, task, payload, params=GRAPH):
    return client.post(
        f"/v1/tissue/{task}", params=params, content=json.dumps(payload), headers={"content-type": "application/json"}
    )


def fetch(settings, key):
    with storage.S3Session(settings) as session:
        return session.client.get_object(Bucket=BUCKET, Key=key)["Body"].read()


def test_embedding_writes_the_same_array_as_the_body_form(client, s3, server, tissue_adata):
    response = post(
        client, "embedding", {"input_uri": f"s3://{BUCKET}/in.h5ad", "output_uri": f"s3://{BUCKET}/out.npy"}
    )
    assert response.status_code == 200, response.text
    assert response.json() == {"output_uri": f"s3://{BUCKET}/out.npy", "cells": tissue_adata.n_obs}
    assert response.headers[CELLS_HEADER] == str(tissue_adata.n_obs)
    expected = server.run("embedding", tissue.write_h5ad(tissue_adata), {"sample_key": "sample", "radius": 30.0})
    assert fetch(s3, "out.npy") == expected.body
    assert np.load(io.BytesIO(fetch(s3, "out.npy"))).shape[0] == tissue_adata.n_obs


def test_simulation_writes_an_h5ad(client, s3, tissue_adata):
    response = post(
        client, "simulation", {"input_uri": f"s3://{BUCKET}/in.h5ad", "output_uri": f"s3://{BUCKET}/sim.h5ad"}
    )
    assert response.status_code == 200, response.text
    assert tissue.read_h5ad(fetch(s3, "sim.h5ad")).shape == tissue_adata.shape


def test_classification_returns_the_probabilities(client):
    response = post(client, "classification", {"input_uri": f"s3://{BUCKET}/in.h5ad"})
    assert response.status_code == 200, response.text
    assert sorted(response.json()["labels"]) == ["x", "y"]


def test_an_object_over_the_limit_is_413(client):
    response = post(client, "embedding", {"input_uri": f"s3://{BUCKET}/big.h5ad", "output_uri": f"s3://{BUCKET}/x"})
    assert response.status_code == 413, response.text


def test_no_output_uri_is_400(client):
    assert post(client, "embedding", {"input_uri": f"s3://{BUCKET}/in.h5ad"}).status_code == 400


def test_another_scheme_is_400(client):
    for uri in ("file:///etc/passwd", "https://example.com/x.h5ad", "s3://bucket-only"):
        response = post(client, "embedding", {"input_uri": uri, "output_uri": f"s3://{BUCKET}/x"})
        assert response.status_code == 400, uri


def test_a_body_that_is_not_json_is_400(client):
    response = client.post("/v1/tissue/embedding", content=b"{", headers={"content-type": "application/json"})
    assert response.status_code == 400


def test_a_missing_object_is_502(client):
    response = post(client, "embedding", {"input_uri": f"s3://{BUCKET}/none.h5ad", "output_uri": f"s3://{BUCKET}/x"})
    assert response.status_code == 502, response.text
    assert "404" in response.json()["error"]


def test_a_refused_write_is_502(client):
    response = post(
        client, "embedding", {"input_uri": f"s3://{BUCKET}/in.h5ad", "output_uri": "s3://no-such-bucket/x"}
    )
    assert response.status_code == 502, response.text


def test_the_credentials_are_read_for_each_request(server, s3, tmp_path):
    path = tmp_path / "credentials"
    settings = S3Settings(path, s3.endpoint_url, s3.region, s3.max_bytes)
    client = TestClient(create_app(server, settings))
    payload = {"input_uri": f"s3://{BUCKET}/in.h5ad", "output_uri": f"s3://{BUCKET}/rotated.npy"}
    assert post(client, "embedding", payload).status_code == 500
    path.write_text("[default]\naws_access_key_id = new\naws_secret_access_key = new\n")
    assert post(client, "embedding", payload).status_code == 200
    path.unlink()
    assert post(client, "embedding", payload).status_code == 500


def test_no_credentials_file_fails_the_uri_form_only(server, s3, tissue_adata):
    client = TestClient(create_app(server, S3Settings(None, s3.endpoint_url)))
    payload = {"input_uri": f"s3://{BUCKET}/in.h5ad", "output_uri": f"s3://{BUCKET}/x"}
    assert post(client, "embedding", payload).status_code == 500
    body = tissue.write_h5ad(tissue_adata)
    response = client.post("/v1/tissue/embedding", params=GRAPH, content=body, headers={"content-type": tissue.H5AD})
    assert response.status_code == 200


def test_the_client_is_closed_after_each_request(client, monkeypatch):
    closed = []
    original = storage.S3Session.__exit__

    def spy(self, *exc):
        client_object = self.client
        original(self, *exc)
        closed.append(self.client is None and client_object is not None)

    monkeypatch.setattr(storage.S3Session, "__exit__", spy)
    post(client, "embedding", {"input_uri": f"s3://{BUCKET}/in.h5ad", "output_uri": f"s3://{BUCKET}/y"})
    post(client, "embedding", {"input_uri": f"s3://{BUCKET}/none.h5ad", "output_uri": f"s3://{BUCKET}/y"})
    assert closed == [True, True]
