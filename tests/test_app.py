"""The HTTP paths, in the body form, against a tiny seeded model on the CPU."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from singlomers_serve import tissue
from singlomers_serve.app import CELLS_HEADER, create_app
from singlomers_serve.server import Server

GRAPH = {"sample_key": "sample", "radius": "30"}
H5AD = {"content-type": tissue.H5AD}


@pytest.fixture(scope="module")
def server(model_dir, classifier_path):
    server = Server.load(model_dir, ["embedding", "simulation", "classification"], "cpu", "tiny", classifier_path)
    server.warm_up()
    return server


@pytest.fixture(scope="module")
def client(server):
    return TestClient(create_app(server))


@pytest.fixture(scope="module")
def body(tissue_adata):
    return tissue.write_h5ad(tissue_adata)


def test_models_has_the_openai_list_shape(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "tiny"


def test_live(client):
    assert client.get("/live").status_code == 200


def test_h5ad_round_trip(tissue_adata):
    import anndata

    adata = tissue.read_h5ad(tissue.write_h5ad(tissue_adata))
    assert adata.shape == tissue_adata.shape
    assert np.array_equal(adata.X.toarray(), tissue_adata.X.toarray())
    assert np.array_equal(adata.obsm["spatial"], tissue_adata.obsm["spatial"])
    # The bytes are a file that anndata reads.
    path = io.BytesIO(tissue.write_h5ad(tissue_adata))
    assert anndata.read_h5ad(path).shape == tissue_adata.shape


def test_embedding_equals_the_pipeline(client, server, body, tissue_adata):
    response = client.post("/v1/tissue/embedding", params=GRAPH, content=body, headers=H5AD)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == tissue.NPY
    assert response.headers[CELLS_HEADER] == str(tissue_adata.n_obs)
    embeddings = np.load(io.BytesIO(response.content))
    expected = server.pipelines["embedding"](tissue_adata, sample_key="sample", radius=30.0, num_workers=0)
    assert np.array_equal(embeddings, expected)


def test_embedding_is_the_same_on_a_second_call(client, body):
    first = client.post("/v1/tissue/embedding", params=GRAPH, content=body, headers=H5AD)
    second = client.post("/v1/tissue/embedding", params=GRAPH, content=body, headers=H5AD)
    assert first.content == second.content


def test_embedding_takes_the_pipeline_arguments(client, body):
    params = {**GRAPH, "cells_per_batch": "7", "num_hops": "1", "with_centre_cells": "false", "gene_key": "index"}
    response = client.post("/v1/tissue/embedding", params=params, content=body, headers=H5AD)
    assert response.status_code == 200, response.text


def test_simulation_returns_an_h5ad(client, body, tissue_adata):
    response = client.post("/v1/tissue/simulation", params=GRAPH, content=body, headers=H5AD)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == tissue.H5AD
    adata = tissue.read_h5ad(response.content)
    assert adata.shape == tissue_adata.shape


def test_classification_returns_probabilities(client, body, tissue_adata):
    response = client.post("/v1/tissue/classification", params=GRAPH, content=body, headers=H5AD)
    assert response.status_code == 200, response.text
    result = response.json()
    assert sorted(result["labels"]) == ["x", "y"]
    scores = np.array(result["scores"])
    assert scores.shape == (tissue_adata.n_obs, 2)
    assert np.allclose(scores.sum(axis=1), 1.0)


def test_classification_without_a_classifier_is_404(model_dir, body):
    server = Server.load(model_dir, ["embedding", "classification"], "cpu")
    assert sorted(server.pipelines) == ["embedding"]
    client = TestClient(create_app(server))
    response = client.post("/v1/tissue/classification", params=GRAPH, content=body, headers=H5AD)
    assert response.status_code == 404


def test_unknown_task_is_404(client, body):
    assert client.post("/v1/tissue/nothing", content=body, headers=H5AD).status_code == 404


def test_no_coordinates_is_422(client, tissue_adata):
    adata = tissue_adata.copy()
    del adata.obsm["spatial"]
    response = client.post("/v1/tissue/embedding", params=GRAPH, content=tissue.write_h5ad(adata), headers=H5AD)
    assert response.status_code == 422, response.text


def test_unknown_gene_column_is_422(client, body):
    params = {**GRAPH, "gene_key": "nothing"}
    response = client.post("/v1/tissue/embedding", params=params, content=body, headers=H5AD)
    assert response.status_code == 422


def test_bad_arguments_are_400(client, body):
    for params in ({"nothing": "1"}, {"radius": "far"}, {"with_centre_cells": "maybe"}):
        response = client.post("/v1/tissue/embedding", params=params, content=body, headers=H5AD)
        assert response.status_code == 400, params


def test_a_body_that_is_not_h5ad_is_400(client):
    response = client.post("/v1/tissue/embedding", content=b"not a file", headers=H5AD)
    assert response.status_code == 400


def test_another_content_type_is_415(client, body):
    response = client.post("/v1/tissue/embedding", content=body, headers={"content-type": "text/plain"})
    assert response.status_code == 415


def test_metrics_count_requests_and_cells(client, body):
    client.post("/v1/tissue/embedding", params=GRAPH, content=body, headers=H5AD)
    text = client.get("/metrics").text
    assert "singlomers_requests_in_flight 0" in text
    assert 'singlomers_requests_total{task="embedding",status="200"}' in text
    assert 'singlomers_cells_total{task="embedding"}' in text


def test_the_model_id_is_the_name_of_the_linked_directory(model_dir, tmp_path):
    link = tmp_path / "current"
    link.symlink_to(model_dir)
    assert Server.load(link, ["embedding"], "cpu").model_id == model_dir.name
