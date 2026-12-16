"""The input and output checks of the server, and `GET /v1/vocabulary` (T23 of designs/qc-and-normalization.org)."""

from unittest import mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from singlomers_serve import tissue
from singlomers_serve.app import create_app
from singlomers_serve.server import Server, TaskError

from .conftest import GENES, make_tissue

GRAPH = {"sample_key": "sample", "radius": "30", "min_cells_per_sample": "10"}
H5AD = {"content-type": tissue.H5AD}


@pytest.fixture(scope="module")
def server(model_dir):
    return Server.load(model_dir, ["embedding", "simulation"], "cpu", "tiny")


@pytest.fixture(scope="module")
def client(server):
    return TestClient(create_app(server))


def test_vocabulary_lists_the_genes_of_the_model(client):
    response = client.get("/v1/vocabulary")
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "tiny"
    assert body["gene_vocabulary"] == [[gene] for gene in GENES]


def test_nan_input_gives_422_with_checks(client):
    adata = make_tissue()
    adata.X.data[:2] = np.nan
    response = client.post("/v1/tissue/embedding", params=GRAPH, content=tissue.write_h5ad(adata), headers=H5AD)
    assert response.status_code == 422
    body = response.json()
    codes = {check["code"] for check in body["checks"]}
    assert "expression_finite" in codes
    assert all(check["level"] == "error" for check in body["checks"])


def test_no_gene_overlap_gives_422_with_checks(client):
    adata = make_tissue()
    adata.var["ensembl"] = [f"ENSG{index:011d}" for index in range(len(GENES))]
    params = {**GRAPH, "gene_key": "ensembl"}
    response = client.post("/v1/tissue/embedding", params=params, content=tissue.write_h5ad(adata), headers=H5AD)
    assert response.status_code == 422
    assert [check["code"] for check in response.json()["checks"]] == ["gene_vocab_overlap"]


def test_genes_in_model_order_are_not_compared_by_id(client):
    adata = make_tissue()
    adata.var_names = [f"other{index}" for index in range(len(GENES))]
    response = client.post("/v1/tissue/embedding", params=GRAPH, content=tissue.write_h5ad(adata), headers=H5AD)
    assert response.status_code == 200


def test_raw_counts_are_a_warning_and_the_run_goes_on(client):
    adata = make_tissue()
    adata.X.data = np.round(np.expm1(adata.X.data))
    response = client.post("/v1/tissue/embedding", params=GRAPH, content=tissue.write_h5ad(adata), headers=H5AD)
    assert response.status_code == 200


def test_too_few_cells_gives_422(client):
    params = {**GRAPH, "min_cells_per_sample": "1000"}
    response = client.post(
        "/v1/tissue/embedding", params=params, content=tissue.write_h5ad(make_tissue()), headers=H5AD
    )
    assert response.status_code == 422
    assert response.json()["checks"][0]["code"] == "sample_min_cells"


def test_nan_output_is_a_server_fault(server):
    nan = np.full((4, 3), np.nan, dtype=np.float32)
    with mock.patch.object(server, "_call", return_value=nan), pytest.raises(TaskError) as error:
        server.run_adata(
            "embedding", make_tissue(), {"sample_key": "sample", "radius": 30.0, "min_cells_per_sample": 10}
        )
    assert error.value.status == 500
    assert error.value.checks[0]["code"] == "output_finite"


def test_pipeline_gets_sanity_mode_off(server):
    with mock.patch.object(server, "_call", wraps=server._call) as call:
        server.run_adata(
            "embedding", make_tissue(), {"sample_key": "sample", "radius": 30.0, "min_cells_per_sample": 10}
        )
    assert call.call_args.args[2]["sanity_mode"] == "off"


def test_plain_errors_keep_their_body(client):
    response = client.post("/v1/tissue/embedding", content=b"not h5ad", headers=H5AD)
    assert response.status_code == 400
    assert set(response.json()) == {"error"}
