"""Tests for Step 10 classification URI run, derivation, obs compare, and exports (T23, T24)."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import tempfile
from pathlib import Path

import anndata
import boto3
import httpx
import numpy as np
import pandas as pd
import skops.io as sio
from moto import mock_aws
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from singlomers_web.app import create_app
from singlomers_web.settings import Settings

H = {"X-Singlomers-Web": "1"}


def _sample_bytes(n_cells: int = 30) -> bytes:
    rng = np.random.default_rng(7)
    linear = rng.exponential(1.0, size=(n_cells, 8))
    x = np.log1p(linear / linear.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)  # CP10K log1p
    labels = ["tumour" if i % 3 == 0 else ("stroma" if i % 3 == 1 else "immune") for i in range(n_cells)]
    adata = anndata.AnnData(
        X=x,
        obs=pd.DataFrame({"cell_type": labels}, index=[f"cell_{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"ENSG{i:06d}" for i in range(8)]),
    )
    adata.obsm["spatial"] = rng.uniform(0, 100, size=(n_cells, 2)).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".h5ad") as f:
        adata.write_h5ad(f.name)
        return Path(f.name).read_bytes()


def _valid_skops_bytes() -> bytes:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 16)).astype(np.float32)
    y = np.array(["immune", "stroma", "tumour"] * 10)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
    clf.fit(x, y)
    return sio.dumps(clf)


async def test_t23_t24_classification_uri_derive_compare_and_exports(tmp_path: Path) -> None:
    with mock_aws():
        await _run_t23_t24(tmp_path)


async def _run_t23_t24(tmp_path: Path) -> None:
    s3 = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    s3.create_bucket(Bucket="bkt")

    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "cifm-test", "api_kind": "http"}]})
        if path == "/v1/models/cifm-test/v1/tissue/classification":
            assert request.headers.get("content-type", "").startswith("application/json")
            body = json.loads(request.content.decode())
            captured_payloads.append(body)
            out_uri = body["output_uri"]
            assert out_uri.endswith(".npz")
            out_key = out_uri.split("/", 3)[3]
            # 30 cells, 3 classes: match truth on 27/30 cells (cells 0..26 match, 27..29 differ).
            labels = np.array(["immune", "stroma", "tumour"])
            scores = np.full((30, 3), 0.1, dtype=np.float32)
            for i in range(30):
                truth_cls = 2 if i % 3 == 0 else (1 if i % 3 == 1 else 0)
                pred_cls = truth_cls if i < 27 else (truth_cls + 1) % 3
                scores[i, pred_cls] = 0.8
            buf = io.BytesIO()
            np.savez(buf, scores=scores, labels=labels)
            s3.put_object(Bucket="bkt", Key=out_key, Body=buf.getvalue())
            return httpx.Response(200, json={"output_uri": out_uri, "cells": 30, "classes": 3})
        return httpx.Response(404)

    creds = tmp_path / "creds"
    creds.write_text("[default]\naws_access_key_id = test\naws_secret_access_key = test\n")
    settings = Settings(
        data_dir=tmp_path / "data",
        switchyard_url="https://switchyard.test",
        key="wk-key",
        s3_bucket="bkt",
        s3_region="us-east-1",
        s3_credentials=creds,
    )
    app = create_app(settings, transport=httpx.MockTransport(handler))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            # T23: reject untrusted/corrupt .skops upload.
            bad_clf = await api.put(
                "/api/classifiers?name=bad",
                content=b"not-a-skops-zip",
                headers={"content-type": "application/octet-stream", **H},
            )
            assert bad_clf.status_code == 400

            # Upload valid .skops classifier.
            ok_clf = await api.put(
                "/api/classifiers?name=breast-head&base_model=cifm-test",
                content=_valid_skops_bytes(),
                headers={"content-type": "application/octet-stream", **H},
            )
            assert ok_clf.status_code == 201, ok_clf.text
            clf_row = ok_clf.json()
            clf_id = clf_row["id"]
            assert clf_row["classes"] == ["immune", "stroma", "tumour"]

            # Upload small sample (well below BODY_LIMIT).
            up = await api.put(
                "/api/samples?name=tiny-breast.h5ad",
                content=_sample_bytes(30),
                headers={"content-type": "application/x-hdf5", **H},
            )
            assert up.status_code in (200, 201)
            sid = up.json()["id"]

            # T23: POST /api/runs with task=classification + classifier_id forces URI form.
            r = await api.post(
                "/api/runs",
                json={
                    "sample_id": sid,
                    "model": "cifm-test",
                    "task": "classification",
                    "classifier_id": clf_id,
                    "arguments": {"min_cells_per_sample": 1},
                    "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
                },
                headers=H,
            )
            assert r.status_code == 201, r.text
            rid = r.json()["id"]
            for _ in range(120):
                cur = (await api.get(f"/api/runs/{rid}")).json()
                if cur["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert cur["state"] == "done", cur.get("error")
            assert cur["form"] == "uri"
            assert len(captured_payloads) == 1
            assert captured_payloads[0]["classifier_uri"] == clf_row["s3_uri"]
            assert captured_payloads[0]["classifier_sha256"] == clf_row["sha256"]

            # View and binary columns.
            view = (await api.get(f"/api/runs/{rid}/view")).json()
            assert view["task"] == "classification"
            assert view["classification"]["labels"] == ["immune", "stroma", "tumour"]
            assert sum(view["classification"]["counts"]) == 30
            pred_bytes = (await api.get(f"/api/runs/{rid}/columns/pred_class")).content
            conf_bytes = (await api.get(f"/api/runs/{rid}/columns/confidence")).content
            margin_bytes = (await api.get(f"/api/runs/{rid}/columns/margin")).content
            prob0_bytes = (await api.get(f"/api/runs/{rid}/columns/prob:0")).content
            assert np.frombuffer(pred_bytes, dtype="<u2").shape == (30,)
            assert np.allclose(np.frombuffer(conf_bytes, dtype="<f4"), 0.8)
            assert np.allclose(np.frombuffer(margin_bytes, dtype="<f4"), 0.7)
            assert np.frombuffer(prob0_bytes, dtype="<f4").shape == (30,)

            # agent-mcp T3: the digest of a classification, with the comparison of the obs column that matches.
            digest = json.loads((tmp_path / "data" / "runs" / str(rid) / "agent.json").read_text())
            cls = digest["classification"]
            assert cls["classifier"]["id"] == clf_id and cls["classifier"]["class_count"] == 3
            assert cls["summary"]["cells"] == 30 and cls["summary"]["low_confidence_cells_lt_0_5"] == 0
            assert sum(item["cells"] for item in cls["per_class"]) == 30
            assert cls["top_confusion_boundaries"] == []  # each margin is 0.7: no pair is ambiguous
            assert [c["obs"] for c in cls["auto_obs_comparisons"]] == ["cell_type"]
            assert cls["auto_obs_comparisons"][0]["accuracy"] == 0.9
            assert len(cls["auto_obs_comparisons"][0]["top_confusions"]) == 3

            recs = await api.get(f"/api/runs/{rid}/records.jsonl?pred_class=immune&max_margin=0.9&sort=confidence:desc")
            assert recs.status_code == 200, recs.text
            lines = [json.loads(line) for line in recs.text.splitlines()]
            assert lines[0]["_meta"]["scope"] == "cells" and lines[0]["_meta"]["total_matching"] == len(lines) - 1
            assert len(lines) > 1 and all(row["pred_class"] == "immune" for row in lines[1:])
            served = (await api.get(f"/api/runs/{rid}/agent")).json()
            assert served["run"]["state"] == "done" and served["run"]["classifier_id"] == clf_id

            # T24: Ground-truth obs comparison.
            cmp_res = await api.get(f"/api/runs/{rid}/compare?obs=cell_type")
            assert cmp_res.status_code == 200, cmp_res.text
            cmp_body = cmp_res.json()
            assert cmp_body["obs"] == "cell_type"
            assert cmp_body["cells"] == 30
            assert cmp_body["accuracy"] == 0.9
            assert cmp_body["macro_f1"] == 0.9
            assert cmp_body["labels"] == ["immune", "stroma", "tumour"]
            assert sum(sum(row) for row in cmp_body["matrix"]) == 30
            assert (await api.get(f"/api/runs/{rid}/compare?obs=missing_col")).status_code == 404

            # T24: Raw output (.npz), annotated .h5ad, and table.csv downloads.
            raw = await api.get(f"/api/runs/{rid}/output")
            assert raw.status_code == 200
            assert raw.headers["content-disposition"].endswith('.npz"')

            ann = await api.get(f"/api/runs/{rid}/download")
            assert ann.status_code == 200
            dl_path = tmp_path / "annotated-cls.h5ad"
            dl_path.write_bytes(ann.content)
            ad = anndata.read_h5ad(dl_path)
            assert "singlomers_class" in ad.obs
            assert "singlomers_confidence" in ad.obs
            assert "singlomers_margin" in ad.obs
            assert ad.obsm["X_singlomers_probs"].shape == (30, 3)
            assert ad.uns["singlomers_run"]["task"] == "classification"

            tbl = await api.get(f"/api/runs/{rid}/table.csv")
            assert tbl.status_code == 200
            rows = list(csv.reader(io.StringIO(tbl.text)))
            assert rows[0] == [
                "cell_id",
                "x",
                "y",
                "pred_class",
                "confidence",
                "margin",
                "prob:immune",
                "prob:stroma",
                "prob:tumour",
            ]
            assert len(rows) == 31
