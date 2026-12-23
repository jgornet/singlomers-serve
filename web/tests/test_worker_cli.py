"""Unit tests for singlomers-worker CLI (T14 of designs/web-runtime.org, T17-T23 of web-runtime-run-fixes.org)."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tarfile
import time
import uuid
from pathlib import Path

import anndata
import httpx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from singlomers.data.vocabularies import resolve_known_vocabulary

from singlomers_web import batch_derive, derive, worker_cli
from singlomers_web.agent_format import RecordQuery, collect_gene_records
from singlomers_web.samples import preprocess_file, request_body, summarize, write_csc
from singlomers_web.training import validate_skops_bytes
from singlomers_web.xenium import convert_archive
from tests.conftest import make_h5ad
from tests.test_preprocess_api import MODEL, raw_sample
from tests.xenium_fixture import pack_tar, pack_zip, write_xenium_dir

HOT, COLD = "singlomers-gke-hot", "singlomers-gke"


class FakeSignerTransport(httpx.BaseTransport):
    """In-memory mock for Go's :8081 internal signer + S3 presigned URLs, enforcing attempt prefix scope."""

    def __init__(self, job_id: str, attempt: int, token: str):
        self.job_id = job_id
        self.attempt = attempt
        self.token = token
        self.objects: dict[tuple[str, str], bytes] = {}
        self.multipart: dict[str, tuple[str, str, dict[int, bytes]]] = {}
        self.mp_counter = 0
        self.multipart_completed = 0
        self.multipart_aborted = 0
        self.fail_part = 0  # the number of a part that gets an HTTP 500

    def may_read(self, bucket: str, key: str) -> bool:
        """SignJobKey() of the server. The spec of an older test has no allowed_reads, and all its reads are good."""
        reads = json.loads(self.objects[("spec", "spec.json")]).get("allowed_reads")
        return reads is None or any(
            r["bucket"] == bucket and (key.startswith(r["key"]) if r.get("prefix") else key == r["key"]) for r in reads
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request.read()  # a file body is a stream
        path = request.url.path
        if path == "/spec.json":
            return httpx.Response(200, content=self.objects[("spec", "spec.json")])
        if path == f"/internal/jobs/{self.job_id}/sign":
            if request.headers.get("Authorization") != f"Bearer {self.token}":
                return httpx.Response(403, json={"error": "bad token"})
            body = json.loads(request.content)
            bucket, op, key = body["bucket"], body["op"], body["key"]
            gen_prefix = f"gen/j{self.job_id}-a{self.attempt}/"
            job_prefix = f"cpu-jobs/{self.job_id}/a{self.attempt}/"
            if op == "GET" and not key.startswith((gen_prefix, job_prefix)) and not self.may_read(bucket, key):
                return httpx.Response(403, json={"error": "object key outside job scope"})
            if op in ("PUT", "MP_INIT", "MP_PART"):
                if not (key.startswith(gen_prefix) or key.startswith(job_prefix)):
                    return httpx.Response(403, json={"error": f"out of scope: {key}"})
            if op == "MP_INIT":
                self.mp_counter += 1
                uid = f"mp-{self.mp_counter}"
                self.multipart[uid] = (bucket, key, {})
                return httpx.Response(200, json={"upload_id": uid})
            if op == "MP_PART":
                uid = body["upload_id"]
                pn = body["part_number"]
                return httpx.Response(200, json={"url": f"http://s3.local/mp/{uid}/{pn}"})
            return httpx.Response(200, json={"url": f"http://s3.local/obj/{bucket}/{key}"})

        if path == f"/internal/jobs/{self.job_id}/multipart/complete":
            body = json.loads(request.content)
            uid = body["upload_id"]
            bucket, key, parts = self.multipart.pop(uid)
            joined = b"".join(parts[p["part_number"]] for p in sorted(body["parts"], key=lambda x: x["part_number"]))
            self.objects[(bucket, key)] = joined
            self.multipart_completed += 1
            return httpx.Response(200, json={"ok": True})

        if path == f"/internal/jobs/{self.job_id}/multipart/abort":
            self.multipart.pop(json.loads(request.content)["upload_id"])
            self.multipart_aborted += 1
            return httpx.Response(200, json={"ok": True})

        if path.startswith("/mp/"):
            _, _, uid, pn = path.split("/", 3)
            if int(pn) == self.fail_part:
                return httpx.Response(500)
            self.multipart[uid][2][int(pn)] = request.content
            return httpx.Response(200, headers={"ETag": f'"{pn}"'})

        if path.startswith("/obj/"):
            _, _, bucket, key = path.split("/", 3)
            if request.method == "PUT":
                assert request.headers["Content-Length"] == str(len(request.content))  # S3 takes no chunked body
                self.objects[(bucket, key)] = request.content
                return httpx.Response(200)
            if request.method == "GET":
                if (bucket, key) not in self.objects:
                    return httpx.Response(404)
                return httpx.Response(200, content=self.objects[(bucket, key)])

        return httpx.Response(404)


def _sample_h5ad_bytes(tmp_path: Path) -> bytes:
    x = scipy.sparse.csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=np.float32))
    obs = pd.DataFrame({"cell type with spaces": ["T", "B"], "score": [0.5, 1.5]}, index=["c0", "c1"])
    var = pd.DataFrame({"ensembl": ["ENSG1", "ENSG2", "ENSG3"]}, index=["SYM1", "SYM2", "SYM3"])
    adata = anndata.AnnData(X=x, obs=obs, var=var)
    adata.obsm["spatial"] = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    p = tmp_path / "sample.h5ad"
    adata.write_h5ad(p)
    return p.read_bytes()


class Lab:
    """The objects, the rows and the jobs of a test. A spec has the shape of server/internal/store/jobspec.go."""

    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path
        self.tr = FakeSignerTransport("", 1, "secret-tok")
        self.client = httpx.Client(transport=self.tr)
        self.runs = 0

    def job(self, spec: dict, **kw) -> tuple[dict, str]:
        """Run 1 job. Return result.json and the generation of the job."""
        job_id = str(uuid.uuid4())
        self.tr.job_id = job_id
        envelope = {"job_id": job_id, "attempt": 1, "gcs_bucket": HOT, "wasabi_bucket": COLD, "spec_version": 1}
        self.tr.objects[("spec", "spec.json")] = json.dumps({**envelope, **spec}).encode()
        code = worker_cli.run_job(
            "http://s3.local/spec.json", "http://signer.local", job_id, "secret-tok", client=self.client, **kw
        )
        assert code == 0
        return json.loads(self.tr.objects[(HOT, f"cpu-jobs/{job_id}/a1/result.json")]), f"j{job_id}-a1"

    def ok(self, spec: dict, **kw) -> tuple[dict, dict[str, str]]:
        """Run 1 job that must be good. Return its result payload, and the files of the generation it wrote."""
        result, generation = self.job(spec, **kw)
        assert result["status"] == "ok", (spec["kind"], result["error"])
        manifest = self.tr.objects.get((HOT, f"gen/{generation}/manifest.json"))
        return result["result"], json.loads(manifest)["files"] if manifest else {}

    def read(self, files: dict[str, str], name: str) -> bytes:
        return self.tr.objects[(HOT, files[name])]

    def sample(self, name: str, *, summary: dict | None = None, **kw) -> dict:
        path = make_h5ad(self.tmp / f"{name}.h5ad", **kw)
        self.tr.objects[(COLD, f"samples/{name}/sample.h5ad")] = path.read_bytes()
        cells, genes = anndata.read_h5ad(path, backed="r").shape
        return {
            "id": name,
            "name": f"{name}.h5ad",
            "source": "upload",
            "bytes": path.stat().st_size,
            "cells": cells,
            "genes": genes,
            "summary": summary or {},
            "created_at": "2026-12-23T00:00:00Z",
        }

    def run(self, sample: dict, task: str, output: bytes, *, batch_id: int | None = None, **arguments) -> dict:
        """A member of a spec: the run row, the sample row and the classifier row. The output is on Wasabi."""
        self.runs += 1
        name = {"embedding": "output.npy", "classification": "output.npz", "simulation": "output.h5ad"}[task]
        key = f"runs/{self.runs}/{name}"
        self.tr.objects[(COLD, key)] = output
        row = {
            "id": self.runs,
            "batch_id": batch_id,
            "sample_id": sample["id"],
            "model": "m",
            "task": task,
            "arguments": arguments,
            "input": {"coordinates_key": "spatial", "gene_key": "index", "normalize": False},
            "state": "deriving",
            "cells": sample["cells"],
            "output_bytes": len(output),
            "output_key": key,
            "artifact_generation": "",
            "classifier_id": None,
            "sanity_report": None,
            "wait_seconds": 0.0,
            "request_seconds": 1.5,
            "derive_seconds": None,
            "created_at": "2026-12-23T00:00:00Z",
            "finished_at": None,
        }
        return {"run": row, "sample": sample, "classifier": None}

    def derive(self, member: dict) -> dict[str, str]:
        """The derive_run job of a member. The member gets the generation, as the controller stores it."""
        payload, files = self.ok({"kind": "derive_run", "run_id": member["run"]["id"], **member})
        member["run"].update(artifact_generation=payload["artifact_generation"], state="done")
        return files


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lab:
    def _forbid_db(*args, **kwargs):
        raise AssertionError("runtime job must not open any database connection")

    monkeypatch.setattr(sqlite3, "connect", _forbid_db)
    return Lab(tmp_path)


def npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def embedding(cells: int, seed: int = 0, width: int = 16) -> bytes:
    """An output with 3 cell types. Cell i has type i % 3, as in make_h5ad()."""
    centres = np.random.default_rng(0).normal(0, 40.0, (3, width))
    noise = np.random.default_rng(10 + seed).normal(0, 1, (cells, width))
    return npy((centres[np.arange(cells) % 3] + noise).astype(np.float32))


def scores_of(cells: int) -> tuple[np.ndarray, list[str]]:
    scores = np.random.default_rng(1).random((cells, 3)).astype(np.float32) * 0.2
    scores[np.arange(cells), np.arange(cells) % 3] += 1.0
    return scores, ["type_0", "type_1", "type_2"]


def npz(cells: int) -> bytes:
    buffer, (scores, labels) = io.BytesIO(), scores_of(cells)
    np.savez(buffer, scores=scores, labels=np.array(labels))
    return buffer.getvalue()


def simulation(lab: Lab, sample: dict) -> bytes:
    source = anndata.read_h5ad(io.BytesIO(lab.tr.objects[(COLD, f"samples/{sample['id']}/sample.h5ad")]))
    x = source.X.toarray()
    layers = {
        f"step_{k}": scipy.sparse.csr_matrix(x + np.random.default_rng(k).normal(0, 1 / k, x.shape)) for k in (1, 2)
    }
    path = lab.tmp / "simulation.h5ad"
    anndata.AnnData(X=layers["step_2"], var=pd.DataFrame(index=source.var_names), layers=layers).write_h5ad(path)
    return path.read_bytes()


def test_t17_derive_run_embedding_equals_derive_py(lab: Lab, tmp_path: Path) -> None:
    """T17: real clusters and views, the 2 names of a column in the manifest, and the files of derive.py."""
    member = lab.run(lab.sample("s1", cells=45), "embedding", embedding(45))
    payload, files = lab.ok({"kind": "derive_run", "run_id": 1, **member})
    assert (
        files["umap_1.bin"] == files["columns/umap_1.bin"] == f"gen/{payload['artifact_generation']}/columns/umap_1.bin"
    )
    assert payload["storage_bytes"] > 0 and payload["derive_seconds"] > 0
    labels = np.frombuffer(lab.read(files, "cluster.bin"), "<u2")
    view = json.loads(lab.read(files, "view.json"))
    assert labels.size == 45 and labels.max() > 0 and view["clusters"]["count"] == labels.max() + 1
    assert {"obs:cell_type", "obs:score", "cluster"} <= {c["name"] for c in view["columns"]}  # summarize() ran
    assert json.loads(lab.read(files, "agent.json"))["run"]["id"] == 1
    assert not [name for name in files if name.startswith("output.") or name == "request.h5ad"]

    folder = tmp_path / "direct"
    folder.mkdir()
    np.save(folder / "output.npy", np.load(io.BytesIO(embedding(45))))
    direct = derive.derive_embedding(folder, 45)
    assert direct["clusters"] == view["clusters"]
    for name in ("cluster", "umap_1", "umap_2", "pca_1", "pca_2"):
        assert lab.read(files, f"{name}.bin") == (folder / "columns" / f"{name}.bin").read_bytes()


@pytest.mark.parametrize("task", ["simulation", "classification", "inline"])
def test_t18_derive_run_of_the_other_tasks(lab: Lab, task: str) -> None:
    """T18: an .h5ad with 2 steps, an .npz, and the inline JSON that an older release stored as output.npz."""
    sample = lab.sample("s1", cells=36)
    if task == "simulation":
        member = lab.run(sample, "simulation", simulation(lab, sample), radius="400.0", clamps="ENSG00000000001:NKD")
    else:
        scores, labels = scores_of(36)
        inline = json.dumps({"scores": scores.tolist(), "labels": labels}).encode()
        member = lab.run(sample, "classification", inline if task == "inline" else npz(36))
    files = lab.derive(member)
    view = json.loads(lab.read(files, "view.json"))
    assert view["cells"] == 36
    if task == "simulation":
        assert view["num_steps"] == 2 and view["scores"]["cells"] == 36
        assert {"columns/sim_step_1.csc/data.npy", "gene_r.npy", "cell_r_step_2.bin"} <= set(files)
    else:
        assert view["classification"]["counts"] == [12, 12, 12]
        assert np.frombuffer(lab.read(files, "pred_class.bin"), "<u2").tolist() == [i % 3 for i in range(36)]
        assert {"prob_0.bin", "columns/prob_2.bin"} <= set(files)
    spec = {"kind": "annotated", "run_id": 1, "run_generation": member["run"]["artifact_generation"], **member}
    payload, _ = lab.ok(spec)
    out = anndata.read_h5ad(io.BytesIO(lab.tr.objects[(COLD, payload["download_object_key"])]))
    assert ("singlomers_simulation_step_1" in out.layers) if task == "simulation" else "singlomers_class" in out.obs


def test_t19_faults_of_the_input_end_with_no_retry(lab: Lab) -> None:
    """T19: client.RunFailed, a missing object and an old normalized run give a typed result, not a crash."""
    member = lab.run(lab.sample("s1", cells=2), "embedding", embedding(2))
    result, _ = lab.job({"kind": "derive_run", "run_id": 1, **member})
    assert (result["status"], result["http_code"], result["retryable"]) == ("error", 422, False), result
    assert "cells" in result["error"]
    member = lab.run(lab.sample("s2", cells=30), "embedding", embedding(30))
    del lab.tr.objects[(COLD, "runs/2/output.npy")]
    result, _ = lab.job({"kind": "derive_run", "run_id": 2, **member})
    assert result["http_code"] == 422 and "runs/2/output.npy is missing" in result["error"]
    member["run"]["input"]["normalize"] = True
    result, _ = lab.job({"kind": "derive_run", "run_id": 2, **member})
    assert result["http_code"] == 422 and "make a new run" in result["error"]
    lab.tr.objects[(COLD, "uri-staging/empty")] = b""
    result, _ = lab.job({"kind": "validate_skops", "staging_key": "uri-staging/empty"})
    assert (result["status"], result["http_code"], result["retryable"]) == ("error", 400, False)


def test_t20_recluster_and_annotated(lab: Lab) -> None:
    """T20: recluster keeps the keys of the older generation, and the annotated file has the embedding."""
    member = lab.run(lab.sample("s1", cells=45), "embedding", embedding(45))
    before = lab.derive(member)
    first = member["run"]["artifact_generation"]
    payload, after = lab.ok(
        {"kind": "recluster", "run_id": 1, "resolution": 3.0, "prior_generation": first, **member},
    )
    changed = {name for name in after if after[name] != before.get(name)}
    assert changed == {"view.json", "agent.json", "gene_stats.npy", "cluster.bin", "columns/cluster.bin"}
    assert set(after) == set(before) and after["umap_1.bin"].startswith(f"gen/{first}/")
    view = json.loads(lab.read(after, "view.json"))
    assert view["clusters"]["resolution"] == 3.0 == payload["clusters"]["resolution"]
    assert np.frombuffer(lab.read(after, "cluster.bin"), "<u2").max() + 1 == view["clusters"]["count"]

    member["run"]["artifact_generation"] = payload["artifact_generation"]
    spec = {"kind": "annotated", "run_id": 1, "run_generation": payload["artifact_generation"], **member}
    payload, files = lab.ok(spec)
    assert files == {} and payload["download_object_key"].endswith("/annotated.h5ad")
    out = anndata.read_h5ad(io.BytesIO(lab.tr.objects[(COLD, payload["download_object_key"])]))
    np.testing.assert_array_equal(out.obsm["X_singlomers"], np.load(io.BytesIO(embedding(45))))
    assert out.obs["singlomers_leiden"].nunique() == view["clusters"]["count"]


def test_t13_gene_stats_equal_the_gene_records(lab: Lab, tmp_path: Path) -> None:
    """T13: gene_stats.npy has the values of collect_gene_records(), also after a recluster to more clusters."""
    sample = lab.sample("s1", cells=45)
    matrix = anndata.read_h5ad(io.BytesIO(lab.tr.objects[(COLD, "samples/s1/sample.h5ad")])).X
    write_csc(tmp_path / "ref" / "samples" / "s1" / "columns" / "X.csc", scipy.sparse.csr_matrix(matrix))
    counts = []

    def check(member: dict, files: dict[str, str], task: str) -> None:
        folder = tmp_path / "ref" / "runs" / "1"
        (folder / "columns").mkdir(parents=True, exist_ok=True)
        view, stats = json.loads(lab.read(files, "view.json")), np.load(io.BytesIO(lab.read(files, "gene_stats.npy")))
        clusters = view["clusters"]["count"] if task == "embedding" else 0
        counts.append(clusters)
        genes = len(view["genes"])
        assert stats.dtype == np.dtype("<f4") and stats.shape == ((2 + 4 * clusters) * genes,)
        blocks = stats.reshape(-1, genes)
        if clusters:
            (folder / "columns" / "cluster.bin").write_bytes(lab.read(files, "cluster.bin"))
        run = {"id": 1, "sample_id": "s1", "task": task}
        for cluster in range(max(1, clusters)):
            query = RecordQuery(cluster=cluster, limit=500, sort="gene_id:asc")
            _, rows = collect_gene_records(folder, view, run, query)
            order = np.argsort([gene["id"] for gene in view["genes"]])
            names = {"mean": 0, "pct": 1}
            if clusters:
                names |= {
                    name: 2 + 4 * cluster + i
                    for i, name in enumerate(("log2_fc", "pct_in", "pct_out", "mean_log1p_in"))
                }
            for name, block in names.items():
                np.testing.assert_allclose(blocks[block][order], [row[name] for row in rows], atol=6e-5, err_msg=name)

    member = lab.run(sample, "embedding", embedding(45))
    files = lab.derive(member)
    check(member, files, "embedding")
    prior = member["run"]["artifact_generation"]
    _, files = lab.ok({"kind": "recluster", "run_id": 1, "resolution": 3.0, "prior_generation": prior, **member})
    check(member, files, "embedding")
    assert counts[1] > counts[0]
    check(member, lab.derive(lab.run(sample, "classification", npz(45))), "classification")
    empty = derive.gene_stats(scipy.sparse.csc_matrix(np.eye(3, dtype=np.float32)), np.array([0, 2, 2]))
    assert np.isnan(empty.reshape(-1, 3)[6:10]).all() and np.isfinite(empty.reshape(-1, 3)[10:]).all()


def test_t23_a_failed_part_aborts_the_multipart_upload(lab: Lab) -> None:
    member = lab.run(lab.sample("s1", cells=30), "embedding", embedding(30))
    small = {"multipart_threshold": 1000, "multipart_part_size": 400}
    lab.ok({"kind": "derive_run", "run_id": 1, **member}, **small)
    assert lab.tr.multipart_completed >= 1 and lab.tr.multipart_aborted == 0
    lab.tr.fail_part = 2
    with pytest.raises(httpx.HTTPStatusError):  # the storage failed, so the Job crashes and the controller retries it
        lab.job({"kind": "derive_run", "run_id": 1, **member}, **small)
    assert lab.tr.multipart_aborted == 1 and lab.tr.multipart == {}


def cohort(lab: Lab, task: str, sizes: list[int]) -> tuple[dict, list[dict]]:
    """A batch row and its members, each with the state done and its views."""
    members = []
    for i, cells in enumerate(sizes):
        sample = lab.sample(f"s{i}", cells=cells, seed=i)
        if task == "embedding":
            output = embedding(cells, i)
        else:
            output = npz(cells) if task == "classification" else simulation(lab, sample)
        members.append(
            lab.run(sample, task, output, batch_id=5, **({"radius": "400.0"} if task != "embedding" else {}))
        )
        lab.derive(members[-1])
    batch = {
        "id": 5,
        "name": "cohort",
        "model": "m",
        "task": task,
        "classifier_id": None,
        "arguments": {},
        "state": "deriving",
        "artifact_generation": "",
        "created_at": "2026-12-23T00:00:00Z",
    }
    return batch, members


@pytest.mark.parametrize("task", ["embedding", "classification", "simulation"])
def test_t21_derive_batch_makes_a_cohort_view(lab: Lab, task: str) -> None:
    batch, members = cohort(lab, task, [45, 30])
    payload, files = lab.ok({"kind": "derive_batch", "batch_id": 5, "batch": batch, "members": members})
    view = json.loads(lab.read(files, "view.json"))
    assert (view["task"], view["cells"], view["num_samples"]) == (task, 75, 2)
    assert [s["offset"] for s in view["samples"]] == [0, 45] and payload["derive_seconds"] > 0
    assert np.bincount(np.frombuffer(lab.read(files, "sample.bin"), "<u2")).tolist() == [45, 30]
    if task == "embedding":
        assert view["clusters"]["count"] > 1 and {"graph.npz", "pca.npy", "umap.npy"} <= set(files)
    elif task == "classification":
        assert [s["cells"] for s in view["classification"]["per_sample"]] == [45, 30]
        assert len(lab.read(files, "prob_2.bin")) == 75 * 4
    else:
        assert len(view["per_sample"]) == 2 and view["gene_leaderboard"]

    lab.tr.objects[(HOT, "gen/empty/manifest.json")] = b'{"files": {}}'
    members[0]["run"]["artifact_generation"] = "empty"
    result, _ = lab.job({"kind": "derive_batch", "batch_id": 5, "batch": batch, "members": members})
    assert result["http_code"] == 422 and "view.json" in result["error"]


def test_t21_batch_recluster_with_landmarks_and_t20_the_tar(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    """The clusters of the landmarks go to each cell, and the tar has the members in the order of the batch."""
    batch, members = cohort(lab, "embedding", [60, 45])
    original = batch_derive.derive_batch_from_paths
    monkeypatch.setattr(  # landmarks above 70 cells, in place of 1,000,000
        batch_derive, "derive_batch_from_paths", lambda *args: original(*args, max_cells=70)
    )
    payload, before = lab.ok({"kind": "derive_batch", "batch_id": 5, "batch": batch, "members": members})
    first = payload["artifact_generation"]
    assert json.loads(lab.read(before, "view.json"))["landmarks"] == 70 and "nearest.npy" in before
    spec = {"batch_id": 5, "batch": batch, "resolution": 3.0, "prior_generation": first}
    payload, after = lab.ok({"kind": "batch_recluster", **spec})
    assert {n for n in after if after[n] != before[n]} == {"view.json", "cluster.bin", "columns/cluster.bin"}
    labels = np.frombuffer(lab.read(after, "cluster.bin"), "<u2")
    view = json.loads(lab.read(after, "view.json"))
    assert labels.size == 105 and labels.max() + 1 == view["clusters"]["count"] == payload["clusters"]["count"]

    spec = {"batch_id": 5, "batch": batch, "members": members, "batch_generation": payload["artifact_generation"]}
    payload, _ = lab.ok({"kind": "batch_annotated", **spec}, multipart_threshold=5000, multipart_part_size=50_000)
    raw = lab.tr.objects[(COLD, payload["download_object_key"])]
    assert payload["download_object_key"].endswith("/archive.tar") and lab.tr.multipart_completed >= 1
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        names = tar.getnames()
        manifest = json.loads(tar.extractfile("manifest.json").read())
        assert names[:2] == ["manifest.json", "summary.csv"] and len(names) == 4
        assert [m["run_id"] for m in manifest["members"]] == [1, 2]
        second = anndata.read_h5ad(io.BytesIO(tar.extractfile(names[3]).read()))
    assert second.n_obs == 45 and second.obsm["X_singlomers_batch_umap"].shape == (45, 2)
    assert second.obs["singlomers_batch_leiden"].astype(int).tolist() == labels[60:].tolist()


@pytest.mark.parametrize("sizes", [[45], [45, 30, 36]])
def test_t22_cpu_fit_and_validate_skops(lab: Lab, sizes: list[int]) -> None:
    """T22: a verified classifier of 1 run or of a batch, with the values for the row in `classifiers`."""
    _, members = cohort(lab, "embedding", sizes)
    training = {"id": 7, "name": "t", "recipe": "classifier-fit", "hyperparams": {"label_key": "cell_type"}}
    spec = {"kind": "cpu_fit", "training_job_id": 7, "training": training, "members": members}
    result, generation = lab.job(spec)
    assert result["status"] == "ok", result["error"]
    payload = result["result"]
    assert (payload["hidden_size"], payload["classes"]) == (16, ["type_0", "type_1", "type_2"])
    assert payload["classifier_id"] == payload["sha256"][:16] and payload["metrics"]["accuracy"] > 0.9
    targets = {p["target_key"]: p["staging_key"] for p in result["promotions"]}
    assert set(targets) == {f"training/7/classifier/{name}" for name in ("classifier.skops", "metrics.json")}
    raw = lab.tr.objects[(COLD, targets["training/7/classifier/classifier.skops"])]
    assert validate_skops_bytes(raw) == (16, payload["classes"], payload["sha256"])

    lab.tr.objects[(COLD, "uri-staging/sk1")] = raw
    result, _ = lab.job({"kind": "validate_skops", "staging_key": "uri-staging/sk1"})
    assert (result["result"]["hidden_size"], result["result"]["classes"]) == (16, payload["classes"])
    lab.tr.objects[(COLD, "uri-staging/sk2")] = b"SKOPS_VALID_BYTES"
    result, _ = lab.job({"kind": "validate_skops", "staging_key": "uri-staging/sk2"})
    assert (result["status"], result["http_code"], result["promotions"]) == ("error", 400, [])
    for hyper in ({"label_key": "nope"}, {}):
        result, _ = lab.job({**spec, "training": {**training, "hyperparams": hyper}})
        assert (result["status"], result["http_code"]) == ("error", 400), result


def test_t23_a_test_covers_each_kind() -> None:
    """T23: each kind has a job in this file, and the `lab` fixture blocks sqlite3.connect in all of them."""
    source = Path(__file__).read_text()
    assert all(f'"kind": "{kind}"' in source for kind in worker_cli.RUNTIME_JOB_KINDS)
    assert len(worker_cli.RUNTIME_JOB_KINDS) == 12


def cold_reads(*keys: str) -> dict:
    return {"allowed_reads": [{"bucket": COLD, "key": key} for key in keys]}


def ingest_spec(key: str, content_type: str, min_counts: int = 20) -> dict:
    upload = {"name": "up", "staging_key": key, "content_type": content_type, "min_counts": min_counts}
    return {"kind": "ingest", **upload, **cold_reads(key)}


def test_t14_ingest_and_multipart(lab: Lab, tmp_path: Path) -> None:
    raw = _sample_h5ad_bytes(tmp_path)
    lab.tr.objects[(COLD, "uri-staging/up1")] = raw
    spec = ingest_spec("uri-staging/up1", "application/x-hdf5")
    result, generation = lab.job(spec, multipart_threshold=100, multipart_part_size=5000)
    sha = hashlib.sha256(raw).hexdigest()
    assert result["status"] == "ok" and result["promotions"][0]["target_key"] == f"samples/{sha}/sample.h5ad"
    assert lab.tr.objects[(COLD, result["promotions"][0]["staging_key"])] == raw
    columns = json.loads(lab.tr.objects[(HOT, f"gen/{generation}/columns/manifest.json")])
    assert columns["obs"]["cell type with spaces"]["key"].endswith(".bin")
    payload = result["result"]
    summary = payload["summary"]  # the run form reads the checks, and the views read the obs columns
    assert summary["coordinates"] == ["spatial"] and len(summary["preview"]) == 2 and summary["checks"]
    assert [c["name"] for c in summary["obs"]] == ["cell type with spaces", "score"]
    assert (payload["sample_id"], payload["name"], payload["source"]) == (sha, "up", "h5ad")
    assert payload["conversion"] is None and payload["preprocessing"] is None
    assert lab.tr.multipart_completed >= 2


def test_t5_ingest_a_xenium_archive(lab: Lab, tmp_path: Path) -> None:
    """T5: an archive gives the ID, the file and the conversion of convert_archive(), in each format."""
    source = write_xenium_dir(tmp_path / "src")
    archives = {
        "application/zip": pack_zip(source, tmp_path / "x.zip"),
        "application/x-tar": pack_tar(source, tmp_path / "x.tar", gz=False),
        "application/gzip": pack_tar(source, tmp_path / "x.tgz", gz=True),
    }
    (tmp_path / "work").mkdir()
    sha, converted, conversion = convert_archive(archives["application/zip"], tmp_path / "work", 10**9, 20)
    for content_type, path in archives.items():
        lab.tr.objects[(COLD, "uri-staging/x")] = path.read_bytes()
        payload, _ = lab.ok(ingest_spec("uri-staging/x", content_type))
        assert (payload["sample_id"], payload["source"], payload["conversion"]) == (sha, "xenium", conversion)
        assert (payload["cells"], payload["summary"]["detected_scale"]) == (conversion["cells"], "raw_counts")
        ours = lab.tr.objects[(COLD, f"cpu-jobs/{lab.tr.job_id}/a1/out/sample.h5ad")]
        np.testing.assert_array_equal(
            anndata.read_h5ad(io.BytesIO(ours)).X.toarray(), anndata.read_h5ad(converted).X.toarray()
        )
    payload, _ = lab.ok(ingest_spec("uri-staging/x", "application/gzip", min_counts=0))
    assert payload["sample_id"] != sha and payload["conversion"]["min_counts"] == 0
    for content_type, message in (("application/zip", "not a zip or tar"), ("application/x-hdf5", "")):
        lab.tr.objects[(COLD, "uri-staging/x")] = b"no archive"
        result, _ = lab.job(ingest_spec("uri-staging/x", content_type))
        assert (result["status"], result["http_code"], result["promotions"]) == ("error", 400, [])
        assert message in result["error"]


def preprocess_spec(lab: Lab, path: Path, payload: dict, *, limit: int = 10**6, vocabulary_key: str = "") -> dict:
    """The shape of BuildPreprocessSpec(). The kind follows dry_run, as in the server."""
    lab.tr.objects[(COLD, "samples/p1/sample.h5ad")] = path.read_bytes()
    parent = {"id": "p1", "name": "raw.h5ad", "source": "h5ad", "summary": summarize(path)}
    reads = cold_reads("samples/p1/sample.h5ad", *([vocabulary_key] if vocabulary_key else []))
    spec = {"parent": parent, "payload": payload, "max_nnz": limit, "vocabulary_key": vocabulary_key, **reads}
    return {"kind": "preprocess_dry_run" if payload.get("dry_run") else "preprocess", **spec}


def test_t5_preprocess_equals_preprocess_file(lab: Lab, tmp_path: Path) -> None:
    """T5: the report, the file and the provenance of preprocess_file(). A dry run writes only result.json."""
    path, out = raw_sample(tmp_path / "raw.h5ad"), tmp_path / "out.h5ad"
    payload = {"preset": "minimal", "sample_key": "sample", "target_model": MODEL}
    vocabulary = resolve_known_vocabulary(MODEL)

    before = set(lab.tr.objects)
    report, _ = lab.ok(preprocess_spec(lab, path, payload | {"dry_run": True}))
    want = preprocess_file(path, "raw.h5ad", [], payload | {"dry_run": True}, vocabulary, max_nnz=10**6, out=out)
    assert report == json.loads(json.dumps(want))
    new = set(lab.tr.objects) - before - {("spec", "spec.json"), (COLD, "samples/p1/sample.h5ad")}
    assert new == {(HOT, f"cpu-jobs/{lab.tr.job_id}/a1/result.json")}

    result, generation = lab.job(preprocess_spec(lab, path, payload))
    want = preprocess_file(path, "raw.h5ad", [], payload, vocabulary, max_nnz=10**6, out=out)
    derived = result["result"]
    assert (derived["name"], derived["source"], derived["genes"]) == ("raw (minimal)", "preprocessed", 10)
    assert derived["preprocessing"] == json.loads(json.dumps(want["preprocessing"]))
    assert derived["summary"]["detected_scale"] == "log1p_cp10k"
    raw = lab.tr.objects[(COLD, result["promotions"][0]["staging_key"])]
    assert derived["sample_id"] == hashlib.sha256(raw).hexdigest() and derived["bytes"] == len(raw)
    ours, theirs = anndata.read_h5ad(io.BytesIO(raw)), anndata.read_h5ad(out)
    np.testing.assert_array_equal(ours.X.toarray(), theirs.X.toarray())
    assert ours.var.equals(theirs.var) and (HOT, f"gen/{generation}/columns/manifest.json") in lab.tr.objects

    # The upload of a file that preprocess_adata() wrote is a preprocessed sample.
    lab.tr.objects[(COLD, "uri-staging/d")] = raw
    again, _ = lab.ok(ingest_spec("uri-staging/d", "application/x-hdf5"))
    assert (again["source"], again["sample_id"]) == ("preprocessed", derived["sample_id"]) and again["preprocessing"]


def test_t5_preprocess_vocabulary_of_a_trained_model(lab: Lab, tmp_path: Path) -> None:
    path, key = raw_sample(tmp_path / "raw.h5ad"), "training/4/model/config.json"
    genes = list(anndata.read_h5ad(path, backed="r").var_names[:3])
    payload = {"preset": "minimal", "target_model": "ft-mine", "dry_run": True}
    for field in ("gene_vocabulary", "gene_ids"):
        lab.tr.objects[(COLD, key)] = json.dumps({field: genes}).encode()
        report, _ = lab.ok(preprocess_spec(lab, path, payload, vocabulary_key=key))
        assert report["report"]["matched_genes"] == 3
    lab.tr.objects[(COLD, key)] = b"{}"
    for vocabulary_key in (key, ""):  # a model with no vocabulary, and a name that nobody knows
        result, _ = lab.job(preprocess_spec(lab, path, payload, vocabulary_key=vocabulary_key))
        assert result["http_code"] == 400 and "the gene vocabulary of 'ft-mine' is not known" in result["error"]


def test_t5_preprocess_errors_are_typed(lab: Lab, tmp_path: Path) -> None:
    path = raw_sample(tmp_path / "raw.h5ad")
    adata = anndata.read_h5ad(path)
    adata.layers["counts"] = adata.X.copy()
    adata.X.data[adata.X.data > 2] = 0
    adata.X.eliminate_zeros()
    adata.write_h5ad(path)
    small, large = adata.X.nnz, adata.layers["counts"].nnz

    def code(limit: int = large, dry_run: bool = True, **payload) -> int:
        spec = preprocess_spec(lab, path, {"preset": "minimal", "dry_run": dry_run, **payload}, limit=limit)
        spec["parent"]["summary"]["raw_layers"] = ["counts"]
        return lab.job(spec)[0]["http_code"]

    counts = {"qc": {"layer": "counts"}}
    assert (code(small, **counts), code(small), code(large, **counts)) == (413, 200, 200)
    for payload in ({"preset": "nope"}, {"qc": {"nope": 1}}, {"qc": {"min_counts": 10**9}}, {"coordinates_key": "no"}):
        assert code(dry_run=False, **payload) == 400, payload

    old = [{"kind": "ingest", "staging_key": "uri-staging/a", "content_type": "application/x-hdf5"}]
    old += [{"kind": "preprocess", "sample_id": "p1"}, {"kind": "preprocess_dry_run", "sample_id": "p1"}]
    for spec in old:  # a spec of the server before spec_version
        result, _ = lab.job(spec | {"spec_version": None})
        assert (result["http_code"], result["retryable"]) == (422, False) and "older release" in result["error"]


def training_spec(lab: Lab, recipe: str, hyper: dict, *samples: dict) -> dict:
    """The shape of BuildTrainingInputsSpec()."""
    ids = [sample["id"] for sample in samples]
    job = {"id": 7, "name": "t", "recipe": recipe, "base_model": "m", "hyperparams": hyper, "s3_prefix": "training/7"}
    reads = cold_reads(*(f"samples/{sid}/sample.h5ad" for sid in ids))
    return {
        "kind": "build_request",
        "training_job_id": 7,
        "training": job,
        "samples": samples,
        "sample_ids": ids,
        **reads,
    }


def test_t10_build_request_equals_request_body(lab: Lab, tmp_path: Path) -> None:
    """T10: the staged files equal request_body() with the arguments of _upload_inputs()."""
    first = lab.sample("a", summary={"coordinates": ["spatial"], "gene_key": "symbol"})
    second = lab.sample("b", cells=9)  # a row with no summary
    cases = [
        ("lora", {"label_key": "cell_type"}, "symbol", None, None),
        ("classifier-fit", {"label_key": "cell_type", "sample_key": "tissue"}, "symbol", "tissue", ["cell_type"]),
        ("lora", {"gene_key": "index", "coordinates_key": "spatial"}, "index", None, None),
    ]
    for recipe, hyper, gene_key, sample_key, labels in cases:
        result, _ = lab.job(training_spec(lab, recipe, hyper, first, second))
        assert result["status"] == "ok", result["error"]
        assert result["result"] == {"training_job_id": 7, "prepared_samples": 2}
        keys = {p["target_key"]: p["staging_key"] for p in result["promotions"]}
        assert list(keys) == ["training/7/inputs/a.h5ad", "training/7/inputs/b.h5ad"]
        for name, gene in (("a", gene_key), ("b", "index")):
            want = tmp_path / "want.h5ad"
            request_body(tmp_path / f"{name}.h5ad", want, "spatial", gene, sample_key, keep_obs_keys=labels)
            ours = anndata.read_h5ad(io.BytesIO(lab.tr.objects[(COLD, keys[f"training/7/inputs/{name}.h5ad"])]))
            theirs = anndata.read_h5ad(want)
            assert ours.obs.equals(theirs.obs) and ours.var.equals(theirs.var)
            np.testing.assert_array_equal(ours.X.toarray(), theirs.X.toarray())
            np.testing.assert_array_equal(ours.obsm["spatial"], theirs.obsm["spatial"])
            assert ("cell_type" in ours.obs) == (labels is not None)


def test_t10_build_request_errors_are_typed(lab: Lab) -> None:
    sample = lab.sample("a")

    def outcome(spec: dict) -> tuple[int, str]:
        result, _ = lab.job(spec)
        assert (result["status"], result["promotions"], result["retryable"]) == ("error", [], False)
        return result["http_code"], result["error"]

    assert outcome(training_spec(lab, "lora", {"gene_key": "nope"}, sample))[0] == 400
    refused = training_spec(lab, "lora", {}, sample) | cold_reads("samples/b/sample.h5ad")
    code, error = outcome(refused)
    assert code == 422 and "may not read the stored object samples/a/sample.h5ad" in error
    code, error = outcome({"kind": "build_request", "training_job_id": 7, "sample_ids": ["a"], "spec_version": None})
    assert code == 422 and "older release" in error
    lab.tr.token = "another"  # a bad token is not a fault of the key: the job crashes, and the server tries again
    with pytest.raises(httpx.HTTPStatusError):
        lab.job(training_spec(lab, "lora", {}, sample))


def test_t14_derive_simulation_accepts_superset_and_precutover_outputs(tmp_path: Path) -> None:
    measured = scipy.sparse.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0], [2.0, 1.0]], dtype=np.float32))
    positions = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    csc = tmp_path / "X.csc"
    csc.mkdir()
    inputs = derive.DeriveInputs(
        ids=["ENSG1", "ENSG2"],
        index_ids=["SYM1", "SYM2"],
        positions=positions,
        csc=csc,
        measured=measured,
    )

    # Case 1: post-cutover superset output carries original var.index ("SYM1", "SYM2").
    run1 = tmp_path / "run_superset"
    run1.mkdir()
    out1 = anndata.AnnData(X=measured.toarray(), var=pd.DataFrame(index=["SYM1", "SYM2"]))
    out1.layers["step_1"] = measured.toarray()
    out1.layers["step_2"] = measured.toarray()
    out1.write_h5ad(run1 / "output.h5ad")
    view1 = derive.derive_simulation(run1, inputs, radius=2.0)
    assert len(view1["steps"]) == 2

    # Case 2: retried pre-cutover output carries selected gene_key ("ENSG1", "ENSG2").
    run2 = tmp_path / "run_precutover"
    run2.mkdir()
    out2 = anndata.AnnData(X=measured.toarray(), var=pd.DataFrame(index=["ENSG1", "ENSG2"]))
    out2.write_h5ad(run2 / "output.h5ad")
    view2 = derive.derive_simulation(run2, inputs, radius=2.0)
    assert "scores" in view2 and view2["scores"]["cells"] == 3


def test_t14_offline_backfill_samples_runs_and_reclustered_batches(tmp_path: Path) -> None:
    db_path = tmp_path / "web.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE samples (id TEXT PRIMARY KEY);
        CREATE TABLE runs (id INTEGER PRIMARY KEY, task TEXT, state TEXT);
        CREATE TABLE batches (id INTEGER PRIMARY KEY, task TEXT, state TEXT);
        INSERT INTO samples VALUES ('s1');
        INSERT INTO runs VALUES (1, 'embedding', 'done');
        INSERT INTO batches VALUES (10, 'embedding', 'done');
        """
    )
    conn.commit()
    conn.close()

    data_dir = tmp_path / "data"
    (data_dir / "samples" / "s1").mkdir(parents=True)
    (data_dir / "samples" / "s1" / "sample.h5ad").write_bytes(_sample_h5ad_bytes(tmp_path))
    (data_dir / "runs" / "1").mkdir(parents=True)
    (data_dir / "runs" / "1" / "view.json").write_text('{"cells":2}')
    (data_dir / "batches" / "10").mkdir(parents=True)
    (data_dir / "batches" / "10" / "view.json").write_text('{"cells":2}')
    (data_dir / "batches" / "10" / "cluster.bin").write_bytes(b"\x00\x00\x00\x00")

    uploaded: dict[str, bytes] = {}

    class FakeGCS:
        def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:
            uploaded[Key] = Body

    c1 = worker_cli.backfill_offline(db_path, data_dir, FakeGCS(), "singlomers-gke-hot")
    assert c1 == {"samples": 1, "runs": 1, "batches": 1}
    assert "gen/backfill-sample-s1/columns/manifest.json" in uploaded
    assert "gen/backfill-run-1/manifest.json" in uploaded
    assert "gen/backfill-batch-10/manifest.json" in uploaded

    # Simulate a batch recluster updating only cluster.bin after initial pre-seed -> delta backfill catches it.
    cutoff = time.time() + 0.05
    time.sleep(0.1)
    (data_dir / "batches" / "10" / "cluster.bin").write_bytes(b"\x01\x00\x00\x00")
    c2 = worker_cli.backfill_offline(db_path, data_dir, FakeGCS(), "singlomers-gke-hot", changed_since=cutoff)
    assert c2 == {"samples": 0, "runs": 0, "batches": 1}


def test_t2_labels_with_a_missing_value(lab: Lab) -> None:
    """A category column with missing values: the manifest stores text, and the derive jobs of 2 tasks end well."""
    sample = lab.sample("s1", cells=45)
    key = (COLD, "samples/s1/sample.h5ad")
    adata = anndata.read_h5ad(io.BytesIO(lab.tr.objects[key]))
    adata.obs["cell_type"] = adata.obs["cell_type"].where(np.arange(45) % 5 != 0)
    adata.write_h5ad(lab.tmp / "missing.h5ad")
    lab.tr.objects[key] = (lab.tmp / "missing.h5ad").read_bytes()
    manifest, files = worker_cli.build_sample_artifacts(adata, "gen/g")
    column = manifest["obs"]["cell_type"]
    assert column["categories"] == ["nan", "type_0", "type_1", "type_2"]
    assert np.frombuffer(files[column["key"]], "<i4")[:3].tolist() == [0, 2, 3]
    lab.derive(lab.run(sample, "embedding", embedding(45)))
    lab.derive(lab.run(sample, "simulation", simulation(lab, sample), num_steps="2"))
