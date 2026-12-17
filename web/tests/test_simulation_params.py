"""Tests for simulation num_steps, gene clamps, sample gene lookup, and multi-step derivation."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import anndata
import httpx
import numpy as np
import pytest

from singlomers_web.app import create_app
from singlomers_web.clamps import KNOCKDOWN, OVEREXPRESS, format_clamps, parse_clamps
from singlomers_web.runs import validate_arguments
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad
from tests.fake_switchyard import make_fake


def test_parse_clamps_and_validate_arguments() -> None:
    parsed = parse_clamps("CASP1:NKD + GSDMD:1e4 + IL1B:2.5")
    assert [c.gene for c in parsed] == ["CASP1", "GSDMD", "IL1B"]
    assert parsed[0].value == pytest.approx(KNOCKDOWN)
    assert parsed[1].value == pytest.approx(OVEREXPRESS)
    assert parsed[2].value == pytest.approx(2.5)
    assert format_clamps(parsed) == "CASP1:NKD+GSDMD:1e4+IL1B:2.5"

    # Aliases normalize to canonical tokens
    assert format_clamps(parse_clamps("A:kd+B:oe+C:knockdown+D:overexpress")) == "A:NKD+B:1e4+C:NKD+D:1e4"

    # Valid simulation arguments
    args = validate_arguments("simulation", {"radius": 20, "num_steps": 5, "clamps": "G0:kd+G1:overexpress"})
    assert args == {"radius": "20.0", "num_steps": "5", "clamps": "G0:NKD+G1:1e4"}

    # Empty strings omitted
    assert validate_arguments("simulation", {"num_steps": "", "clamps": ""}) == {}

    # Reject bad steps
    for bad in (0, -1, 101, True, "5"):
        with pytest.raises(ValueError, match="num_steps"):
            validate_arguments("simulation", {"num_steps": bad})

    # Reject bad clamp syntax
    for bad_spec in ("G0", "G0:NKD,G1:1e4", "G0:NKD+G0:1e4", "G0:BAD", ":NKD"):
        with pytest.raises(ValueError):
            validate_arguments("simulation", {"clamps": bad_spec})

    # Simulation-only args rejected on embedding
    with pytest.raises(ValueError, match="unknown arguments"):
        validate_arguments("embedding", {"num_steps": 3})
    with pytest.raises(ValueError, match="unknown arguments"):
        validate_arguments("embedding", {"clamps": "G0:NKD"})


async def test_sample_genes_preflight_and_multistep_clamped_simulation(tmp_path: Path) -> None:
    h5ad = make_h5ad(tmp_path / "sim_sample.h5ad", cells=36, genes=6)
    data = tmp_path / "data"
    fake = make_fake(key="wk-key", aliases=("cifm-test",))
    settings = Settings(data_dir=data, switchyard_url="https://switchyard.test", key="wk-key")
    app = create_app(settings, transport=httpx.ASGITransport(app=fake))

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api:
            sample = (
                await api.put(
                    "/api/samples?name=sim_sample.h5ad",
                    content=h5ad.read_bytes(),
                    headers={"Content-Type": "application/x-hdf5"},
                )
            ).json()
            sid = sample["id"]

            # Sample genes endpoint returns IDs and symbols
            genes_resp = await api.get(f"/api/samples/{sid}/genes")
            assert genes_resp.status_code == 200
            genes_body = genes_resp.json()
            assert genes_body["gene_key"] == "index"
            assert len(genes_body["genes"]) == 6
            assert genes_body["genes"][0] == {"id": "ENSG00000000000", "symbol": "SYM0"}

            assert (await api.get(f"/api/samples/{sid}/genes?gene_key=missing")).status_code == 400
            assert (await api.get("/api/samples/nonexistent/genes")).status_code == 404

            # Preflight blocks unknown clamp gene
            bad_check = await api.post(
                "/api/runs/check",
                json={
                    "sample_id": sid,
                    "model": "cifm-test",
                    "task": "simulation",
                    "arguments": {"radius": 1000, "min_cells_per_sample": 1, "num_steps": 4, "clamps": "NO_SUCH:NKD"},
                    "input": {"coordinates_key": "spatial", "gene_key": "index"},
                },
            )
            assert bad_check.status_code == 200
            assert bad_check.json()["passed"] is False
            assert any(c["code"] == "clamp_gene_invalid" for c in bad_check.json()["checks"])

            # Preflight accepts mixing symbol and Ensembl ID
            ok_check = await api.post(
                "/api/runs/check",
                json={
                    "sample_id": sid,
                    "model": "cifm-test",
                    "task": "simulation",
                    "arguments": {
                        "radius": 1000,
                        "min_cells_per_sample": 1,
                        "num_steps": 4,
                        "clamps": "SYM0:NKD+ENSG00000000001:1e4",
                    },
                    "input": {"coordinates_key": "spatial", "gene_key": "index"},
                },
            )
            assert ok_check.status_code == 200
            assert ok_check.json()["passed"] is True

            # Start multi-step clamped simulation run
            created = await api.post(
                "/api/runs",
                json={
                    "sample_id": sid,
                    "model": "cifm-test",
                    "task": "simulation",
                    "arguments": {
                        "radius": 1000,
                        "min_cells_per_sample": 1,
                        "num_steps": 4,
                        "clamps": "SYM0:NKD+ENSG00000000001:1e4",
                    },
                    "input": {"coordinates_key": "spatial", "gene_key": "index"},
                },
            )
            assert created.status_code == 201, created.text
            run_doc = created.json()
            rid = run_doc["id"]
            assert run_doc["arguments"]["num_steps"] == "4"
            assert run_doc["arguments"]["clamps"] == "ENSG00000000000:NKD+ENSG00000000001:1e4"

            for _ in range(200):
                cur = (await api.get(f"/api/runs/{rid}")).json()
                if cur["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert cur["state"] == "done", cur.get("error")

            # Verify Switchyard received num_steps and canonical clamps
            sim_reqs = [req for req in fake.state.requests if req["path"].endswith("/simulation")]
            assert len(sim_reqs) == 1
            assert sim_reqs[0]["query"]["num_steps"] == "4"
            assert sim_reqs[0]["query"]["clamps"] == "ENSG00000000000:NKD+ENSG00000000001:1e4"

            # Verify view.json includes all steps and clamp metadata
            view = (await api.get(f"/api/runs/{rid}/view")).json()
            # designs/agent-mcp.org: a multi-step run has a digest of its last step
            assert (data / "runs" / str(rid) / "agent.json").is_file()
            digest = (await api.get(f"/api/runs/{rid}/agent")).json()
            assert (
                digest["run"]["state"] == "done"
                and digest["simulation"]["scores"]["gene_pearson_r"]["evaluated_genes"] >= 1
            )
            assert view["num_steps"] == 4
            assert len(view["steps"]) == 4
            assert [s["step"] for s in view["steps"]] == [1, 2, 3, 4]
            assert view["scores"] == view["steps"][-1]["scores"]
            assert view["clamps"] == [
                {"id": "ENSG00000000000", "symbol": "SYM0", "value": pytest.approx(-math.log1p(1e4)), "token": "NKD"},
                {"id": "ENSG00000000001", "symbol": "SYM1", "value": pytest.approx(math.log1p(1e4)), "token": "1e4"},
            ]

            # Verify step-indexed simulated gene columns
            for step in range(1, 5):
                g0 = np.frombuffer(
                    (await api.get(f"/api/runs/{rid}/columns/sim:step:{step}:ENSG00000000000")).content, dtype="<f4"
                )
                g1 = np.frombuffer(
                    (await api.get(f"/api/runs/{rid}/columns/sim:step:{step}:ENSG00000000001")).content, dtype="<f4"
                )
                assert np.allclose(g0, -math.log1p(1e4), atol=1e-4)
                assert np.allclose(g1, math.log1p(1e4), atol=1e-4)
                cr = np.frombuffer((await api.get(f"/api/runs/{rid}/columns/cell_r:step:{step}")).content, dtype="<f4")
                assert cr.shape == (36,)

            g2_step1 = np.frombuffer(
                (await api.get(f"/api/runs/{rid}/columns/sim:step:1:ENSG00000000002")).content, dtype="<f4"
            )
            g2_step4 = np.frombuffer(
                (await api.get(f"/api/runs/{rid}/columns/sim:step:4:ENSG00000000002")).content, dtype="<f4"
            )
            g2_default = np.frombuffer(
                (await api.get(f"/api/runs/{rid}/columns/sim:ENSG00000000002")).content, dtype="<f4"
            )
            assert not np.allclose(g2_step1, g2_step4)
            assert np.allclose(g2_step4, g2_default)

            # Out-of-range steps return 404 for columns and 400 for CSV
            assert (await api.get(f"/api/runs/{rid}/columns/sim:step:0:ENSG00000000000")).status_code == 404
            assert (await api.get(f"/api/runs/{rid}/columns/sim:step:5:ENSG00000000000")).status_code == 404
            assert (await api.get(f"/api/runs/{rid}/table.csv?step=1")).status_code == 200
            assert (await api.get(f"/api/runs/{rid}/table.csv?step=5")).status_code == 400

            # Annotated h5ad download includes all intermediate step layers
            dl = await api.get(f"/api/runs/{rid}/download")
            assert dl.status_code == 200
            dl_path = tmp_path / "annotated.h5ad"
            dl_path.write_bytes(dl.content)
            ann = anndata.read_h5ad(dl_path)
            assert "singlomers_simulation" in ann.layers
            for step in range(1, 5):
                assert f"singlomers_simulation_step_{step}" in ann.layers
