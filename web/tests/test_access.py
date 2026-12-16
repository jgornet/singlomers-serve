"""Tests for AccessGuard: Host header check, simple cross-site POST refusal, and /live probe (T11)."""

from __future__ import annotations

from pathlib import Path

import httpx

from singlomers_web.app import create_app
from singlomers_web.settings import Settings


async def test_access_guard_host_preflight_and_csrf_rules(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "data", allowed_hosts=("localhost", "127.0.0.1", "app.example.com")))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)

        # 1. /live answers 200 with Host: localhost and sets no CORS headers
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            ok = await client.get("/live")
            assert ok.status_code == 200
            assert "access-control-allow-origin" not in ok.headers

            # 2. OPTIONS preflight refused with 403
            opt = await client.options("/api/runs")
            assert opt.status_code == 403

            # 3. Simple cross-site POST (form-urlencoded or text/plain, no custom header) refused with 403
            form = await client.post(
                "/api/runs", content="a=1", headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
            assert form.status_code == 403
            plain = await client.post("/api/runs/1/cancel", content="", headers={"Content-Type": "text/plain"})
            assert plain.status_code == 403

            # 4. State-changing request with X-Singlomers-Web: 1 passes guard (reaches route -> 404 unknown run)
            with_hdr = await client.post("/api/runs/999/cancel", headers={"X-Singlomers-Web": "1"})
            assert with_hdr.status_code == 404

        # 5. Wrong Host header refused with 421 (DNS rebinding guard)
        async with httpx.AsyncClient(transport=transport, base_url="http://evil.example.org") as evil:
            reb = await evil.get("/live")
            assert reb.status_code == 421
