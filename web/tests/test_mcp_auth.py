"""Tests for the calls of singlomers-mcp through require_user (designs/agent-mcp.org, T25)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from singlomers_web.app import create_app
from singlomers_web.settings import Settings
from tests.conftest import make_h5ad

TEST_SECRET = "s" * 40
MCP_KEY = "k" * 40
HOST = "singlomers.com"


def _settings(tmp_path: Path, mcp_key: str | None = MCP_KEY) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        allowed_hosts=(HOST, "localhost", "127.0.0.1"),
        public_url=f"https://{HOST}",
        session_secret=TEST_SECRET,
        github_client_id="github-cid",
        github_client_secret="github-csec",
        require_auth=True,
        mcp_key=mcp_key,
    )


def _client(app, peer: str = "127.0.0.1") -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, client=(peer, 40000))
    return httpx.AsyncClient(transport=transport, base_url=f"https://{HOST}")


def _headers(user_id: int | str, key: str = MCP_KEY, **extra: str) -> dict[str, str]:
    return {"X-Singlomers-Mcp-Key": key, "X-Singlomers-Mcp-User": str(user_id), **extra}


@pytest.fixture
async def app_and_users(tmp_path: Path):
    app = create_app(_settings(tmp_path))
    async with app.router.lifespan_context(app):
        store = app.state.store
        alice = store.upsert_user(
            provider="github", subject="1", login="alice", email="a@example.com", name="Alice", avatar_url=None
        )
        bob = store.upsert_user(
            provider="google", subject="2", login="bob", email="b@example.com", name="Bob", avatar_url=None
        )
        store.set_user_revoked(int(bob["id"]), True, "misuse")
        yield app, int(alice["id"]), int(bob["id"])


async def test_t25_loopback_key_and_user(app_and_users, tmp_path: Path) -> None:
    app, alice, bob = app_and_users
    async with _client(app) as api:
        assert (await api.get("/api/config")).status_code == 401  # no cookie and no key: as before
        assert (await api.get("/api/config", headers=_headers(alice))).status_code == 200

        # an upload as alice records alice
        h5ad = make_h5ad(tmp_path / "s.h5ad", cells=20, genes=6)
        put = await api.put(
            "/api/samples?name=s.h5ad",
            content=h5ad.read_bytes(),
            headers=_headers(alice, **{"Content-Type": "application/x-hdf5", "X-Singlomers-Web": "1"}),
        )
        assert put.status_code in (200, 201), put.text
        row = app.state.store.one("SELECT created_by_user_id FROM samples WHERE id = ?", put.json()["id"])
        assert row["created_by_user_id"] == alice

        wrong = await api.get("/api/config", headers=_headers(alice, key="x" * 40))
        assert wrong.status_code == 403 and "X-Singlomers-User" not in wrong.headers

        revoked = await api.get("/api/config", headers=_headers(bob))
        assert revoked.status_code == 403 and revoked.headers["X-Singlomers-User"] == "revoked"
        missing = await api.get("/api/config", headers=_headers(999))
        assert missing.status_code == 403 and missing.headers["X-Singlomers-User"] == "revoked"
        assert (await api.get("/api/config", headers=_headers("x"))).status_code == 403


async def test_t25_forwarded_for_from_loopback_fails_closed(app_and_users) -> None:
    """uvicorn.run keeps proxy_headers on and trusts 127.0.0.1: the peer becomes the address of the header."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    app, alice, _bob = app_and_users
    wrapped = ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1")
    transport = httpx.ASGITransport(app=wrapped, client=("127.0.0.1", 40000))
    async with httpx.AsyncClient(transport=transport, base_url=f"https://{HOST}") as api:
        assert (await api.get("/api/config", headers=_headers(alice))).status_code == 200
        forwarded = _headers(alice, **{"X-Forwarded-For": "203.0.113.9"})
        assert (await api.get("/api/config", headers=forwarded)).status_code == 403


async def test_t25_peer_that_is_not_loopback(app_and_users) -> None:
    app, alice, _bob = app_and_users
    async with _client(app, peer="10.20.0.5") as api:
        answer = await api.get("/api/config", headers=_headers(alice))
        assert answer.status_code == 403
        assert "MCP key" in answer.json()["error"]


async def test_t25_no_key_in_the_settings(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path, mcp_key=None))
    async with app.router.lifespan_context(app):
        user = app.state.store.upsert_user(
            provider="github", subject="1", login="alice", email=None, name="Alice", avatar_url=None
        )
        async with _client(app) as api:
            assert (await api.get("/api/config", headers=_headers(user["id"], key=""))).status_code == 403
            assert (await api.get("/api/config", headers=_headers(user["id"]))).status_code == 403


async def test_t25_grant_audit_row(app_and_users) -> None:
    app, alice, _bob = app_and_users
    async with _client(app) as api:
        body = {"client_name": "Claude Code", "scope": "read write"}
        hdr = {"X-Singlomers-Web": "1"}
        assert (await api.post("/api/auth/mcp-grant", json=body, headers=hdr)).status_code == 403
        answer = await api.post("/api/auth/mcp-grant", json=body, headers=_headers(alice, **hdr))
        assert answer.status_code == 200, answer.text
    rows = app.state.store.all("SELECT * FROM audit_events WHERE action = 'mcp_authorize'")
    assert [(r["user_id"], r["target"]) for r in rows] == [(alice, "Claude Code (read write)")]


def test_t25_short_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="MCP_KEY"):
        _settings(tmp_path, mcp_key="short").check()
