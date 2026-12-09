"""Tests for settings, CLI parsing, secret transport rules, and /live (T24)."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from singlomers_web.app import create_app
from singlomers_web.cli import build_settings, main
from singlomers_web.settings import Settings, key_may_go_to


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://gateway.example.com", True),
        ("http://127.0.0.1:30400", True),
        ("http://localhost:8090", True),
        ("http://[::1]:30400", True),
        ("http://switchyard.cedana-inference.svc:4000", True),
        ("http://tokenfactory.cedana-inference.svc.cluster.local:8090", True),
        ("http://example.com", False),
        ("http://10.0.0.5:30400", False),
    ],
)
def test_key_may_go_to(url: str, expected: bool) -> None:
    assert key_may_go_to(url) is expected


def test_key_refused_over_plain_http(tmp_path: Path) -> None:
    s = Settings(data_dir=tmp_path, switchyard_url="http://example.com", key="secret")
    with pytest.raises(ValueError, match="INFERENCE_KEY"):
        s.check()


def test_spoke_token_refused_over_plain_http(tmp_path: Path) -> None:
    s = Settings(data_dir=tmp_path, spoke_url="http://example.com", spoke_token="tok")
    with pytest.raises(ValueError, match="spoke token"):
        s.check()


def test_spoke_token_file_refused_over_plain_http(tmp_path: Path) -> None:
    token_file = tmp_path / "token"
    token_file.write_text("file-tok\n")
    s = Settings(data_dir=tmp_path, spoke_url="http://example.com", spoke_token_file=token_file)
    with pytest.raises(ValueError, match="spoke token"):
        s.check()


def test_key_allowed_for_https_local_svc_and_insecure_override(tmp_path: Path) -> None:
    for url in (
        "https://gateway.example.com",
        "http://127.0.0.1:30400",
        "http://switchyard.cedana-inference.svc:4000",
    ):
        Settings(data_dir=tmp_path, switchyard_url=url, key="secret").check()
        Settings(data_dir=tmp_path, spoke_url=url, spoke_token="tok").check()
    Settings(data_dir=tmp_path, switchyard_url="http://example.com", key="secret", insecure_key=True).check()


def test_cli_starts_without_key_and_rejects_bad_endpoint(tmp_path: Path) -> None:
    settings = build_settings(["--data-dir", str(tmp_path), "--port", "8089"], env={})
    assert settings.key is None
    assert settings.port == 8089
    with pytest.raises(SystemExit):
        build_settings(
            ["--data-dir", str(tmp_path), "--switchyard-url", "http://example.com"], env={"INFERENCE_KEY": "k"}
        )
    with pytest.raises(SystemExit):
        build_settings(["--endpoint", "bad/name=http://127.0.0.1:8000"], env={})


def test_main_sets_numba_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, object] = {}
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setattr(
        "singlomers_web.cli.uvicorn.run",
        lambda app, **kwargs: called.update({"app": app, **kwargs}),
    )
    main(["--data-dir", str(tmp_path), "--port", "8089"])
    assert os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "cache" / "numba")
    assert called["workers"] == 1
    assert called["port"] == 8089


async def test_live_and_data_dir_setup(tmp_path: Path) -> None:
    data = tmp_path / "data"
    (data / "tmp").mkdir(parents=True)
    stale = data / "tmp" / "leftover.bin"
    stale.write_bytes(b"123")
    app = create_app(Settings(data_dir=data))
    async with app.router.lifespan_context(app):
        assert not stale.exists()
        assert (data.stat().st_mode & 0o777) == 0o700
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            resp = await client.get("/live")
            assert resp.status_code == 200
            assert resp.json() == {"status": "live"}
