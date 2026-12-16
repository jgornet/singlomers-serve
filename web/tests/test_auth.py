"""Tests for Google and GitHub OAuth sign-in, session cookies, and malicious user revocation."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from singlomers_web.app import create_app
from singlomers_web.cli import _run_dataset_cli, _run_users_cli, build_settings
from singlomers_web.settings import Settings

TEST_SECRET = "s" * 40


def _pkce_s256(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")


class FakeOAuthTransport(httpx.AsyncBaseTransport):
    """Fake upstream transport simulating Google and GitHub OAuth token and user endpoints."""

    def __init__(self) -> None:
        self.expected_challenge: str | None = None
        self.google_user = {
            "sub": "google-sub-101",
            "email": "alice@example.com",
            "email_verified": True,
            "name": "Alice Smith",
            "picture": "https://example.com/alice.png",
        }
        self.github_user = {
            "id": 424242,
            "login": "bobdev",
            "name": "Bob Developer",
            "avatar_url": "https://avatars.example.com/bob.png",
        }
        self.github_emails = [
            {"email": "bob-secondary@example.com", "primary": False, "verified": True},
            {"email": "bob@example.com", "primary": True, "verified": True},
        ]

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://oauth2.googleapis.com/token":
            form = parse_qs(request.content.decode("utf-8"))
            verifier = form.get("code_verifier", [""])[0]
            if self.expected_challenge and _pkce_s256(verifier) != self.expected_challenge:
                return httpx.Response(400, json={"error": "invalid_grant"})
            if form.get("code") == ["bad-code"]:
                return httpx.Response(400, json={"error": "invalid_grant"})
            return httpx.Response(200, json={"access_token": "google-at-1", "token_type": "Bearer"})
        if url == "https://openidconnect.googleapis.com/v1/userinfo":
            assert request.headers.get("authorization") == "Bearer google-at-1"
            return httpx.Response(200, json=self.google_user)
        if url == "https://github.com/login/oauth/access_token":
            form = parse_qs(request.content.decode("utf-8"))
            verifier = form.get("code_verifier", [""])[0]
            if self.expected_challenge and _pkce_s256(verifier) != self.expected_challenge:
                return httpx.Response(400, json={"error": "bad_verification_code"})
            return httpx.Response(200, json={"access_token": "gh-at-1", "token_type": "bearer"})
        if url == "https://api.github.com/user":
            assert request.headers.get("authorization") == "Bearer gh-at-1"
            return httpx.Response(200, json=self.github_user)
        if url == "https://api.github.com/user/emails":
            assert request.headers.get("authorization") == "Bearer gh-at-1"
            return httpx.Response(200, json=self.github_emails)
        if url.endswith("/v1/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(404, json={"error": f"unhandled {url}"})


def test_oauth_settings_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET"):
        Settings(data_dir=tmp_path, google_client_id="gid", session_secret=TEST_SECRET).check()
    with pytest.raises(ValueError, match="GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET"):
        Settings(data_dir=tmp_path, github_client_secret="ghsec", session_secret=TEST_SECRET).check()
    with pytest.raises(ValueError, match="configure Google and/or GitHub OAuth"):
        Settings(data_dir=tmp_path, require_auth=True, session_secret=TEST_SECRET).check()
    with pytest.raises(ValueError, match="SESSION_SECRET must be at least 32"):
        Settings(
            data_dir=tmp_path,
            google_client_id="gid",
            google_client_secret="gsec",
            session_secret="too-short",
        ).check()
    with pytest.raises(ValueError, match="--public-url must use HTTPS"):
        Settings(
            data_dir=tmp_path,
            google_client_id="gid",
            google_client_secret="gsec",
            session_secret=TEST_SECRET,
            public_url="http://singlomers.com",
        ).check()

    parsed = build_settings(
        ["--data-dir", str(tmp_path), "--require-auth", "--public-url", "https://singlomers.com"],
        env={
            "SESSION_SECRET": TEST_SECRET,
            "GOOGLE_CLIENT_ID": "gid",
            "GOOGLE_CLIENT_SECRET": "gsec",
            "GITHUB_CLIENT_ID": "ghid",
            "GITHUB_CLIENT_SECRET": "ghsec",
            "ADMIN_EMAILS": "Alice@Example.com, ops@cedana.ai ",
            "ADMIN_GITHUB_LOGINS": "JGornet",
        },
    )
    assert parsed.auth_enabled is True
    assert parsed.oauth_providers == ("google", "github")
    assert parsed.admin_emails == ("alice@example.com", "ops@cedana.ai")
    assert parsed.admin_github_logins == ("jgornet",)


async def test_google_and_github_oauth_and_revocation(tmp_path: Path) -> None:
    fake_oauth = FakeOAuthTransport()
    settings = Settings(
        data_dir=tmp_path / "data",
        allowed_hosts=("singlomers.com", "localhost", "127.0.0.1"),
        public_url="https://singlomers.com",
        session_secret=TEST_SECRET,
        google_client_id="google-cid",
        google_client_secret="google-csec",
        github_client_id="github-cid",
        github_client_secret="github-csec",
        admin_emails=("alice@example.com",),
        require_auth=True,
    )
    app = create_app(settings, transport=fake_oauth)
    async with app.router.lifespan_context(app):
        asgi = httpx.ASGITransport(app=app)

        # 1. Unauthenticated /api/config returns 401, while /live and /api/auth/me succeed.
        async with httpx.AsyncClient(transport=asgi, base_url="https://singlomers.com") as anon:
            live = await anon.get("/live")
            assert live.status_code == 200
            me = await anon.get("/api/auth/me")
            assert me.status_code == 200
            assert me.json() == {
                "auth_enabled": True,
                "authenticated": False,
                "providers": ["google", "github"],
                "user": None,
                "error": None,
            }
            denied = await anon.get("/api/config")
            assert denied.status_code == 401
            assert denied.json() == {"error": "authentication required"}

        # 2. Alice signs in with Google (admin via admin_emails).
        async with httpx.AsyncClient(transport=asgi, base_url="https://singlomers.com") as alice:
            start = await alice.get("/auth/google?return_to=/")
            assert start.status_code == 302
            loc = urlsplit(start.headers["location"])
            assert f"{loc.scheme}://{loc.netloc}{loc.path}" == "https://accounts.google.com/o/oauth2/v2/auth"
            q = parse_qs(loc.query)
            assert q["redirect_uri"] == ["https://singlomers.com/auth/google/callback"]
            assert q["code_challenge_method"] == ["S256"]
            fake_oauth.expected_challenge = q["code_challenge"][0]

            cb = await alice.get("/auth/google/callback", params={"code": "ok-code", "state": q["state"][0]})
            assert cb.status_code == 302
            assert cb.headers["location"] == "/"
            assert "__Host-singlomers_session" in alice.cookies

            me = (await alice.get("/api/auth/me")).json()
            assert me["authenticated"] is True
            assert me["user"]["provider"] == "google"
            assert me["user"]["email"] == "alice@example.com"
            assert me["user"]["is_admin"] is True

            cfg = await alice.get("/api/config")
            assert cfg.status_code == 200

            # 3. Bob signs in with GitHub (normal user, non-admin).
            async with httpx.AsyncClient(transport=asgi, base_url="https://singlomers.com") as bob:
                gh_start = await bob.get("/auth/github")
                assert gh_start.status_code == 302
                gh_q = parse_qs(urlsplit(gh_start.headers["location"]).query)
                fake_oauth.expected_challenge = gh_q["code_challenge"][0]

                gh_cb = await bob.get("/auth/github/callback", params={"code": "gh-code", "state": gh_q["state"][0]})
                assert gh_cb.status_code == 302
                bob_me = (await bob.get("/api/auth/me")).json()
                assert bob_me["authenticated"] is True
                assert bob_me["user"]["provider"] == "github"
                assert bob_me["user"]["login"] == "bobdev"
                assert bob_me["user"]["email"] == "bob@example.com"
                assert bob_me["user"]["is_admin"] is False
                bob_id = bob_me["user"]["id"]

                # Non-admin cannot view or revoke users.
                assert (await bob.get("/api/users")).status_code == 403
                assert (
                    await bob.post(f"/api/users/{bob_id}/revoke", headers={"X-Singlomers-Web": "1"})
                ).status_code == 403

                # 4. Admin lists users, cannot revoke self, and revokes Bob with a reason.
                users_list = (await alice.get("/api/users")).json()["users"]
                assert len(users_list) == 2
                self_rev = await alice.post(
                    f"/api/users/{me['user']['id']}/revoke",
                    headers={"X-Singlomers-Web": "1"},
                )
                assert self_rev.status_code == 400

                rev = await alice.post(
                    f"/api/users/{bob_id}/revoke",
                    json={"reason": "malicious activity"},
                    headers={"X-Singlomers-Web": "1"},
                )
                assert rev.status_code == 200
                assert rev.json()["revoked"] is True
                assert rev.json()["revoked_reason"] == "malicious activity"
                assert rev.json()["active_sessions"] == 0

                # 5. Bob's existing session was deleted on revoke and is rejected immediately on the next API call.
                after_rev = await bob.get("/api/config")
                assert after_rev.status_code == 401

                # 6. If Bob tries signing in via Google using the SAME verified email (bob@example.com),
                # revocation carries across OAuth providers!
                fake_oauth.google_user = {
                    "sub": "bob-google-sub-999",
                    "email": "bob@example.com",
                    "email_verified": True,
                    "name": "Bob Alt",
                }
                evade_start = await bob.get("/auth/google")
                evade_q = parse_qs(urlsplit(evade_start.headers["location"]).query)
                fake_oauth.expected_challenge = evade_q["code_challenge"][0]
                evade_cb = await bob.get(
                    "/auth/google/callback",
                    params={"code": "evade-code", "state": evade_q["state"][0]},
                )
                assert evade_cb.status_code == 302
                assert evade_cb.headers["location"] == "/?auth_error=revoked"
                assert (await bob.get("/api/config")).status_code == 401

                # 7. Admin unrevokes Bob; Bob can sign in again, then sign out.
                unrev = await alice.post(
                    f"/api/users/{bob_id}/unrevoke",
                    headers={"X-Singlomers-Web": "1"},
                )
                assert unrev.status_code == 200
                assert unrev.json()["revoked"] is False

                retry_start = await bob.get("/auth/github")
                retry_q = parse_qs(urlsplit(retry_start.headers["location"]).query)
                fake_oauth.expected_challenge = retry_q["code_challenge"][0]
                retry_cb = await bob.get(
                    "/auth/github/callback",
                    params={"code": "gh-code-2", "state": retry_q["state"][0]},
                )
                assert retry_cb.status_code == 302
                assert retry_cb.headers["location"] == "/"
                assert (await bob.get("/api/config")).status_code == 200

                out = await bob.post("/api/auth/logout", headers={"X-Singlomers-Web": "1"})
                assert out.status_code == 200
                assert (await bob.get("/api/config")).status_code == 401


async def test_oauth_callback_rejects_bad_state_and_unverified_google_email(tmp_path: Path) -> None:
    fake_oauth = FakeOAuthTransport()
    fake_oauth.google_user["email_verified"] = False
    settings = Settings(
        data_dir=tmp_path / "data",
        allowed_hosts=("localhost",),
        session_secret=TEST_SECRET,
        google_client_id="gid",
        google_client_secret="gsec",
    )
    app = create_app(settings, transport=fake_oauth)
    async with app.router.lifespan_context(app):
        asgi = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=asgi, base_url="http://localhost") as client:
            # Wrong state rejected
            await client.get("/auth/google?return_to=//evil.example.org")
            bad = await client.get("/auth/google/callback", params={"code": "c", "state": "wrong"})
            assert bad.status_code == 302
            assert bad.headers["location"] == "/?auth_error=expired"

            # Unverified Google email rejected
            start2 = await client.get("/auth/google")
            q2 = parse_qs(urlsplit(start2.headers["location"]).query)
            fake_oauth.expected_challenge = q2["code_challenge"][0]
            unv = await client.get("/auth/google/callback", params={"code": "c", "state": q2["state"][0]})
            assert unv.status_code == 302
            assert unv.headers["location"] == "/?auth_error=unverified_email"
            assert (await client.get("/api/config")).status_code == 401


def test_users_and_dataset_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    from singlomers_web.store import Store

    st = Store(data / "web.db")
    u = st.upsert_user(
        provider="github",
        subject="777",
        login="spammer",
        email="spam@example.com",
        name="Spammer",
        avatar_url=None,
    )
    st.close()

    assert _run_users_cli(["list", "--data-dir", str(data)], {}) == 0
    assert "github:spammer" in capsys.readouterr().out

    assert _run_users_cli(["revoke", "spammer", "--reason", "abuse", "--data-dir", str(data)], {}) == 0
    st2 = Store(data / "web.db")
    assert st2.one("SELECT revoked, revoked_reason FROM users WHERE id = ?", u["id"]) == {
        "revoked": 1,
        "revoked_reason": "abuse",
    }
    st2.close()

    assert _run_users_cli(["unrevoke", "spam@example.com", "--data-dir", str(data)], {}) == 0
    assert _run_users_cli(["admin", "github:spammer", "--data-dir", str(data)], {}) == 0
    st3 = Store(data / "web.db")
    assert st3.one("SELECT revoked, is_admin FROM users WHERE id = ?", u["id"]) == {"revoked": 0, "is_admin": 1}
    st3.close()

    assert (
        _run_dataset_cli(
            [
                "register",
                "--id",
                "als-v1",
                "--s3-uri",
                "s3://singlomers-gke/datasets/als-v1",
                "--has-manifest",
                "--ready",
                "--data-dir",
                str(data),
            ],
            {},
        )
        == 0
    )
    st4 = Store(data / "web.db")
    ds = st4.get_dataset("als-v1")
    assert ds is not None and ds["state"] == "ready" and ds["has_manifest"] == 1
    st4.close()
