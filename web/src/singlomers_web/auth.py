"""Google and GitHub OAuth 2.0 sign-in, session cookies, and user revocation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from urllib.parse import urlencode, urlsplit

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response

from singlomers_web.settings import LOCAL_HOSTS, Settings
from singlomers_web.store import Store

SESSION_TTL_SECONDS = 7 * 86400
FLOW_TTL_SECONDS = 600

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

GITHUB_AUTH_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_USER_URL = "https://api.github.com/user"
GITHUB_EMAILS_URL = "https://api.github.com/user/emails"

MCP_KEY_HEADER = "x-singlomers-mcp-key"
MCP_USER_HEADER = "x-singlomers-mcp-user"
LOOPBACK_PEERS = ("127.0.0.1", "::1")

oauth_router = APIRouter()
api_auth_router = APIRouter()
api_users_router = APIRouter()


class AuthError(Exception):
    """Raised when an /api/* request lacks a valid, non-revoked user."""

    def __init__(self, status: int, message: str, *, clear_cookie: bool = False, revoked: bool = False):
        super().__init__(message)
        self.status = status
        self.message = message
        self.clear_cookie = clear_cookie
        self.revoked = revoked  # singlomers-mcp deletes the grants of the user when it sees this


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def _mac(secret: str, domain: str, payload: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), f"{domain}|{payload}".encode("utf-8"), hashlib.sha256).digest()
    return _b64url_encode(digest)


def session_token_hash(secret: str, token: str) -> str:
    return hmac.new(secret.encode("utf-8"), f"session|{token}".encode("utf-8"), hashlib.sha256).hexdigest()


def seal_flow(secret: str, data: dict[str, object]) -> str:
    body = _b64url_encode(json.dumps(data, separators=(",", ":")).encode("utf-8"))
    return f"{body}.{_mac(secret, 'oauth_flow', body)}"


def unseal_flow(secret: str, raw: str) -> dict[str, object] | None:
    body, sep, sig = raw.partition(".")
    if not sep or not body or not sig:
        return None
    expected = _mac(secret, "oauth_flow", body)
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        parsed = json.loads(_b64url_decode(body).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def safe_return_to(target: str | None) -> str:
    if not target or not target.startswith("/") or target.startswith("//"):
        return "/"
    if any(ch in target for ch in ("\\", "\r", "\n", "\x00")):
        return "/"
    return target


def is_secure_request(request: Request, settings: Settings) -> bool:
    if settings.public_url:
        return urlsplit(settings.public_url).scheme == "https"
    if request.url.scheme == "https":
        return True
    host = (request.headers.get("host") or "").split(":", 1)[0].strip("[]").lower()
    forwarded = (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
    return forwarded == "https" and host not in LOCAL_HOSTS


def session_cookie_name(secure: bool) -> str:
    return "__Host-singlomers_session" if secure else "singlomers_session"


def flow_cookie_name(secure: bool) -> str:
    return "__Host-singlomers_oauth" if secure else "singlomers_oauth"


def set_cookie(response: Response, name: str, value: str, *, max_age: int, secure: bool) -> None:
    response.set_cookie(
        key=name,
        value=value,
        max_age=max_age,
        path="/",
        secure=secure,
        httponly=True,
        samesite="lax",
    )


def clear_cookie(response: Response, name: str, *, secure: bool) -> None:
    response.set_cookie(
        key=name,
        value="",
        max_age=0,
        path="/",
        secure=secure,
        httponly=True,
        samesite="lax",
    )


def public_base_url(request: Request, settings: Settings) -> str:
    if settings.public_url:
        return settings.public_url.rstrip("/")
    scheme = "https" if is_secure_request(request, settings) else "http"
    host = request.headers.get("host") or f"{settings.host}:{settings.port}"
    return f"{scheme}://{host}"


def user_is_admin(user: dict, settings: Settings) -> bool:
    if user.get("is_admin"):
        return True
    email = (user.get("email") or "").strip().lower()
    if email and email in settings.admin_emails:
        return True
    if user.get("provider") == "github":
        login = (user.get("login") or "").strip().lower()
        if login and login in settings.admin_github_logins:
            return True
    return False


def user_is_revoked(user: dict, settings: Settings) -> tuple[bool, str | None]:
    if user.get("revoked"):
        return True, user.get("revoked_reason") or "Your access to singlomers.com has been revoked."
    if settings.revoked_users:
        provider = (user.get("provider") or "").lower()
        subject = str(user.get("subject") or "").lower()
        login = (user.get("login") or "").lower()
        email = (user.get("email") or "").lower()
        candidates = {
            c
            for c in (
                email,
                login,
                f"{provider}:{login}" if login else "",
                f"{provider}:{subject}" if subject else "",
            )
            if c
        }
        if candidates & set(settings.revoked_users):
            return True, "Your access to singlomers.com has been revoked."
    return False, None


def format_public_user(user: dict, settings: Settings) -> dict:
    return {
        "id": int(user["id"]),
        "provider": user["provider"],
        "login": user["login"],
        "email": user["email"],
        "name": user["name"],
        "avatar_url": user["avatar_url"],
        "is_admin": user_is_admin(user, settings),
    }


def format_admin_user(user: dict, settings: Settings) -> dict:
    revoked, reason = user_is_revoked(user, settings)
    return {
        "id": int(user["id"]),
        "provider": user["provider"],
        "subject": user["subject"],
        "login": user["login"],
        "email": user["email"],
        "name": user["name"],
        "avatar_url": user["avatar_url"],
        "is_admin": user_is_admin(user, settings),
        "revoked": revoked,
        "revoked_reason": reason if revoked else None,
        "revoked_at": user.get("revoked_at"),
        "created_at": user["created_at"],
        "last_seen_at": user["last_seen_at"],
        "samples_count": int(user.get("samples_count") or 0),
        "runs_count": int(user.get("runs_count") or 0),
        "training_jobs_count": int(user.get("training_jobs_count") or 0),
        "active_sessions": int(user.get("active_sessions") or 0),
        "last_action": user.get("last_action"),
    }


def _resolve_session(request: Request) -> tuple[dict | None, str | None, bool]:
    """Return (user_row, error_message, should_clear_cookie)."""
    settings: Settings = request.app.state.settings
    store: Store = request.app.state.store
    if not settings.auth_enabled or not settings.session_secret:
        return None, None, False
    secure = is_secure_request(request, settings)
    raw_token = request.cookies.get(session_cookie_name(secure))
    if not raw_token:
        return None, None, False
    token_hash = session_token_hash(settings.session_secret, raw_token)
    user = store.get_session_user(token_hash)
    if user is None:
        return None, None, True
    revoked, reason = user_is_revoked(user, settings)
    if revoked:
        store.delete_session(token_hash)
        return None, reason or "Your access to singlomers.com has been revoked.", True
    return user, None, False


def _resolve_mcp_user(request: Request) -> dict | None:
    """The user of a call of singlomers-mcp (designs/agent-mcp.org). None when the request has no key header."""
    settings: Settings = request.app.state.settings
    key = request.headers.get(MCP_KEY_HEADER)
    if key is None:
        return None
    # scope["client"] is the TCP peer. uvicorn changes it from X-Forwarded-For only for a loopback peer,
    # so a loopback caller that sends that header fails this check, and a caller from outside cannot pass it.
    peer = (request.scope.get("client") or ("", 0))[0]
    if not settings.mcp_key or peer not in LOOPBACK_PEERS or not hmac.compare_digest(key, settings.mcp_key):
        raise AuthError(403, "the MCP key header is not accepted")
    raw_id = request.headers.get(MCP_USER_HEADER, "")
    user = request.app.state.store.get_user(int(raw_id)) if raw_id.isdigit() else None
    if user is None:
        raise AuthError(403, "the user of this agent does not exist", revoked=True)
    revoked, reason = user_is_revoked(user, settings)
    if revoked:
        raise AuthError(403, reason or "Your access to singlomers.com has been revoked.", revoked=True)
    return user


async def require_user(request: Request) -> dict | None:
    """FastAPI dependency: a session cookie that is not revoked, or a call of singlomers-mcp for such a user."""
    settings: Settings = request.app.state.settings
    if not settings.auth_enabled:
        request.state.user = None
        return None
    mcp_user = _resolve_mcp_user(request)
    if mcp_user is not None:
        request.state.user = mcp_user
        return mcp_user
    user, revoked_reason, should_clear = _resolve_session(request)
    if revoked_reason:
        raise AuthError(403, revoked_reason, clear_cookie=should_clear)
    if user is None:
        raise AuthError(401, "authentication required", clear_cookie=should_clear)
    request.state.user = user
    return user


def _require_admin(request: Request) -> dict:
    settings: Settings = request.app.state.settings
    user = getattr(request.state, "user", None)
    if user is None or not user_is_admin(user, settings):
        raise AuthError(403, "administrator access required")
    return user


def _pkce_challenge(verifier: str) -> str:
    return _b64url_encode(hashlib.sha256(verifier.encode("ascii")).digest())


@oauth_router.get("/{provider}")
async def oauth_start(provider: str, request: Request, return_to: str = "/"):
    settings: Settings = request.app.state.settings
    if provider not in ("google", "github") or provider not in settings.oauth_providers or not settings.session_secret:
        return JSONResponse({"error": f"OAuth provider {provider!r} is not configured"}, status_code=404)
    secure = is_secure_request(request, settings)
    state = secrets.token_urlsafe(24)
    verifier = secrets.token_urlsafe(48)
    redirect_uri = f"{public_base_url(request, settings)}/auth/{provider}/callback"
    flow_value = seal_flow(
        settings.session_secret,
        {
            "p": provider,
            "s": state,
            "v": verifier,
            "r": safe_return_to(return_to),
            "e": int(time.time()) + FLOW_TTL_SECONDS,
        },
    )
    if provider == "google":
        assert settings.google_client_id is not None
        params = {
            "client_id": settings.google_client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "code_challenge": _pkce_challenge(verifier),
            "code_challenge_method": "S256",
            "prompt": "select_account",
        }
        auth_url = f"{GOOGLE_AUTH_URL}?{urlencode(params)}"
    else:
        assert settings.github_client_id is not None
        params = {
            "client_id": settings.github_client_id,
            "redirect_uri": redirect_uri,
            "scope": "read:user user:email",
            "state": state,
            "code_challenge": _pkce_challenge(verifier),
            "code_challenge_method": "S256",
        }
        auth_url = f"{GITHUB_AUTH_URL}?{urlencode(params)}"
    response = RedirectResponse(auth_url, status_code=302)
    set_cookie(response, flow_cookie_name(secure), flow_value, max_age=FLOW_TTL_SECONDS, secure=secure)
    return response


async def _exchange_google(
    http: httpx.AsyncClient, settings: Settings, code: str, verifier: str, redirect_uri: str
) -> dict[str, str | None]:
    assert settings.google_client_id and settings.google_client_secret
    tok_resp = await http.post(
        GOOGLE_TOKEN_URL,
        data={
            "code": code,
            "client_id": settings.google_client_id,
            "client_secret": settings.google_client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": verifier,
        },
        timeout=15.0,
    )
    if tok_resp.status_code != 200:
        raise ValueError("token_exchange_failed")
    access_token = tok_resp.json().get("access_token")
    if not access_token or not isinstance(access_token, str):
        raise ValueError("token_exchange_failed")
    info_resp = await http.get(
        GOOGLE_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=15.0,
    )
    if info_resp.status_code != 200:
        raise ValueError("userinfo_failed")
    info = info_resp.json()
    sub = str(info.get("sub") or "").strip()
    email = str(info.get("email") or "").strip().lower()
    if not sub or not email or info.get("email_verified") is not True:
        raise PermissionError("unverified_email")
    name = str(info.get("name") or email).strip() or email
    picture = str(info.get("picture") or "").strip() or None
    return {
        "provider": "google",
        "subject": sub,
        "login": email,
        "email": email,
        "name": name,
        "avatar_url": picture,
    }


async def _exchange_github(
    http: httpx.AsyncClient, settings: Settings, code: str, verifier: str, redirect_uri: str
) -> dict[str, str | None]:
    assert settings.github_client_id and settings.github_client_secret
    tok_resp = await http.post(
        GITHUB_TOKEN_URL,
        headers={"Accept": "application/json"},
        data={
            "code": code,
            "client_id": settings.github_client_id,
            "client_secret": settings.github_client_secret,
            "redirect_uri": redirect_uri,
            "code_verifier": verifier,
        },
        timeout=15.0,
    )
    if tok_resp.status_code != 200:
        raise ValueError("token_exchange_failed")
    access_token = tok_resp.json().get("access_token")
    if not access_token or not isinstance(access_token, str):
        raise ValueError("token_exchange_failed")
    gh_headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/vnd.github+json",
    }
    user_resp = await http.get(GITHUB_USER_URL, headers=gh_headers, timeout=15.0)
    if user_resp.status_code != 200:
        raise ValueError("userinfo_failed")
    profile = user_resp.json()
    gh_id = profile.get("id")
    login = str(profile.get("login") or "").strip()
    if gh_id is None or not login:
        raise ValueError("userinfo_failed")
    email: str | None = None
    emails_resp = await http.get(GITHUB_EMAILS_URL, headers=gh_headers, timeout=15.0)
    if emails_resp.status_code == 200 and isinstance(emails_resp.json(), list):
        verified = [
            e for e in emails_resp.json() if isinstance(e, dict) and e.get("verified") is True and e.get("email")
        ]
        primary = next((e for e in verified if e.get("primary") is True), None)
        chosen = primary or (verified[0] if verified else None)
        if chosen:
            email = str(chosen["email"]).strip().lower() or None
    name = str(profile.get("name") or login).strip() or login
    avatar = str(profile.get("avatar_url") or "").strip() or None
    return {
        "provider": "github",
        "subject": str(gh_id),
        "login": login,
        "email": email,
        "name": name,
        "avatar_url": avatar,
    }


def _error_redirect(code: str, *, secure: bool) -> RedirectResponse:
    resp = RedirectResponse(f"/?{urlencode({'auth_error': code})}", status_code=302)
    clear_cookie(resp, flow_cookie_name(secure), secure=secure)
    return resp


@oauth_router.get("/{provider}/callback")
async def oauth_callback(
    provider: str,
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    settings: Settings = request.app.state.settings
    store: Store = request.app.state.store
    http: httpx.AsyncClient = request.app.state.http
    if provider not in ("google", "github") or provider not in settings.oauth_providers or not settings.session_secret:
        return JSONResponse({"error": f"OAuth provider {provider!r} is not configured"}, status_code=404)
    secure = is_secure_request(request, settings)
    if error:
        return _error_redirect("cancelled", secure=secure)
    raw_flow = request.cookies.get(flow_cookie_name(secure))
    flow = unseal_flow(settings.session_secret, raw_flow) if raw_flow else None
    if (
        not flow
        or flow.get("p") != provider
        or not isinstance(flow.get("e"), int)
        or int(flow["e"]) < int(time.time())
        or not state
        or not isinstance(flow.get("s"), str)
        or not hmac.compare_digest(str(flow["s"]), state)
        or not code
    ):
        return _error_redirect("expired", secure=secure)
    redirect_uri = f"{public_base_url(request, settings)}/auth/{provider}/callback"
    verifier = str(flow.get("v") or "")
    try:
        if provider == "google":
            ident = await _exchange_google(http, settings, code, verifier, redirect_uri)
        else:
            ident = await _exchange_github(http, settings, code, verifier, redirect_uri)
    except PermissionError:
        return _error_redirect("unverified_email", secure=secure)
    except (ValueError, httpx.HTTPError):
        return _error_redirect("provider_error", secure=secure)

    configured_admin = bool(
        (ident["email"] and ident["email"].lower() in settings.admin_emails)
        or (provider == "github" and ident["login"] and ident["login"].lower() in settings.admin_github_logins)
    )
    user = store.upsert_user(
        provider=str(ident["provider"]),
        subject=str(ident["subject"]),
        login=str(ident["login"]),
        email=ident["email"],
        name=str(ident["name"]),
        avatar_url=ident["avatar_url"],
        is_admin=configured_admin,
    )
    revoked, _reason = user_is_revoked(user, settings)
    if revoked:
        resp = _error_redirect("revoked", secure=secure)
        clear_cookie(resp, session_cookie_name(secure), secure=secure)
        return resp

    raw_session = f"sm_s_{secrets.token_urlsafe(32)}"
    token_hash = session_token_hash(settings.session_secret, raw_session)
    store.create_session(token_hash, int(user["id"]), SESSION_TTL_SECONDS)
    store.record_action(int(user["id"]), "sign_in", provider)

    target = safe_return_to(str(flow.get("r") or "/"))
    resp = RedirectResponse(target, status_code=302)
    clear_cookie(resp, flow_cookie_name(secure), secure=secure)
    set_cookie(resp, session_cookie_name(secure), raw_session, max_age=SESSION_TTL_SECONDS, secure=secure)
    return resp


@api_auth_router.get("/me")
async def auth_me(request: Request):
    settings: Settings = request.app.state.settings
    if not settings.auth_enabled:
        return {
            "auth_enabled": False,
            "authenticated": True,
            "providers": [],
            "user": None,
            "error": None,
        }
    user, error, should_clear = _resolve_session(request)
    body = {
        "auth_enabled": True,
        "authenticated": user is not None,
        "providers": list(settings.oauth_providers),
        "user": format_public_user(user, settings) if user is not None else None,
        "error": error,
    }
    resp = JSONResponse(body)
    if should_clear:
        clear_cookie(
            resp, session_cookie_name(is_secure_request(request, settings)), secure=is_secure_request(request, settings)
        )
    return resp


@api_auth_router.post("/logout")
async def auth_logout(request: Request):
    settings: Settings = request.app.state.settings
    store: Store = request.app.state.store
    secure = is_secure_request(request, settings)
    if settings.session_secret:
        raw_token = request.cookies.get(session_cookie_name(secure))
        if raw_token:
            store.delete_session(session_token_hash(settings.session_secret, raw_token))
    resp = JSONResponse({"ok": True})
    clear_cookie(resp, session_cookie_name(secure), secure=secure)
    return resp


@api_users_router.get("/users")
async def list_users_api(request: Request):
    _require_admin(request)
    settings: Settings = request.app.state.settings
    store: Store = request.app.state.store
    return {"users": [format_admin_user(u, settings) for u in store.list_users()]}


@api_users_router.post("/users/{user_id}/revoke")
async def revoke_user_api(user_id: int, request: Request):
    admin = _require_admin(request)
    settings: Settings = request.app.state.settings
    store: Store = request.app.state.store
    if int(admin["id"]) == user_id:
        return JSONResponse({"error": "you cannot revoke your own account"}, status_code=400)
    reason: str | None = None
    raw = await request.body()
    if raw:
        try:
            body = json.loads(raw)
            if isinstance(body, dict) and body.get("reason") is not None:
                reason = str(body["reason"])[:200]
        except ValueError:
            return JSONResponse({"error": "the body must be JSON"}, status_code=400)
    target = store.one("SELECT * FROM users WHERE id = ?", user_id)
    if target is None:
        return JSONResponse({"error": f"unknown user {user_id}"}, status_code=404)
    if user_is_admin(target, settings):
        return JSONResponse({"error": "an administrator account cannot be revoked from the UI"}, status_code=400)
    updated = store.set_user_revoked(user_id, True, reason)
    assert updated is not None
    store.record_action(int(admin["id"]), "revoke_user", f"{updated['provider']}:{updated['login']}")
    full = next((u for u in store.list_users() if int(u["id"]) == user_id), updated)
    return format_admin_user(full, settings)


@api_users_router.post("/users/{user_id}/unrevoke")
async def unrevoke_user_api(user_id: int, request: Request):
    admin = _require_admin(request)
    settings: Settings = request.app.state.settings
    store: Store = request.app.state.store
    updated = store.set_user_revoked(user_id, False)
    if updated is None:
        return JSONResponse({"error": f"unknown user {user_id}"}, status_code=404)
    store.record_action(int(admin["id"]), "unrevoke_user", f"{updated['provider']}:{updated['login']}")
    full = next((u for u in store.list_users() if int(u["id"]) == user_id), updated)
    return format_admin_user(full, settings)


@api_auth_router.post("/mcp-grant")
async def record_mcp_grant(request: Request):
    """singlomers-mcp calls this after a consent. It writes the audit row of the grant."""
    user = _resolve_mcp_user(request)
    if user is None:
        raise AuthError(403, "only singlomers-mcp calls this route")
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return JSONResponse({"error": "the body is a JSON object"}, status_code=400)
    target = f"{str(body.get('client_name') or 'client')[:80]} ({str(body.get('scope') or '')[:40]})"
    request.app.state.store.record_action(int(user["id"]), "mcp_authorize", target)
    return {"recorded": True}
