# singlomers-web

Web application that sends tissue samples to `singlomers` models on the Token Factory, stores each request as a run, derives views, and serves downloads.

## Development

```bash
cd web
uv sync
```

Run tests:

```bash
cd web && uv run pytest -q
```

Lint and format check:

```bash
cd web && uv run ruff check . && uv run ruff format --check .
```

Start the backend locally (start only 1 process per `--data-dir`):

```bash
cd web && uv run singlomers-web --data-dir /tmp/sw --port 8089
```

Check liveness:

```bash
curl -s http://127.0.0.1:8089/live
```

## Google and GitHub OAuth and user revocation

In production (`--require-auth` / `AUTH_REQUIRED=true`), `singlomers-web` authenticates users via Google OAuth 2.0 (`<PUBLIC_URL>/auth/google/callback`) and GitHub OAuth (`<PUBLIC_URL>/auth/github/callback`) using `SESSION_SECRET`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GITHUB_CLIENT_ID`, and `GITHUB_CLIENT_SECRET`.

Administrators (`ADMIN_EMAILS` / `ADMIN_GITHUB_LOGINS` or `singlomers-web users admin <user>`) can revoke malicious accounts from the **Users** tab in the web UI or from the CLI:

```bash
singlomers-web users list
singlomers-web users revoke <id-or-email-or-github-login> --reason "abuse"
singlomers-web users unrevoke <id-or-email-or-github-login>
```
