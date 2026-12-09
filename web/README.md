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
