# syntax=docker/dockerfile:1.7
# Build context is the root of the repository:
#   docker buildx build --ssh default -f worker/Dockerfile .
FROM python:3.13-slim AS pybuild
RUN apt-get update && apt-get install -y --no-install-recommends git openssh-client ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv
RUN mkdir -p -m 0700 /root/.ssh && ssh-keyscan github.com >> /root/.ssh/known_hosts
WORKDIR /app
COPY web/pyproject.toml web/uv.lock web/README.md ./
RUN --mount=type=ssh uv sync --frozen --no-dev --no-install-project
COPY web/src ./src
RUN --mount=type=ssh uv sync --frozen --no-dev

FROM python:3.13-slim
WORKDIR /app
COPY --from=pybuild /app/.venv /app/.venv
COPY --from=pybuild /app/src /app/src
ENV PATH=/app/.venv/bin:$PATH NUMBA_CPU_NAME=generic NUMBA_CACHE_DIR=/opt/numba-cache
RUN mkdir -p /opt/numba-cache && singlomers-worker warmup-numba && chmod -R a+rX /opt/numba-cache
COPY worker/entrypoint.sh /usr/local/bin/worker-entrypoint.sh
RUN chmod +x /usr/local/bin/worker-entrypoint.sh
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/worker-entrypoint.sh"]
