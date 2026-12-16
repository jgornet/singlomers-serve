# syntax=docker/dockerfile:1.7
# The build context is the root of the repository.
FROM node:22-slim AS ui
WORKDIR /ui
COPY web/ui/package.json web/ui/package-lock.json ./
RUN npm ci
COPY web/ui/ ./
RUN npm run build -- --outDir /ui/dist

# singlomers is in the private repository jgornet/singlomers. Build with an SSH agent that holds a key that reads it:
#   docker buildx build --ssh default -f web/Dockerfile .
# The key is in no layer, and the runtime stage has no git, no SSH client and no C++ compiler.
FROM python:3.13-slim AS pybuild
RUN apt-get update && apt-get install -y --no-install-recommends git openssh-client ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv
RUN mkdir -p -m 0700 /root/.ssh && ssh-keyscan github.com >> /root/.ssh/known_hosts
WORKDIR /app
COPY web/pyproject.toml web/uv.lock web/README.md ./
RUN --mount=type=ssh uv sync --frozen --no-dev --no-install-project
COPY web/src ./src
COPY --from=ui /ui/dist ./src/singlomers_web/static
RUN --mount=type=ssh uv sync --frozen --no-dev

FROM python:3.13-slim
WORKDIR /app
COPY --from=pybuild /app/.venv /app/.venv
COPY --from=pybuild /app/src /app/src
# numba compiles the neighbour search at the first derive step. The cache on the volume keeps the result.
ENV PATH=/app/.venv/bin:$PATH SINGLOMERS_WEB_DATA=/data NUMBA_CACHE_DIR=/data/cache/numba
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["singlomers-web", "--host", "0.0.0.0", "--port", "8080"]
