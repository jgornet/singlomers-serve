# The build context is the root of the repository.
FROM node:22-slim AS ui
WORKDIR /ui
COPY web/ui/package.json web/ui/package-lock.json ./
RUN npm ci
COPY web/ui/ ./
RUN npm run build -- --outDir /ui/dist

FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv
WORKDIR /app
COPY web/pyproject.toml web/uv.lock web/README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY web/src ./src
COPY --from=ui /ui/dist ./src/singlomers_web/static
RUN uv sync --frozen --no-dev
# numba compiles the neighbour search at the first derive step. The cache on the volume keeps the result.
ENV PATH=/app/.venv/bin:$PATH SINGLOMERS_WEB_DATA=/data NUMBA_CACHE_DIR=/data/cache/numba
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["singlomers-web", "--host", "0.0.0.0", "--port", "8080"]
