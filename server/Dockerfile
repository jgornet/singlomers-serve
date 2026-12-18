# syntax=docker/dockerfile:1.7
# Build context is the root of the repository:
#   docker buildx build -f server/Dockerfile .
FROM node:22-slim AS ui
WORKDIR /repo/web/ui
COPY web/ui/package.json web/ui/package-lock.json ./
RUN npm ci
COPY web/ui/ ./
RUN npm run build

FROM golang:1.26 AS gobuild
WORKDIR /src/server
COPY server/go.mod server/go.sum ./
RUN go mod download
COPY server/ ./
COPY --from=ui /repo/server/internal/ui/assets ./internal/ui/assets
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o /out/singlomers-web ./cmd/singlomers-web

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=gobuild /out/singlomers-web /usr/local/bin/singlomers-web
EXPOSE 8080 8081
USER nonroot:nonroot
ENTRYPOINT ["/usr/local/bin/singlomers-web"]
