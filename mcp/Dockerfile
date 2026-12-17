# singlomers-mcp: the OAuth 2.1 and MCP sidecar of singlomers-web (designs/agent-mcp.org, C22).
# Build from the root of the repository: docker build -f mcp/Dockerfile .
FROM golang:1.26-bookworm AS build
WORKDIR /src
COPY mcp/go.mod mcp/go.sum ./
RUN go mod download
COPY mcp/ ./
ARG VERSION=dev
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w -X main.version=${VERSION}" -o /singlomers-mcp ./cmd/singlomers-mcp

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /singlomers-mcp /singlomers-mcp
USER 10001:10001
EXPOSE 8081
ENTRYPOINT ["/singlomers-mcp"]
CMD ["--addr", ":8081"]
