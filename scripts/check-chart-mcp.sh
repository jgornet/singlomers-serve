#!/usr/bin/env bash
# The singlomers-mcp sidecar of the chart (designs/agent-mcp.org, T19): off by default and on dispatcher.k8s,
# on with GKE values, with a liveness probe and no readiness probe, its own Service, route rule and policies.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
chart="$root/deploy/helm/singlomers-web"
fail() { echo "$*" >&2; exit 1; }

for values in "" "$root/deploy/cluster/singlomers-web.yaml"; do
  manifest="$(helm template singlomers-web "$chart" ${values:+-f "$values"})"
  printf '%s\n' "$manifest" | grep -q 'mcp' && fail "the sidecar renders with ${values:-the defaults}"
done

manifest="$(helm template singlomers-web "$chart" -f "$root/deploy/gke/singlomers-web.yaml" \
  --set image.repository=r/singlomers-web --set image.tag=abc)"
need() { printf '%s\n' "$manifest" | grep -Eq -- "$1" || fail "missing: $2 ($1)"; }
need 'image: r/singlomers-web-mcp:abc' 'the sidecar image is <image.repository>-mcp with the web tag'
need '^  name: singlomers-web-mcp$' 'Service singlomers-web-mcp'
need 'value: /mcp\}' 'HTTPRoute match /mcp'
need 'value: /oauth\}' 'HTTPRoute match /oauth'
need 'value: /transfer\}' 'HTTPRoute match /transfer'
need 'type: Exact, value: /.well-known/oauth-authorization-server' 'HTTPRoute match of the metadata'
need 'type: Exact, value: /.well-known/openid-configuration' 'HTTPRoute match of openid-configuration'
need 'requestPath: /healthz' 'HealthCheckPolicy of the sidecar'
[ "$(printf '%s\n' "$manifest" | grep -c 'key: MCP_KEY')" = 2 ] || fail "MCP_KEY is not in both containers"
printf '%s\n' "$manifest" | grep -q '^kind: Secret$' && fail "the chart renders a Secret"
# The sidecar container: from "- name: mcp" to "volumes:" it has a liveness probe and no readiness probe.
sidecar="$(printf '%s\n' "$manifest" | sed -n '/^        - name: mcp$/,/^      volumes:/p')"
printf '%s\n' "$sidecar" | grep -q 'livenessProbe:' || fail "the sidecar has no liveness probe"
printf '%s\n' "$sidecar" | grep -q 'readinessProbe:' && fail "the sidecar has a readiness probe (consideration 30)"
if helm template singlomers-web "$chart" --set mcp.enabled=true >/dev/null 2>&1; then
  fail "mcp.enabled renders with no gateway and no auth Secret"
fi
echo "ok"
