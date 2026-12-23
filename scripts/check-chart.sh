#!/usr/bin/env bash
# Validate rendered unified Go singlomers-web Helm manifests from stdin (designs/web-runtime.org, T19).
set -euo pipefail

manifest="$(cat)"

need() {
  local pattern="$1"
  local label="$2"
  if ! grep -Eq -- "$pattern" <<<"$manifest"; then
    echo "missing expected manifest entry: $label ($pattern)" >&2
    exit 1
  fi
}

forbid() {
  local pattern="$1"
  local label="$2"
  if grep -Eq -- "$pattern" <<<"$manifest"; then
    echo "unexpected manifest entry: $label ($pattern)" >&2
    exit 1
  fi
}

need '^kind: Deployment$' 'Deployment'
need '^kind: Service$' 'Service'
need '^kind: ServiceAccount$' 'ServiceAccount'
need '^kind: Role$' 'Role'
need '^kind: RoleBinding$' 'RoleBinding'
need '^kind: HTTPRoute$' 'HTTPRoute'
need '^[[:space:]]+replicas: 2$' 'replicas: 2'
need '^[[:space:]]+type: RollingUpdate$' 'RollingUpdate strategy'
need 'terminationGracePeriodSeconds: 75' 'terminationGracePeriodSeconds: 75'
need 'serviceAccountName: singlomers-web' 'Go Deployment runs under singlomers-web SA'
need 'name: singlomers-worker' 'singlomers-worker ServiceAccount'
need 'automountServiceAccountToken: false' 'singlomers-worker disables SA token automount'
need 'name: singlomers-web-internal' 'dedicated :8081 internal signer Service'
need 'name: singlomers-web-trainer-' 'namespace-scoped trainer Role/RoleBinding'
need 'name: GCS_HMAC_ACCESS_KEY_ID' 'GCS HMAC credentials'
need 'name: DATABASE_URL' 'CloudNativePG DATABASE_URL'
need 'uri-staging' 'uri-staging Wasabi prefix'
need 'path: /live' '/live probe'
need 'max-preprocess-nnz=[0-9]+"' 'limit of Preprocess & QC as a whole number'
need 'path: /ready' '/ready probe'
need 'timeoutSeconds: 5' '5 s probe timeout'
need 'helm\.sh/resource-policy: keep' 'PVC keep annotation'

forbid '^kind: Secret$' 'chart must not render a Secret'
forbid 'singlomers-web-mcp' 'retired MCP sidecar Service must not exist'
forbid 'singlomers-web-auth' 'legacy basic-auth secret must not exist'

# Specifically verify HTTPRoute block never targets port 8081 or -internal Service.
httproute="$(printf '%s\n' "$manifest" | awk '/^kind: HTTPRoute$/{flag=1} /^---$/{if(flag)exit} flag')"
if printf '%s\n' "$httproute" | grep -Eq -- '8081|-internal'; then
  echo "HTTPRoute must never target internal signer Service (:8081)" >&2
  exit 1
fi

echo "ok"
