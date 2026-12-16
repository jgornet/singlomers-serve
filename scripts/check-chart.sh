#!/usr/bin/env bash
# Validate rendered singlomers-web Helm manifests from stdin (T14).
set -euo pipefail

manifest="$(cat)"

need() {
  local pattern="$1"
  local label="$2"
  if ! printf '%s\n' "$manifest" | grep -Eq -- "$pattern"; then
    echo "missing expected manifest entry: $label ($pattern)" >&2
    exit 1
  fi
}

forbid() {
  local pattern="$1"
  local label="$2"
  if printf '%s\n' "$manifest" | grep -Eq -- "$pattern"; then
    echo "unexpected manifest entry: $label ($pattern)" >&2
    exit 1
  fi
}

# 6 expected object kinds (with training RBAC enabled by default) and no Secret
need '^kind: Deployment$' 'Deployment'
need '^kind: PersistentVolumeClaim$' 'PersistentVolumeClaim'
need '^kind: Service$' 'Service'
need '^kind: Ingress$' 'Ingress'
need '^kind: Role$' 'singlomers-web-trainer Role'
need '^kind: RoleBinding$' 'singlomers-web-trainer RoleBinding'
need '^[[:space:]]+name: singlomers-web-trainer$' 'singlomers-web-trainer metadata name'
need 'resources: \["scavengers", "models"\]' 'trainer Role scoped to scavengers and models'
need 'name: SINGLOMERS_TRAINING_ENABLED' 'SINGLOMERS_TRAINING_ENABLED env'
forbid '^kind: Secret$' 'chart must not render a Secret'
forbid 'resources:.*(workloads|policies|secrets|\*)' 'trainer Role must not grant workloads, policies, secrets, or wildcard resources'

# Deployment: 1 replica, Recreate strategy, Host: localhost liveness probe, OAuth secret refs
need '^[[:space:]]+replicas: 1$' 'replicas: 1'
need '^[[:space:]]+type: Recreate$' 'strategy Recreate'
need 'name: Host' 'liveness probe Host header name'
need 'value: localhost' 'liveness probe Host header localhost'
need '"--require-auth"' 'OAuth required argument'
need 'name: SESSION_SECRET' 'SESSION_SECRET env'
need 'name: GOOGLE_CLIENT_ID' 'GOOGLE_CLIENT_ID env'
need 'name: GITHUB_CLIENT_ID' 'GITHUB_CLIENT_ID env'

# PVC: preserve across Argo CD prune/delete
need 'argocd\.argoproj\.io/sync-options: Prune=false,Delete=false' 'PVC sync-options annotation'

# Ingress annotations: streaming limits, and no HTTP Basic auth
need 'nginx\.ingress\.kubernetes\.io/proxy-body-size: "4g"' 'proxy-body-size 4g'
need 'nginx\.ingress\.kubernetes\.io/proxy-request-buffering: "off"' 'proxy-request-buffering off'
need 'nginx\.ingress\.kubernetes\.io/proxy-read-timeout: "3600"' 'proxy-read-timeout 3600'
forbid 'nginx\.ingress\.kubernetes\.io/auth-type' 'HTTP basic auth must not be set on Ingress'
forbid 'singlomers-web-auth' 'legacy basic-auth secret must not be referenced'

echo "ok"
