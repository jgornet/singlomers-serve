#!/usr/bin/env bash
# Validate rendered singlomers-web Helm manifests from stdin (T14).
set -euo pipefail

manifest="$(cat)"

need() {
  local pattern="$1"
  local label="$2"
  if ! printf '%s\n' "$manifest" | grep -Eq "$pattern"; then
    echo "missing expected manifest entry: $label ($pattern)" >&2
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
if printf '%s\n' "$manifest" | grep -Eq '^kind: Secret$'; then
  echo "chart must not render a Secret" >&2
  exit 1
fi
if printf '%s\n' "$manifest" | grep -Eq 'resources:.*(workloads|policies|secrets|\*)'; then
  echo "trainer Role must not grant workloads, policies, secrets, or wildcard resources" >&2
  exit 1
fi

# Deployment: 1 replica, Recreate strategy, Host: localhost liveness probe
need '^[[:space:]]+replicas: 1$' 'replicas: 1'
need '^[[:space:]]+type: Recreate$' 'strategy Recreate'
need 'name: Host' 'liveness probe Host header name'
need 'value: localhost' 'liveness probe Host header localhost'

# PVC: preserve across Argo CD prune/delete
need 'argocd\.argoproj\.io/sync-options: Prune=false,Delete=false' 'PVC sync-options annotation'

# Ingress annotations
need 'nginx\.ingress\.kubernetes\.io/proxy-body-size: "4g"' 'proxy-body-size 4g'
need 'nginx\.ingress\.kubernetes\.io/proxy-request-buffering: "off"' 'proxy-request-buffering off'
need 'nginx\.ingress\.kubernetes\.io/proxy-read-timeout: "3600"' 'proxy-read-timeout 3600'
need 'nginx\.ingress\.kubernetes\.io/auth-type: basic' 'auth-type basic'
need 'nginx\.ingress\.kubernetes\.io/auth-secret: singlomers-web-auth' 'auth-secret'

echo "ok"
