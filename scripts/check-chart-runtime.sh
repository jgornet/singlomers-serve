#!/usr/bin/env bash
# Assert Go runtime, standalone CNPG, GCS HMAC, uri-staging lifecycle, and retired dispatcher.k8s (T19).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
rendered="$(helm template singlomers-web "$root/deploy/helm/singlomers-web" -f "$root/deploy/gke/singlomers-web.yaml")"

for pat in \
  'replicas: 2' \
  'type: RollingUpdate' \
  'terminationGracePeriodSeconds: 75' \
  'memory: 512Mi' \
  'serviceAccountName: singlomers-web' \
  'name: singlomers-worker' \
  'automountServiceAccountToken: false' \
  'name: singlomers-web-internal' \
  'GCS_HMAC_ACCESS_KEY_ID' \
  'helm.sh/resource-policy: keep' \
  'startupProbe:' \
  'timeoutSeconds: 5' \
  'uri-staging'; do
  printf '%s\n' "$rendered" | grep -Eq -- "$pat" || { echo "missing expected entry: $pat" >&2; exit 1; }
done

# Verify standalone CNPG manifests (prod + staging) and isolated backup Secret.
for f in "$root/deploy/gke/cnpg-cluster.yaml" "$root/deploy/gke/cnpg-cluster-staging.yaml"; do
  [[ -f "$f" ]] || { echo "missing $f" >&2; exit 1; }
  grep -q 'kind: Cluster' "$f" || { echo "$f missing CNPG Cluster" >&2; exit 1; }
  grep -q 'name: singlomers-pg-backups' "$f" || { echo "$f missing isolated backup Secret" >&2; exit 1; }
done

# Verify Wasabi lifecycle rule in web.sh targets uri-staging/ ONLY (never runs/).
grep -q '"Prefix":"uri-staging/"' "$root/deploy/gke/web.sh" || { echo "web.sh lifecycle must target uri-staging/" >&2; exit 1; }
if grep -q '"Prefix":"runs/"' "$root/deploy/gke/web.sh"; then
  echo "web.sh lifecycle still targets runs/!" >&2
  exit 1
fi

# Verify retired mcp/ and dispatcher.k8s files are gone.
for gone in "$root/mcp" "$root/deploy/cluster/singlomers-web.yaml" "$root/deploy/argocd/singlomers-web.yaml"; do
  [[ ! -e "$gone" ]] || { echo "retired path still exists: $gone" >&2; exit 1; }
done

echo "ok"
