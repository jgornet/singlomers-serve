#!/usr/bin/env bash
# The memory limit and the Preprocess & QC value limit of the web pod for each cluster (T46 of
# designs/qc-and-normalization.org): 16Gi and 240000000 by default and on GKE, 4Gi and 60000000 on dispatcher.k8s.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
chart="$root/deploy/helm/singlomers-web"

check() {
  local values="$1" memory="$2" nnz="$3"
  local manifest
  manifest="$(helm template singlomers-web "$chart" ${values:+-f "$values"})"
  printf '%s\n' "$manifest" | grep -A1 -- '- "--max-preprocess-nnz"' | grep -q "\"$nnz\"" \
    || { echo "--max-preprocess-nnz is not $nnz with ${values:-the defaults}" >&2; exit 1; }
  printf '%s\n' "$manifest" | grep -A3 '^ *limits:' | grep -q "memory: $memory" \
    || { echo "the memory limit is not $memory with ${values:-the defaults}" >&2; exit 1; }
  printf '%s\n' "$manifest" | grep -A3 '^ *requests:' | grep -q "memory: 1Gi" \
    || { echo "the memory request is not 1Gi with ${values:-the defaults}" >&2; exit 1; }
}

check "" 16Gi 240000000
check "$root/deploy/gke/singlomers-web.yaml" 16Gi 240000000
check "$root/deploy/cluster/singlomers-web.yaml" 4Gi 60000000
grep -q -- 'docker buildx build --ssh' "$root/deploy/gke/web.sh" \
  || { echo "deploy/gke/web.sh does not build with an SSH mount" >&2; exit 1; }
echo "ok"
