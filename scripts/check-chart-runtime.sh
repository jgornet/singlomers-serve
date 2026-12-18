#!/usr/bin/env bash
# Assert Phase 0 runtime stabilization settings on the rendered GKE chart (designs/web-runtime.org, T19).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
rendered="$(helm template singlomers-web "$root/deploy/helm/singlomers-web" -f "$root/deploy/gke/singlomers-web.yaml")"

for pat in \
  'name: OMP_NUM_THREADS' \
  'name: OPENBLAS_NUM_THREADS' \
  'name: MKL_NUM_THREADS' \
  'name: NUMBA_NUM_THREADS' \
  'value: "3"' \
  'helm.sh/resource-policy: keep' \
  'startupProbe:' \
  'timeoutSeconds: 5' \
  'uri-staging'; do
  printf '%s\n' "$rendered" | grep -Eq -- "$pat" || { echo "missing expected entry: $pat" >&2; exit 1; }
done
echo "ok"
