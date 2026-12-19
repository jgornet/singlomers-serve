#!/usr/bin/env bash
# Assert Go Deployment 512Mi memory limit, 4-node e2-highmem-4 lane CPU packing arithmetic,
# and SSH build mount for worker/Dockerfile (designs/web-runtime.org, T19).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
chart="$root/deploy/helm/singlomers-web"

for values in "" "$root/deploy/gke/singlomers-web.yaml" "$root/deploy/gke/singlomers-web-staging.yaml"; do
  manifest="$(helm template singlomers-web "$chart" ${values:+-f "$values"})"
  printf '%s\n' "$manifest" | grep -A3 '^ *limits:' | grep -q 'memory: 512Mi' \
    || { echo "Go memory limit is not 512Mi with ${values:-defaults}" >&2; exit 1; }
  printf '%s\n' "$manifest" | grep -A3 '^ *requests:' | grep -q 'memory: 128Mi' \
    || { echo "Go memory request is not 128Mi with ${values:-defaults}" >&2; exit 1; }
  # Packing arithmetic: 2 bulk (3000m) + 2 run (1500m) + 2 interactive (1500m) = 12000m <= 4 * 3500m = 14000m.
  printf '%s\n' "$manifest" | grep -A1 'name: JOB_BULK_CPU_REQUEST' | grep -q '"3000m"' \
    || { echo "JOB_BULK_CPU_REQUEST is not 3000m" >&2; exit 1; }
  printf '%s\n' "$manifest" | grep -A1 'name: JOB_RUN_CPU_REQUEST' | grep -q '"1500m"' \
    || { echo "JOB_RUN_CPU_REQUEST is not 1500m" >&2; exit 1; }
  printf '%s\n' "$manifest" | grep -A1 'name: JOB_INTERACTIVE_CPU_REQUEST' | grep -q '"1500m"' \
    || { echo "JOB_INTERACTIVE_CPU_REQUEST is not 1500m" >&2; exit 1; }
done

grep -q -- 'docker buildx build --ssh' "$root/deploy/gke/web.sh" \
  || { echo "deploy/gke/web.sh does not build worker image with an SSH mount" >&2; exit 1; }

echo "ok"
