#!/usr/bin/env bash
# Mints the weights of deploy/token-factory/weights.tsv, 1 weight at a time, in the order of the rows.
#
#   scripts/mint-weights.sh [--only <name>,...] [--again] <directory of manifests>
#
# The directory has <name>.yaml for each weight, with the placeholders filled in (gke.sh weights
# writes it). The environment is the one of scripts/mint-model.sh: SWITCHYARD_URL, INFERENCE_KEY
# (a key of a Workload that has the aliases), SPOKE_URL, SPOKE_TOKEN and KUBE_CONTEXT. WORKDIR is
# where the outputs and results.jsonl go (default a new temporary directory).
#
# For each weight:
#   1. Skip it when the spoke shows a verified checkpoint for the Model and the Model on the cluster
#      has the image of the manifest. --again runs it in each case.
#   2. Wait until no singlomers pod is in the namespace, so that the cold start measures the weight.
#   3. Make the check tissue: 1,000 cells and 2,000 genes of the vocabulary of the weight
#      (golden_tissue() of scripts/golden_request.py, from config.json of the source image).
#   4. Run mint-model.sh --park-after 1m and append its JSON line to results.jsonl.
#   5. On a failure, delete the Model and its Policy when the Model has no checkpoint (the spoke
#      parks a Model only to a checkpoint, so it would keep the GPU), and go on.
# The exit status is 0 only when each weight passed or was skipped. The last line of output is
# 1 JSON object with the counts.
set -euo pipefail

usage="usage: mint-weights.sh [--only <name>,...] [--again] <directory of manifests>"
only=""
again=false
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --only) only=",${2:?--only needs names},"; shift 2 ;;
    --again) again=true; shift ;;
    *) echo "$usage" >&2; exit 2 ;;
  esac
done
manifests="${1:?$usage}"
: "${SWITCHYARD_URL:?set SWITCHYARD_URL}" "${INFERENCE_KEY:?set INFERENCE_KEY}"
: "${SPOKE_URL:?set SPOKE_URL}" "${SPOKE_TOKEN:?set SPOKE_TOKEN}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIMEOUT="${TIMEOUT:-900}"
WORKDIR="${WORKDIR:-$(mktemp -d)}"
results="$WORKDIR/results.jsonl"
namespace=cedana-inference

kubectl() { command kubectl ${KUBE_CONTEXT:+--context "$KUBE_CONTEXT"} "$@"; }
log() { printf '%s %s\n' "$(date +%T)" "$*" >&2; }

# The row of the Model in GET /v1/models of the spoke API, or nothing.
model_view() {
  curl -sS --fail-with-body -H "Authorization: Bearer $SPOKE_TOKEN" "${SPOKE_URL%/}/v1/models" \
    | jq -c --arg key "$namespace/$1" '.[] | select(.key == $key)'
}

# Waits until no pod of a singlomers Model is in the namespace.
wait_for_free_gpu() {
  local deadline=$(($(date +%s) + TIMEOUT))
  while [[ -n "$(kubectl -n "$namespace" get pods -l inference.cedana.ai/profile-id -o name)" ]]; do
    (($(date +%s) > deadline)) && { log "timed out waiting for the singlomers pods to go"; return 1; }
    sleep 5
  done
}

log "outputs in $WORKDIR"
passed=0 failed=0 skipped=0
while IFS=$'\t' read -r name _; do
  [[ -z "$only" || "$only" == *",$name,"* ]] || continue
  manifest="$manifests/$name.yaml"
  if [[ ! -f "$manifest" ]]; then
    log "$name: no manifest $manifest, skipped"
    skipped=$((skipped + 1))
    continue
  fi
  image="$(yq -r 'select(.kind == "Model") | .spec.image' "$manifest")"
  source_image="$(yq -r 'select(.kind == "Model") | .metadata.annotations["singlomers.cedana.ai/source-image"]' "$manifest")"

  if ! $again; then
    verified="$(model_view "$name" | jq -r '.checkpoint.verified // false')"
    current="$(kubectl -n "$namespace" get model "$name" -o jsonpath='{.spec.image}' 2>/dev/null || true)"
    if [[ "$verified" == true && "$current" == "$image" ]]; then
      log "$name: minted and verified with $image, skipped"
      skipped=$((skipped + 1))
      continue
    fi
  fi

  work="$WORKDIR/$name"
  mkdir -p "$work"
  log "$name: waiting for the GPU"
  wait_for_free_gpu
  docker run --rm --entrypoint cat "$source_image" /models/current/config.json >"$work/config.json"
  uv run --project "$root" --quiet python - "$work/config.json" "$work/tissue.h5ad" <<'PY'
import sys

sys.path.insert(0, "scripts")
from golden_request import golden_tissue

golden_tissue(sys.argv[1]).write_h5ad(sys.argv[2])
PY

  log "$name: mint-model.sh"
  line="$(cd "$root" && WORKDIR="$work" scripts/mint-model.sh --park-after 1m "$manifest" "$work/tissue.h5ad" \
    | tail -1)" || true
  [[ -n "$line" ]] || line="$(jq -cn --arg m "$namespace/$name" '{model: $m, pass: false, failed_at: "start"}')"
  echo "$line" >>"$results"
  if [[ "$(jq -r .pass <<<"$line")" == true ]]; then
    passed=$((passed + 1))
    log "$name: pass"
  else
    failed=$((failed + 1))
    log "$name: failed at $(jq -r '.failed_at // "the check"' <<<"$line")"
    if [[ -z "$(model_view "$name" | jq -r '.checkpoint.name // empty')" ]]; then
      log "$name: no checkpoint, deleting the Model and its Policy"
      kubectl delete -f "$manifest" --ignore-not-found >&2
    fi
  fi
done < <(tail -n +2 "$root/deploy/token-factory/weights.tsv")

jq -cn --argjson p "$passed" --argjson f "$failed" --argjson s "$skipped" --arg r "$results" \
  '{passed: $p, failed: $f, skipped: $s, results: $r}'
((failed == 0))
