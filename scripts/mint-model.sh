#!/usr/bin/env bash
# Mints a singlomers model on a Cedana Token Factory cluster and checks that a
# restore answers like the cold server.
#
#   scripts/mint-model.sh [--uri s3://bucket/prefix] [--park-after 1m] <manifest.yaml> <tissue.h5ad>
#
# The manifest has 1 Model with engine: singlomers and its Policy, such as
# deploy/token-factory/cifm-v1-100m-data-v1-23m.yaml. The tissue is an h5ad
# file that the model can embed. The Policy needs min replicas 0 and a park
# time. --park-after sets the park time for the run and sets it back at the
# end. A value under 1m has no effect: the spoke reads the peak demand of the
# last 60 s.
#
# Environment:
#   SWITCHYARD_URL    e.g. http://127.0.0.1:30400
#   INFERENCE_KEY     a key of the Workload of the manifest
#   SPOKE_URL         the spoke API, e.g. http://127.0.0.1:8090 through a port-forward
#   SPOKE_TOKEN       a Kubernetes token with the role tokenfactory-viewer
#   KUBE_CONTEXT      kubectl context of the cluster (default the current context)
#   PYTHON            a Python with numpy, for the comparison (default python3)
#   TIMEOUT           seconds to wait for each state (default 900)
#   WORKDIR           where outputs go (default a new temporary directory)
#
# Steps: apply the manifest; embed the tissue through Switchyard, which wakes
# the model cold, and the spoke then mints it; wait for the mint and the park;
# embed the tissue again, which restores the model; compare. The run passes
# when the largest difference is at most 1e-5 of the largest value of the cold
# output and the spoke shows the checkpoint as verified: a restore that fails
# starts the server cold, which gives the same output. With --uri the tissue is
# also sent by S3 URI, with the aws CLI for the bucket. The Model then needs the
# store's --s3-endpoint and --s3-region in engineArgs, and the Secret
# singlomers-s3. The last line of output is 1 JSON object.

set -euo pipefail

usage="usage: mint-model.sh [--uri s3://bucket/prefix] [--park-after 1m] <manifest.yaml> <tissue.h5ad>"
uri_prefix=""
park_after=""
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --uri) uri_prefix="${2:?--uri needs s3://bucket/prefix}"; shift 2 ;;
    --park-after) park_after="${2:?--park-after needs a duration}"; shift 2 ;;
    *) echo "$usage" >&2; exit 2 ;;
  esac
done
manifest="${1:?$usage}"
tissue="${2:?$usage}"
: "${SWITCHYARD_URL:?set SWITCHYARD_URL}" "${INFERENCE_KEY:?set INFERENCE_KEY}"
: "${SPOKE_URL:?set SPOKE_URL}" "${SPOKE_TOKEN:?set SPOKE_TOKEN}"
PYTHON="${PYTHON:-python3}"
TIMEOUT="${TIMEOUT:-900}"
WORKDIR="${WORKDIR:-$(mktemp -d)}"
QUERY="gene_key=index&radius=20&min_cells_per_sample=1"
TOLERANCE="1e-5"

kubectl() { command kubectl ${KUBE_CONTEXT:+--context "$KUBE_CONTEXT"} "$@"; }
log() { printf '%s %s\n' "$(date +%T)" "$*" >&2; }
now_ms() { date +%s%3N; }

log "outputs in $WORKDIR"
kubectl apply -f "$manifest" >&2
objects="$(kubectl get -f "$manifest" -o json)"
field() { jq -r --arg kind "$1" ".items[] | select(.kind == \$kind) | $2" <<<"$objects"; }
namespace="$(field Model .metadata.namespace)"
model="$(field Model .metadata.name)"
logical_model="$(field Model '.spec.servedName // .metadata.name')"
policy="$(field Policy .metadata.name)"
[[ -n "$model" && -n "$policy" ]] || { echo "the manifest needs 1 Model and 1 Policy" >&2; exit 2; }

# The row of the Model in GET /v1/models of the spoke API.
model_view() {
  curl -sS --fail-with-body -H "Authorization: Bearer $SPOKE_TOKEN" "${SPOKE_URL%/}/v1/models" \
    | jq -c --arg key "$namespace/$model" '.[] | select(.key == $key)'
}

# A wrong URL or token stops the run here, with the answer of the spoke.
curl -sS --fail-with-body -o /dev/null -H "Authorization: Bearer $SPOKE_TOKEN" "${SPOKE_URL%/}/v1/models"

# Waits until the jq filter is true for the Model's row.
wait_for() {
  local filter="$1" what="$2" deadline=$(($(date +%s) + TIMEOUT))
  until model_view | jq -e "$filter" >/dev/null; do
    if (($(date +%s) > deadline)); then
      log "timed out after ${TIMEOUT}s waiting for $what"
      exit 1
    fi
    sleep 2
  done
}

# A request that waits past Switchyard's queue timeout gets 503 with
# Retry-After, and curl sends it again.
retry=(--retry 100 --retry-max-time "$TIMEOUT")

# Sends the tissue through Switchyard and writes the output to $1.
# Prints the cells header.
embed() {
  local output="$1" headers="$1.headers"
  curl -sS --fail-with-body "${retry[@]}" -o "$output" -D "$headers" \
    "${SWITCHYARD_URL%/}/v1/models/$logical_model/v1/tissue/embedding?$QUERY" \
    -H "Authorization: Bearer $INFERENCE_KEY" -H "content-type: application/x-hdf5" \
    --data-binary "@$tissue"
  tr -d '\r' <"$headers" | awk -F': ' 'tolower($1) == "x-singlomers-cells" {print $2}' | tail -1
}

# Sends the tissue by S3 URI and downloads the output to $1.
embed_uri() {
  local output="$1" key
  key="${uri_prefix%/}/$(basename "$output")"
  curl -sS --fail-with-body "${retry[@]}" -o "$output.json" \
    "${SWITCHYARD_URL%/}/v1/models/$logical_model/v1/tissue/embedding?$QUERY" \
    -H "Authorization: Bearer $INFERENCE_KEY" -H "content-type: application/json" \
    -d "$(jq -cn --arg input "${uri_prefix%/}/tissue.h5ad" --arg output "$key" \
      '{input_uri: $input, output_uri: $output}')"
  aws s3 cp --quiet "$key" "$output"
}

# Prints the largest difference relative to the largest cold value.
compare() {
  "$PYTHON" - "$1" "$2" <<'PY'
import sys
import numpy as np

cold, restored = (np.load(path) for path in sys.argv[1:3])
if cold.shape != restored.shape:
    sys.exit(f"shape {cold.shape} against {restored.shape}")
scale = float(np.abs(cold).max()) or 1.0
print(f"{float(np.abs(cold - restored).max()) / scale:.3e}")
PY
}

if [[ -n "$park_after" ]]; then
  old="$(kubectl -n "$namespace" get policy "$policy" -o jsonpath='{.spec.overrides.parkAfter}')"
  trap 'kubectl -n "$namespace" patch policy "$policy" --type merge -p "{\"spec\":{\"overrides\":{\"parkAfter\":\"$old\"}}}" >/dev/null' EXIT
  kubectl -n "$namespace" patch policy "$policy" --type merge -p "{\"spec\":{\"overrides\":{\"parkAfter\":\"$park_after\"}}}" >/dev/null
fi
if [[ -n "$uri_prefix" ]]; then
  aws s3 cp --quiet "$tissue" "${uri_prefix%/}/tissue.h5ad"
fi

# Switchyard learns a new Model from its next poll of the spoke's routes.
deadline=$(($(date +%s) + 60))
until curl -sS -H "Authorization: Bearer $INFERENCE_KEY" "${SWITCHYARD_URL%/}/v1/models" \
  | jq -e --arg id "$namespace/$logical_model" --arg bare "$logical_model" 'any(.data[]; .id == $id or .id == $bare)' >/dev/null; do
  (($(date +%s) > deadline)) && { log "Switchyard does not list $logical_model"; exit 1; }
  sleep 1
done

# The first request wakes the Model cold. Its time has the cold start and,
# when the mint is due before the request reaches the server, the mint wait
# and the dump.
started="$(now_ms)"
cells="$(embed "$WORKDIR/cold.npy")"
cold_start_ms=$(($(now_ms) - started))
log "cold output after ${cold_start_ms} ms"
[[ -n "$uri_prefix" ]] && embed_uri "$WORKDIR/cold-uri.npy"

wait_for '.checkpoint != null' "the mint"
checkpoint_name="$(model_view | jq -r .checkpoint.name)"
log "minted $checkpoint_name"

wait_for '.state == "parked"' "the park"
deadline=$(($(date +%s) + TIMEOUT))
while [[ -n "$(kubectl -n "$namespace" get pods -l "inference.cedana.ai/profile-id=$model" -o name)" ]]; do
  (($(date +%s) > deadline)) && { log "timed out waiting for the pod to go"; exit 1; }
  sleep 2
done
log "parked"

started="$(now_ms)"
embed "$WORKDIR/restored.npy" >/dev/null
wake_ms=$(($(now_ms) - started))
log "restored output after ${wake_ms} ms"

# The shim reports the restore as the container starts; give the report a moment.
verified=false
for _ in $(seq 15); do
  verified="$(model_view | jq '.checkpoint.verified // false')"
  [[ "$verified" == true ]] && break
  sleep 2
done

difference="$(compare "$WORKDIR/cold.npy" "$WORKDIR/restored.npy")"
uri_difference=null
if [[ -n "$uri_prefix" ]]; then
  embed_uri "$WORKDIR/restored-uri.npy"
  uri_difference="$(compare "$WORKDIR/cold-uri.npy" "$WORKDIR/restored-uri.npy")"
fi

pass="$(jq -n --argjson d "$difference" --argjson u "$uri_difference" --argjson t "$TOLERANCE" \
  --argjson v "$verified" '$v and $d <= $t and ($u == null or $u <= $t)')"
jq -cn --arg model "$namespace/$model" --arg checkpoint "$checkpoint_name" \
  --argjson cold "$cold_start_ms" --argjson wake "$wake_ms" --argjson cells "${cells:-null}" \
  --argjson verified "$verified" --argjson d "$difference" --argjson u "$uri_difference" \
  --argjson pass "$pass" \
  '{model: $model, checkpoint_name: $checkpoint, cold_start_ms: $cold, wake_ms: $wake, cells: $cells,
    verified: $verified, max_difference: $d, uri_max_difference: $u, pass: $pass}'
[[ "$pass" == true ]]
