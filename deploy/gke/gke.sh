#!/usr/bin/env bash
# Deploys the Cedana Token Factory with the singlomers model on a GKE cluster
# with 1 A2 Ultra GPU node, CSX checkpoints on Filestore and Switchyard behind
# a public HTTPS Gateway. Design: cedana/designs/singlomer-gke.org.
#
#   deploy/gke/gke.sh <subcommand> [args]
#
# Run the subcommands in this order (see deploy/gke/README.md):
#   preflight  tools, login, project, A100 80 GB quota, charts, cost estimate
#   cluster    APIs, GKE cluster, system pool, maintenance exclusion, GPU pool
#   filestore  1 TiB BASIC_HDD Filestore instance; prints IP:/share
#   gpu        node-prep, GPU Operator; waits for 1 allocatable GPU
#   check      node contract rows; PASS or FAIL per row
#   image      Artifact Registry repository, image copy by digest
#   cedana     cedana-token-factory then cedana-helm; waits for cedana.ai/ready
#   gateway    static IP, managed certificate, Gateway; waits for HTTPS /health
#   store      Wasabi bucket and the singlomers-s3 Secret
#   verify     [--uri] mint-model.sh over https://$GATEWAY_HOST
#   park       GPU pool to 0 nodes; keeps cluster, Gateway and Filestore
#   down       deletes every billed Google Cloud resource of this deploy
#
# Every subcommand inspects existing state first and creates only what is missing.
# Configuration: deploy/gke/env.sh. kubectl and helm act on the cluster's context,
# which gcloud container clusters get-credentials selects.

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=env.sh
. "$DIR/env.sh"
WORKDIR="${WORKDIR:-$(mktemp -d)}"
export WORKDIR

log() { printf '%s %s\n' "$(date +%T)" "$*" >&2; }
die() { log "error: $*"; exit 1; }

# The JSON of the first node of the GPU pool, or nothing.
gpu_node_json() {
  kubectl get nodes -l "cloud.google.com/gke-accelerator=$ACCELERATOR" -o json | jq -c '.items[0] // empty'
}

# Prints the IPv4 address of the Filestore instance.
filestore_ip() {
  local ip
  ip="$(gcloud filestore instances describe "$FILESTORE" --project "$PROJECT" --zone "$ZONE" \
    --format='value(networks[0].ipAddresses[0])')"
  [[ -n "$ip" ]] || die "Filestore instance $FILESTORE has no IP address"
  log "Filestore export: ${ip}:/${FILESTORE_SHARE}"
  printf '%s\n' "$ip"
}

cmd_preflight() {
  for bin in gcloud gke-gcloud-auth-plugin kubectl helm docker aws jq curl python3; do
    command -v "$bin" >/dev/null || die "missing required tool: $bin"
  done
  [[ -d "$CHARTS/cedana-token-factory" && -d "$CHARTS/cedana-helm" ]] || die "missing charts at $CHARTS"
  [[ -n "$(gcloud auth list --filter=status:ACTIVE --format='value(account)')" ]] || die "no active gcloud account"
  gcloud projects describe "$PROJECT" >/dev/null
  local q_a100
  q_a100="$(gcloud compute regions describe "$REGION" --project "$PROJECT" --format=json \
    | jq -r '.quotas[] | select(.metric=="NVIDIA_A100_80GB_GPUS") | (.limit - .usage)')"
  [[ -n "$q_a100" && "${q_a100%.*}" -ge 1 ]] || die "NVIDIA_A100_80GB_GPUS available in $REGION is ${q_a100:-0} (need >= 1)"
  [[ -n "$SPOKE_TAG" && -n "$SWITCHYARD_TAG" ]] || log "warning: SPOKE_TAG and SWITCHYARD_TAG are needed by gke.sh cedana"
  log "Cost estimate ($REGION): ~5.55 USD/h (~133 USD/day) with 1 $MACHINE_TYPE; ~10-11 USD/day after park."
}

cmd_cluster() {
  gcloud services enable --project "$PROJECT" \
    container.googleapis.com compute.googleapis.com artifactregistry.googleapis.com file.googleapis.com
  if ! gcloud container clusters describe "$CLUSTER" --project "$PROJECT" --location "$ZONE" >/dev/null 2>&1; then
    gcloud container clusters create "$CLUSTER" --project "$PROJECT" --location "$ZONE" \
      --release-channel regular --gateway-api standard \
      --num-nodes 1 --machine-type e2-standard-4 --disk-type pd-balanced --disk-size 100 \
      --image-type UBUNTU_CONTAINERD
    local start end
    start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    end="$(date -u -d '+30 days' +%Y-%m-%dT%H:%M:%SZ)"
    gcloud container clusters update "$CLUSTER" --project "$PROJECT" --location "$ZONE" \
      --add-maintenance-exclusion-name hold-30d --add-maintenance-exclusion-start "$start" \
      --add-maintenance-exclusion-end "$end" --add-maintenance-exclusion-scope no_minor_or_node_upgrades
  fi
  gcloud container clusters get-credentials "$CLUSTER" --project "$PROJECT" --location "$ZONE"
  local minor
  minor="$(kubectl version -o json | jq -r '.serverVersion.minor | gsub("[^0-9]"; "")')"
  (( minor >= 33 )) || die "Kubernetes 1.$minor is below 1.33"
  if ! gcloud container node-pools describe "$GPU_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" >/dev/null 2>&1; then
    gcloud container node-pools create "$GPU_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" \
      --machine-type "$MACHINE_TYPE" \
      --accelerator "type=${ACCELERATOR},count=1,gpu-driver-version=disabled" \
      --image-type UBUNTU_CONTAINERD \
      --node-labels gke-no-default-nvidia-gpu-device-plugin=true \
      --disk-type pd-ssd --disk-size 200 --num-nodes 1
  fi
}

cmd_filestore() {
  if ! gcloud filestore instances describe "$FILESTORE" --project "$PROJECT" --zone "$ZONE" >/dev/null 2>&1; then
    gcloud filestore instances create "$FILESTORE" --project "$PROJECT" --zone "$ZONE" \
      --tier "$FILESTORE_TIER" --file-share "name=${FILESTORE_SHARE},capacity=${FILESTORE_SIZE}" \
      --network "name=default"
  fi
  filestore_ip
}

cmd_park() {
  gcloud container clusters resize "$CLUSTER" --project "$PROJECT" --location "$ZONE" \
    --node-pool "$GPU_POOL" --num-nodes 0 --quiet
}

cmd_down() {
  kubectl delete -f "$DIR/gateway.yaml" --ignore-not-found 2>/dev/null || true
  helm -n cedana-system uninstall cedana --wait 2>/dev/null || true
  helm -n cedana-token-factory uninstall cedana-token-factory --wait 2>/dev/null || true
  gcloud container clusters delete "$CLUSTER" --project "$PROJECT" --location "$ZONE" --quiet || true
  gcloud compute ssl-certificates delete "$GATEWAY_CERT_NAME" --global --project "$PROJECT" --quiet || true
  gcloud compute addresses delete "$GATEWAY_IP_NAME" --global --project "$PROJECT" --quiet || true
  gcloud filestore instances delete "$FILESTORE" --project "$PROJECT" --zone "$ZONE" --quiet || true
  gcloud artifacts repositories delete "$AR_REPO" --project "$PROJECT" --location "$REGION" --quiet || true
  log "kept: the Wasabi bucket $S3_BUCKET and the Cedana hub registration (if HUB_REPORTING=true)"
}

usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}" >&2; exit 2; }

main() {
  local sub="${1:-}"
  [[ -n "$sub" ]] || usage
  shift
  declare -F "cmd_$sub" >/dev/null || usage
  "cmd_$sub" "$@"
}

main "$@"
