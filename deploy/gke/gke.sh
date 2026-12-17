#!/usr/bin/env bash
# Deploys the Cedana Token Factory with the singlomers model on a GKE cluster
# with 1 A2 Ultra GPU node, CSX checkpoints on Filestore and Switchyard behind
# a public HTTPS Gateway. Design: cedana/designs/singlomer-gke.org.
#
#   deploy/gke/gke.sh <subcommand> [args]
#
# Run the subcommands in this order (see deploy/gke/README.md):
#   preflight  tools, login, project, GPU quota, charts, cost estimate
#   probe      prints the first zone of REGION with GPU capacity (cluster runs it for GPU_ZONE=auto)
#   cluster    APIs, GKE cluster, system pool, maintenance exclusion, GPU pool (autoscaling from 0)
#   filestore  1 TiB BASIC_HDD Filestore instance; prints IP:/share
#   gpu        node shell, GPU Operator; waits for 1 allocatable GPU
#   image      Artifact Registry repository, image copy by digest
#   cedana     cedana-token-factory then cedana-helm with the scale-to-zero overlays; CSX mounts
#              Filestore; waits for cedana-helper on the nodes that exist
#   check      node contract rows; PASS or FAIL per row
#   gateway    static IP, managed certificate, Gateway; waits for HTTPS /health (home only)
#   store      Wasabi bucket and the singlomers-s3 Secret
#   verify     [--uri] mint-model.sh over https://$GATEWAY_HOST
#   weights    [--only <name>,...] [--again] applies the 10 CIFM weight manifests (copies images to AR_REGION; mints on home only)
#   peer       [--check] wires a peer cluster's ILBs, Workload key, and home Secrets/values (--check compares pins and digests across clusters)
#   tpu-probe  prints the first zone of REGION with capacity for TPU_MACHINE_TYPE
#   tpu        TPU pool on COS, 0 nodes, autoscaling to 1, Spot when TPU_SPOT=true; node shell
#   image-tpu  the TPU image (and SPOKE_SRC_IMAGE when set) copied by digest
#   image-plugins  the alpha plugins image with the tpu files, built on hal, copied by digest
#   check-tpu  TPU node contract rows; PASS or FAIL per row
#   tpu-up     TPU pool to 1 node, waits for cedana.ai/ready (a request also grows it: --grow-pools)
#   verify-tpu [--uri] tpu-up, then mint-model.sh on the TPU Model over https://$GATEWAY_HOST
#   park       GPU pool and TPU pool to 0 nodes; keeps cluster, Gateway and Filestore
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

GKE_TMP_KUBECONFIG=""
VERIFY_KEY_ID=""
VERIFY_PF_PID=""
gke_cleanup() {
  if [[ -n "$VERIFY_KEY_ID" ]]; then
    curl -sf -X DELETE -H "Authorization: Bearer $SPOKE_TOKEN" \
      "$SPOKE_URL/v1/workloads/cedana-inference/singlomers-check/keys/$VERIFY_KEY_ID" >/dev/null 2>&1 \
      || log "warning: could not revoke key $VERIFY_KEY_ID of Workload singlomers-check"
  fi
  [[ -z "$VERIFY_PF_PID" ]] || kill "$VERIFY_PF_PID" 2>/dev/null || true
  [[ -z "$GKE_TMP_KUBECONFIG" ]] || rm -f "$GKE_TMP_KUBECONFIG"
}
trap gke_cleanup EXIT

# Isolates KUBECONFIG per invocation so concurrent runs never flip context, and verifies
# kubectl targets CLUSTER in ZONE before any mutating command runs.
use_cluster() {
  local target_cluster="${1:-$CLUSTER}" target_zone="${2:-$ZONE}"
  if [[ -z "$GKE_TMP_KUBECONFIG" ]]; then
    GKE_TMP_KUBECONFIG="$(mktemp -t "gke-${target_cluster}.XXXXXX")"
  fi
  export KUBECONFIG="$GKE_TMP_KUBECONFIG"
  gcloud container clusters get-credentials "$target_cluster" --project "$PROJECT" --location "$target_zone" >/dev/null
  local ctx want="gke_${PROJECT}_${target_zone}_${target_cluster}"
  ctx="$(kubectl config current-context)"
  [[ "$ctx" == "$want" ]] || die "kubectl context $ctx != $want"
}

# The JSON of the first node of the GPU pool, or nothing.
gpu_node_json() {
  kubectl get nodes -l "cloud.google.com/gke-accelerator=$ACCELERATOR" -o json | jq -c '.items[0] // empty'
}

# The JSON of the first node of the TPU pool, or nothing.
tpu_node_json() {
  kubectl get nodes -l "cloud.google.com/gke-tpu-accelerator=$TPU_ACCELERATOR" -o json | jq -c '.items[0] // empty'
}

# Prints the free amount of the regional quota $1 of REGION, or nothing when REGION has no such quota.
quota_free() {
  gcloud compute regions describe "$REGION" --project "$PROJECT" --format=json \
    | jq -r --arg m "$1" '.quotas[] | select(.metric==$m) | (.limit - .usage)'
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
  [[ -n "$GPU_QUOTA_METRIC" ]] || die "set GPU_QUOTA_METRIC for ACCELERATOR=$ACCELERATOR"
  local q_gpu
  q_gpu="$(gcloud compute regions describe "$REGION" --project "$PROJECT" --format=json \
    | jq -r --arg m "$GPU_QUOTA_METRIC" '.quotas[] | select(.metric==$m) | (.limit - .usage)')"
  [[ -n "$q_gpu" && "${q_gpu%.*}" -ge 1 ]] || die "$GPU_QUOTA_METRIC available in $REGION is ${q_gpu:-0} (need >= 1)"
  # Both TPU v5e quotas. Only gke.sh tpu needs 1 of them, so here a missing quota is a warning.
  local metric q_tpu
  for metric in "$TPU_SPOT_QUOTA_METRIC" "$TPU_QUOTA_METRIC"; do
    q_tpu="$(quota_free "$metric")"
    if [[ -n "$q_tpu" && "${q_tpu%.*}" -ge 1 ]]; then
      log "$metric available in $REGION: $q_tpu"
    else
      log "warning: $metric available in $REGION is ${q_tpu:-0}; gke.sh tpu with TPU_SPOT=$TPU_SPOT needs >= 1"
    fi
  done
  [[ -n "$SPOKE_TAG" && -n "$SWITCHYARD_TAG" ]] || log "warning: SPOKE_TAG and SWITCHYARD_TAG are needed by gke.sh cedana"
  log "Cost estimate ($REGION): ~${USD_PER_HOUR} USD/h with 1 $MACHINE_TYPE ($ACCELERATOR); ~10-11 USD/day after park."
  log "TPU node $TPU_MACHINE_TYPE: 1.20 USD/h on demand, about 0.15-0.60 USD/h Spot (not confirmed); 0 USD at 0 nodes."
}

cmd_cluster() {
  gcloud services enable --project "$PROJECT" \
    container.googleapis.com compute.googleapis.com artifactregistry.googleapis.com file.googleapis.com
  local datapath
  if datapath="$(gcloud container clusters describe "$CLUSTER" --project "$PROJECT" --location "$ZONE" \
      --format='value(networkConfig.datapathProvider)' 2>/dev/null)"; then
    [[ "$DATAPLANE_V2" != "true" || "$datapath" == "ADVANCED_DATAPATH" ]] || \
      log "warning: $CLUSTER runs kube-proxy, not Dataplane V2; only a new cluster (gke.sh down, then cluster) gets it"
  else
    local dataplane=()
    [[ "$DATAPLANE_V2" == "true" ]] && dataplane=(--enable-dataplane-v2)
    gcloud container clusters create "$CLUSTER" --project "$PROJECT" --location "$ZONE" "${dataplane[@]}" \
      --release-channel regular --gateway-api standard \
      --num-nodes 1 --machine-type "$SYSTEM_MACHINE_TYPE" --disk-type pd-balanced --disk-size 100 \
      --image-type UBUNTU_CONTAINERD
    local start end
    start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    end="$(date -u -d '+30 days' +%Y-%m-%dT%H:%M:%SZ)"
    gcloud container clusters update "$CLUSTER" --project "$PROJECT" --location "$ZONE" \
      --add-maintenance-exclusion-name hold-30d --add-maintenance-exclusion-start "$start" \
      --add-maintenance-exclusion-end "$end" --add-maintenance-exclusion-scope no_minor_or_node_upgrades
  fi
  use_cluster
  local minor
  minor="$(kubectl version -o json | jq -r '.serverVersion.minor | gsub("[^0-9]"; "")')"
  (( minor >= 33 )) || die "Kubernetes 1.$minor is below 1.33"
  if [[ -z "$GPU_POOL" ]]; then
    log "GPU_POOL is empty: no GPU pool"
  elif ! gcloud container node-pools describe "$GPU_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" >/dev/null 2>&1; then
    local spot=()
    [[ "$GPU_SPOT" == "true" ]] && spot=(--spot)
    if [[ "$GPU_ZONE" == "auto" ]]; then
      GPU_ZONE="$(cmd_probe)" || exit 1
    fi
    gcloud container node-pools create "$GPU_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" "${spot[@]}" \
      --machine-type "$MACHINE_TYPE" --node-locations "$GPU_ZONE" \
      --accelerator "type=${ACCELERATOR},count=1,gpu-driver-version=disabled" \
      --image-type UBUNTU_CONTAINERD \
      --node-labels "$GPU_POOL_LABELS" \
      --disk-type pd-ssd --disk-size 200 \
      --num-nodes 1 --enable-autoscaling --min-nodes 0 --max-nodes "$GPU_MAX_NODES"
  else
    pool_contract "$GPU_POOL" "$GPU_POOL_LABELS" --min-nodes 0 --max-nodes "$GPU_MAX_NODES"
  fi
}

# The labels of the pool contract: the autoscaler reads cedana.ai/ready=true while the pool has 0 nodes,
# and the controller removes it from a new node until Cedana is ready there.
GPU_POOL_LABELS="gke-no-default-nvidia-gpu-device-plugin=true,cedana.ai/ready=true"
TPU_POOL_LABELS="cedana.ai/ready=true"

# Brings an existing pool $1 to the pool contract: the labels $2, then autoscaling with the flags
# after $2. --node-labels replaces the labels the user set on the pool, so $2 holds all of them.
pool_contract() {
  local pool="$1" labels="$2" have
  shift 2
  have="$(gcloud container node-pools describe "$pool" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" \
    --format=json | jq -r '.config.labels // {} | to_entries | map("\(.key)=\(.value)") | sort | join(",")')"
  if [[ "$have" != "$(tr ',' '\n' <<<"$labels" | sort | paste -sd,)" ]]; then
    log "pool $pool: labels $labels (were ${have:-none})"
    gcloud container node-pools update "$pool" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" \
      --node-labels "$labels"
  fi
  gcloud container node-pools update "$pool" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" \
    --enable-autoscaling "$@"
}

# Prints the first zone of REGION that has capacity for 1 MACHINE_TYPE now (Spot when GPU_SPOT=true).
# It makes a throwaway VM in each zone that offers ACCELERATOR, ZONE first, and deletes it at once:
# about 1 minute of the VM when a zone has capacity, nothing when it is out of stock.
# A zone with capacity now can be out of stock when the pool is made a minute later.
cmd_probe() {
  local name="${CLUSTER}-gpu-probe" model=() zones zone out
  [[ "$GPU_SPOT" == "true" ]] && model=(--provisioning-model SPOT --instance-termination-action DELETE)
  zones="$(gcloud compute accelerator-types list --project "$PROJECT" --filter="name=$ACCELERATOR" \
    --format='value(zone)' | grep "^${REGION}-" | sort | awk -v z="$ZONE" '$0 == z {print; next} {rest = rest $0 "\n"} END {printf "%s", rest}')"
  [[ -n "$zones" ]] || die "no zone of $REGION offers $ACCELERATOR"
  for zone in $zones; do
    if out="$(gcloud compute instances create "$name" --project "$PROJECT" --zone "$zone" \
        --machine-type "$MACHINE_TYPE" "${model[@]}" --maintenance-policy TERMINATE \
        --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
        --boot-disk-size 20GB --no-address --quiet 2>&1)"; then
      gcloud compute instances delete "$name" --project "$PROJECT" --zone "$zone" --quiet >/dev/null 2>&1 \
        || log "warning: delete the probe VM $name in $zone by hand"
      log "probe: $MACHINE_TYPE (spot=$GPU_SPOT) has capacity in $zone"
      printf '%s\n' "$zone"
      return 0
    fi
    case "$out" in
      *STOCKOUT*|*ZONE_RESOURCE_POOL_EXHAUSTED*|*"does not have enough resources"*) log "probe: $zone is out of stock" ;;
      *) die "probe in $zone: $(tail -n 3 <<<"$out")" ;;
    esac
  done
  die "no zone of $REGION has capacity for $MACHINE_TYPE (spot=$GPU_SPOT)"
}

# Prints the first zone of REGION that has capacity for 1 TPU_MACHINE_TYPE now (Spot when TPU_SPOT=true),
# TPU_ZONE first. As cmd_probe: a throwaway COS VM in each zone that offers the machine type, deleted
# at once. About 1 minute of the VM when a zone has capacity, nothing when it is out of stock.
cmd_tpu_probe() {
  local name="${CLUSTER}-tpu-probe" model=() first zones zone out
  [[ "$TPU_SPOT" == "true" ]] && model=(--provisioning-model SPOT --instance-termination-action DELETE)
  first="$TPU_ZONE"
  [[ "$first" == "auto" ]] && first="$ZONE"
  zones="$(gcloud compute machine-types list --project "$PROJECT" --filter="name=$TPU_MACHINE_TYPE" \
      --format='value(zone)' | { grep "^${REGION}-" || true; } | sort \
    | awk -v z="$first" '$0 == z {print; next} {rest = rest $0 "\n"} END {printf "%s", rest}')"
  [[ -n "$zones" ]] || die "no zone of $REGION offers $TPU_MACHINE_TYPE"
  for zone in $zones; do
    if out="$(gcloud compute instances create "$name" --project "$PROJECT" --zone "$zone" \
        --machine-type "$TPU_MACHINE_TYPE" "${model[@]}" --maintenance-policy TERMINATE \
        --image-family cos-stable --image-project cos-cloud \
        --boot-disk-type pd-balanced --boot-disk-size 20GB --no-address --quiet 2>&1)"; then
      gcloud compute instances delete "$name" --project "$PROJECT" --zone "$zone" --quiet >/dev/null 2>&1 \
        || log "warning: delete the probe VM $name in $zone by hand"
      log "tpu-probe: $TPU_MACHINE_TYPE (spot=$TPU_SPOT) has capacity in $zone"
      printf '%s\n' "$zone"
      return 0
    fi
    case "$out" in
      *STOCKOUT*|*ZONE_RESOURCE_POOL_EXHAUSTED*|*"does not have enough resources"*) log "tpu-probe: $zone is out of stock" ;;
      *) die "tpu-probe in $zone: $(tail -n 3 <<<"$out")" ;;
    esac
  done
  die "no zone of $REGION has capacity for $TPU_MACHINE_TYPE (spot=$TPU_SPOT)"
}

cmd_filestore() {
  if [[ "$PEER" == "true" ]]; then
    use_cluster
    kubectl create namespace cedana-system --dry-run=client -o yaml | kubectl apply -f - >&2
    kubectl apply -f "$DIR/peer-nfs.yaml" >&2
    kubectl -n cedana-system rollout status deploy/cedana-nfs --timeout=180s >&2
    local nfs_ip
    nfs_ip="$(kubectl -n cedana-system get svc cedana-nfs -o jsonpath='{.spec.clusterIP}')"
    [[ -n "$nfs_ip" ]] || die "svc/cedana-nfs has no ClusterIP"
    log "Peer NFSv4 export: ${nfs_ip}:/export/csx"
    printf '%s\n' "$nfs_ip"
    return 0
  fi
  if ! gcloud filestore instances describe "$FILESTORE" --project "$PROJECT" --zone "$ZONE" >/dev/null 2>&1; then
    gcloud filestore instances create "$FILESTORE" --project "$PROJECT" --zone "$ZONE" \
      --tier "$FILESTORE_TIER" --file-share "name=${FILESTORE_SHARE},capacity=${FILESTORE_SIZE}" \
      --network "name=default"
  fi
  filestore_ip
}

# Applies the node shell of gke.sh check and check-tpu, and waits for its pods on the nodes that exist.
apply_node_shell() {
  kubectl apply -f "$DIR/node-shell.yaml"
  kubectl -n kube-system rollout status ds/singlomers-node-shell --timeout=300s
}

# The pod of the node shell on node $1, or nothing.
node_shell_pod() {
  kubectl -n kube-system get pod -l app=singlomers-node-shell --field-selector "spec.nodeName=$1" -o json \
    | jq -r '.items[0].metadata.name // empty'
}

cmd_gpu() {
  use_cluster
  kubectl create namespace gpu-operator --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply -f "$DIR/gpu-operator-quota.yaml"
  apply_node_shell
  helm repo add nvidia https://helm.ngc.nvidia.com/nvidia --force-update
  helm upgrade -i gpu-operator nvidia/gpu-operator -n gpu-operator --version v26.7.3 --wait \
    --timeout 15m -f "$DIR/gpu-operator-values.yaml"
  local deadline=$(($(date +%s) + 900))
  until [[ "$(gpu_node_json | jq -r '.status.allocatable["nvidia.com/gpu"] // "0"')" == "1" ]]; do
    (( $(date +%s) <= deadline )) || die "timed out waiting for 1 allocatable GPU"
    sleep 5
  done
  log "1 allocatable nvidia.com/gpu on the GPU node"
}

# Makes the TPU pool: TPU_MACHINE_TYPE on COS in TPU_ZONE, 0 nodes, autoscaling to 1, Spot when TPU_SPOT=true.
# --spot cannot change after creation, so a pool that exists stays as it is. When tpu-probe finds no
# capacity, no pool is made. An on-demand pool needs TPU_ON_DEMAND_APPROVED=true from the user.
cmd_tpu() {
  use_cluster
  if gcloud container node-pools describe "$TPU_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" >/dev/null 2>&1; then
    log "TPU pool $TPU_POOL exists"
  else
    local spot=() metric q zone
    if [[ "$TPU_SPOT" == "true" ]]; then
      spot=(--spot)
      metric="$TPU_SPOT_QUOTA_METRIC"
    else
      [[ "$TPU_ON_DEMAND_APPROVED" == "true" ]] || \
        die "TPU_SPOT=false makes an on-demand TPU pool at about 1.20 USD/h per node: the user must approve it (TPU_ON_DEMAND_APPROVED=true)"
      metric="$TPU_QUOTA_METRIC"
    fi
    q="$(quota_free "$metric")"
    [[ -n "$q" && "${q%.*}" -ge 1 ]] || die "$metric available in $REGION is ${q:-0} (need >= 1)"
    if [[ "$TPU_PROBE" == "true" ]]; then
      zone="$(cmd_tpu_probe)" || exit 1
    else
      [[ "$TPU_ZONE" != "auto" ]] || die "TPU_PROBE=false needs a TPU_ZONE"
      zone="$TPU_ZONE"
    fi
    [[ "$TPU_ZONE" == "auto" || "$zone" == "$TPU_ZONE" ]] || \
      die "$TPU_MACHINE_TYPE (spot=$TPU_SPOT) has capacity in $zone, not in TPU_ZONE=$TPU_ZONE: ask the user"
    gcloud container node-pools create "$TPU_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" \
      --node-locations "$zone" \
      --machine-type "$TPU_MACHINE_TYPE" \
      --image-type COS_CONTAINERD \
      "${spot[@]}" \
      --node-labels "$TPU_POOL_LABELS" \
      --num-nodes 0 --enable-autoscaling --total-min-nodes 0 --total-max-nodes "$TPU_MAX_NODES" --location-policy ANY \
      --disk-type pd-balanced --disk-size 100
  fi
  pool_contract "$TPU_POOL" "$TPU_POOL_LABELS" --total-min-nodes 0 --total-max-nodes "$TPU_MAX_NODES" --location-policy ANY
  if [[ -n "$TPU_SPOT_POOL" ]]; then
    if ! gcloud container node-pools describe "$TPU_SPOT_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" >/dev/null 2>&1; then
      local sq
      sq="$(quota_free "$TPU_SPOT_QUOTA_METRIC")"
      [[ -n "$sq" && "${sq%.*}" -ge 1 ]] || die "$TPU_SPOT_QUOTA_METRIC available in $REGION is ${sq:-0} (need >= 1)"
      [[ "$TPU_ZONE" != "auto" ]] || die "TPU_SPOT_POOL needs a TPU_ZONE"
      gcloud container node-pools create "$TPU_SPOT_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" \
        --node-locations "$TPU_ZONE" \
        --machine-type "$TPU_MACHINE_TYPE" \
        --image-type COS_CONTAINERD \
        --spot \
        --node-labels "$TPU_POOL_LABELS" \
        --num-nodes 0 --enable-autoscaling --total-min-nodes 0 --total-max-nodes "$TPU_SPOT_MAX_NODES" --location-policy ANY \
        --disk-type pd-balanced --disk-size 100
    fi
    pool_contract "$TPU_SPOT_POOL" "$TPU_POOL_LABELS" --total-min-nodes 0 --total-max-nodes "$TPU_SPOT_MAX_NODES" --location-policy ANY
  fi
  apply_node_shell
}

# Checks the node contract rows that a shell on the GPU node can see (rows 1-4, 8-11).
# Rows 5-7 need a GPU pod and a restore: work plan steps 8, 11 and 13 check them.
cmd_check() {
  use_cluster
  local node pod fail=0
  node="$(gpu_node_json | jq -r '.metadata.name // empty')"
  [[ -n "$node" ]] || die "no GPU node with cloud.google.com/gke-accelerator=$ACCELERATOR"
  if gpu_node_json | jq -e '.spec.taints[]? | select(.key=="nvidia.com/gpu" and .effect=="NoSchedule")' >/dev/null; then
    echo "PASS row11 taint nvidia.com/gpu:NoSchedule on $node"
  else
    echo "FAIL row11 no nvidia.com/gpu:NoSchedule taint on $node"; fail=1
  fi
  pod="$(node_shell_pod "$node")"
  [[ -n "$pod" ]] || die "no singlomers-node-shell pod on $node (run gke.sh gpu)"
  # shellcheck disable=SC2016 # expanded on the node, not here
  kubectl -n kube-system exec "$pod" -- nsenter -t 1 -m -u -i -n -- env CSX="$CSX_MOUNT_PATH" bash -c '
    fail=0
    row() { if eval "$2" >/dev/null 2>&1; then echo "PASS $1"; else echo "FAIL $1"; fail=1; fi; }
    . /etc/os-release
    row "row1 OS=$ID $VERSION_ID, writable /" "[[ \$ID == ubuntu ]] && touch /var/lib/.singlomers-rw && rm /var/lib/.singlomers-rw"
    row "row2 /etc/containerd/config.toml and containerd" "test -f /etc/containerd/config.toml && systemctl is-active --quiet containerd"
    row "row3 kubelet.service" "systemctl is-active --quiet kubelet"
    row "row8 /run/nvidia/driver libraries" "test -d /run/nvidia/driver/usr/lib/x86_64-linux-gnu"
    row "row9 /sbin/mount.nfs" "test -x /sbin/mount.nfs"
    row "row10 Filestore mounted at $CSX" "mountpoint -q \"\$CSX\""
    if /sbin/ldconfig -p | grep -q libcuda.so.1 && /sbin/ldconfig -p | grep -q libnvidia-ml.so.1; then
      echo "PASS row4 ldconfig libcuda.so.1 and libnvidia-ml.so.1"
    else
      echo "INFO row4 libcuda.so.1 not yet in host ldconfig (expected before cedana-helper runs)"
    fi
    exit "$fail"
  ' || fail=1
  return "$fail"
}

# Checks the rows of the TPU node contract (singlomer-tpu-gke.org): PASS or FAIL per row.
# Before gke.sh cedana, rows 1, 2, 3, 9 and 10 fail. Rows 6 and 7 need a running TPU worker:
# gke.sh verify-tpu checks them, so here they print INFO.
cmd_check_tpu() {
  use_cluster
  local node_json node fail=0 ns_sel ns sel phase
  node_json="$(tpu_node_json)"
  node="$(jq -r '.metadata.name // empty' <<<"$node_json")"
  [[ -n "$node" ]] || die "no TPU node with cloud.google.com/gke-tpu-accelerator=$TPU_ACCELERATOR (resize $TPU_POOL to 1 node)"
  if [[ "$(jq -r '.metadata.labels["cedana.ai/ready"] // ""' <<<"$node_json")" == "true" ]] && \
     ! jq -e '.spec.taints[]? | select(.key=="cedana.ai/not-ready")' <<<"$node_json" >/dev/null; then
    echo "PASS row1 cedana.ai/ready=true on $node"
  else
    echo "FAIL row1 no cedana.ai/ready=true on $node: the helper setup did not finish"; fail=1
  fi
  if [[ "$(jq -r '.status.allocatable["google.com/tpu"] // "0"' <<<"$node_json")" == "1" ]]; then
    echo "PASS row5 1 allocatable google.com/tpu on $node"
  else
    echo "FAIL row5 no allocatable google.com/tpu on $node"; fail=1
  fi
  for ns_sel in kube-system:app=singlomers-node-shell \
      cedana-system:app.kubernetes.io/component=helper cedana-system:app.kubernetes.io/component=csx; do
    ns="${ns_sel%%:*}" sel="${ns_sel#*:}"
    phase="$(kubectl -n "$ns" get pod -l "$sel" --field-selector "spec.nodeName=$node" -o json \
      | jq -r '.items[0].status.phase // empty')"
    if [[ "$phase" == "Running" ]]; then
      echo "PASS row9 $sel Running on $node"
    else
      echo "FAIL row9 $sel ${phase:-absent} on $node"; fail=1
    fi
  done
  echo "INFO row6 the worker opens the chip from the container: gke.sh verify-tpu checks it"
  echo "INFO row7 no stale /tmp/libtpu_lockfile in the container: gke.sh verify-tpu checks it"
  check_tpu_host "$node" || fail=1
  return "$fail"
}

# Checks the rows of the TPU node contract that a shell on the host of node $1 sees: rows 2-5, 8 and 10.
# Prints PASS or FAIL per row. Returns 1 when a row fails, or when the exec fails or passes 300 s.
# Row 4 asks for a registered rpc.statd (RPC program 100024), not for the systemd unit: on GKE the
# filestore-node pod of the Filestore CSI driver runs rpc.statd, and the nfs-mount init container of
# cedana-csx starts the unit only when no rpc.statd is there.
check_tpu_host() {
  local node="$1" pod
  pod="$(node_shell_pod "$node")"
  [[ -n "$pod" ]] || die "no singlomers-node-shell pod on $node (run gke.sh tpu)"
  # shellcheck disable=SC2016 # expanded on the node, not here
  timeout 300 kubectl -n kube-system exec "$pod" -- nsenter -t 1 -m -u -i -n -- \
      env CSX="$CSX_MOUNT_PATH" CEDANA_HOME=/home/kubernetes/bin/cedana bash -c '
    fail=0
    row() { if "$2" >/dev/null 2>&1; then echo "PASS $1"; else echo "FAIL $1"; fail=1; fi; }
    . /etc/os-release
    r2() { [[ $ID == cos ]] && "$CEDANA_HOME/bin/criu" check; }
    r3() {
      local major
      major="$(containerd --version | sed -nE "s/.* v?([0-9]+)\.[0-9]+.*/\1/p")"
      [[ -n $major ]] && (( major >= 2 )) && grep -qE "runtimes[.]\"?cedana\"?" /etc/containerd/config.toml
    }
    r4() { mountpoint -q "$CSX" && rpcinfo -p 127.0.0.1 | grep -qE "^ *100024 "; }
    r5() { test -c /dev/vfio/vfio && compgen -G "/dev/vfio/[0-9]*" >/dev/null; }
    r8() { grep -q "\[always\]" /sys/kernel/mm/transparent_hugepage/enabled; }
    r10() {
      local f
      for f in "$CEDANA_HOME/lib/libcedana-pjrt.so" "$CEDANA_HOME/bin/cedana-pjrt-worker"; do
        test -x "$f" && ! findmnt -no OPTIONS -T "$f" | grep -qw noexec || return 1
      done
    }
    row "row2 criu check on $ID $VERSION_ID" r2
    row "row3 containerd 2 and the runtime cedana" r3
    row "row4 Filestore at $CSX and rpc.statd registered" r4
    row "row5 /dev/vfio of the chip on the host" r5
    row "row8 transparent huge pages always" r8
    row "row10 libcedana-pjrt.so and cedana-pjrt-worker flat in $CEDANA_HOME/lib and bin, with exec" r10
    exit "$fail"
  '
}

# Installs cedana-token-factory, then cedana-helm with the alpha builds, and waits for the helper on
# the nodes that exist. CEDANA_URL and CEDANA_AUTH_TOKEN come from the caller (singlomers-serve/.env).
cmd_cedana() {
  : "${CEDANA_URL:?set CEDANA_URL}" "${CEDANA_AUTH_TOKEN:?set CEDANA_AUTH_TOKEN}"
  [[ -f "$CHARTS/cedana-token-factory/templates/peer-services.yaml" ]] || \
    die "CHARTS=$CHARTS is missing cedana-token-factory/templates/peer-services.yaml (use feat/multi-cluster-routing charts)"
  use_cluster
  local spoke_args=() switchyard_args=()
  if [[ -n "$SPOKE_IMAGE" ]]; then
    spoke_args=(--set spoke.image.repository="${SPOKE_IMAGE%@*}" --set spoke.image.digest="${SPOKE_IMAGE##*@}")
  else
    [[ -n "$SPOKE_TAG" ]] || die "set SPOKE_TAG to the cedana-token-factory-test commit tag, or SPOKE_SRC_IMAGE"
    spoke_args=(--set spoke.image.tag="$SPOKE_TAG")
  fi
  if [[ -n "$SWITCHYARD_IMAGE" ]]; then
    switchyard_args=(--set switchyard.image.repository="${SWITCHYARD_IMAGE%@*}" --set switchyard.image.digest="${SWITCHYARD_IMAGE##*@}")
  else
    [[ -n "$SWITCHYARD_TAG" ]] || die "set SWITCHYARD_TAG to the cedana-switchyard-test commit tag, or SWITCHYARD_SRC_IMAGE"
    switchyard_args=(--set switchyard.image.tag="$SWITCHYARD_TAG")
  fi
  [[ -n "$CEDANA_HELPER_TAG" ]] || die "set CEDANA_HELPER_TAG to the tag of the alpha cedana/cedana-helper-test"
  [[ -n "$CEDANA_CONTROLLER_TAG" ]] || die "set CEDANA_CONTROLLER_TAG to the commit tag of cedana/cedana-controller-test"
  [[ "$CSX_IMAGE_DIGEST" == sha256:* ]] || die "set CSX_IMAGE_DIGEST to the digest of cedana/cedana-csx-test with the COS paths"
  [[ "$PLUGINS_DIGEST" == sha256:* ]] || die "set PLUGINS_DIGEST to the digest that gke.sh image-plugins prints"
  local cid hub_args=() public_url_args=()
  cid="$(helm -n cedana-token-factory get values cedana-token-factory -o json 2>/dev/null | jq -r '.clusterId // empty' || true)"
  if [[ "$HUB_REPORTING" == "true" ]]; then
    [[ -n "$cid" ]] || cid="$(curl -fsS -X POST "${CEDANA_URL%/}/cluster" \
      -H "Authorization: Bearer $CEDANA_AUTH_TOKEN" -H "Content-Type: application/json" \
      -d "{\"cluster_name\":\"$CLUSTER\"}" | tr -d '"')"
    hub_args=(--set hub.url="$CEDANA_URL" --set hub.tokenSecret=tokenfactory-agent)
  else
    [[ -n "$cid" ]] || cid="$(python3 -c 'import uuid; print(uuid.uuid4())')"
    hub_args=(--set hub.url="" --set hub.tokenSecret="")
  fi
  [[ -n "$cid" ]] || die "no cluster id"
  log "cluster id: $cid (HUB_REPORTING=$HUB_REPORTING, PEER=$PEER)"
  if [[ -n "$GATEWAY_HOST" ]]; then
    public_url_args=(--set switchyard.publicURL="https://$GATEWAY_HOST")
  fi
  kubectl create namespace cedana-inference --dry-run=client -o yaml | kubectl apply -f -
  # Without Dynamo the spoke still watches DynamoGraphDeployment and exits when the CRD is absent.
  kubectl get crd dynamographdeployments.nvidia.com >/dev/null 2>&1 || kubectl apply -f "$DIR/dynamo-dgd-crd.yaml"
  # 1 prepull DaemonSet for each pool. --set of 1 item of a list replaces the whole list, so the
  # pools go in a file. Peers prepull only the default GPU image to warm the shared 7.8 GB base layer.
  local prepull="$WORKDIR/prepull-values.yaml" tpu_images="[]"
  [[ -n "$TPU_IMAGE_DIGEST" ]] && tpu_images="[$TPU_AR_IMAGE]"
  cat >"$prepull" <<PREPULL
enginePrepull:
  pools:
    - name: gpu
      images: [$AR_IMAGE]
      nodeSelector: {cloud.google.com/gke-accelerator: $ACCELERATOR}
      tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]
    - name: tpu
      images: $tpu_images
      nodeSelector: {cloud.google.com/gke-tpu-accelerator: $TPU_ACCELERATOR}
      tolerations: [{key: google.com/tpu, operator: Exists, effect: NoSchedule}]
PREPULL
  helm upgrade -i cedana-token-factory "$CHARTS/cedana-token-factory" \
    -n cedana-token-factory --create-namespace \
    -f "$CHARTS/cedana-token-factory/values-scale-to-zero.yaml" -f "$DIR/values-token-factory-gke.yaml" \
    -f "$prepull" \
    --set clusterId="$cid" --set agentToken="$CEDANA_AUTH_TOKEN" --set url="$CEDANA_URL" \
    "${spoke_args[@]}" "${switchyard_args[@]}" \
    --set spoke.singlomers.image="$AR_IMAGE" \
    "${public_url_args[@]}" \
    "${hub_args[@]}"
  kubectl -n cedana-token-factory rollout status deploy/tokenfactory --timeout=300s
  kubectl -n cedana-token-factory rollout status deploy/switchyard --timeout=300s
  # As templates/registry-secret.yaml: user = host of CEDANA_URL, password = the token, never printed.
  local reg_user="${CEDANA_URL#*://}"
  reg_user="${reg_user%%/*}"
  kubectl create namespace cedana-system --dry-run=client -o yaml | kubectl apply -f -
  kubectl -n cedana-system create secret docker-registry cedana-registry-gke --docker-server=registry.cedana.ai \
    --docker-username="$reg_user" --docker-password="$CEDANA_AUTH_TOKEN" --dry-run=client -o yaml \
    | kubectl apply -f - >/dev/null
  # Peers mount the in-cluster NFSv4 server on 100 GiB pd-balanced with csx.nfsVersion=4; home keeps Filestore.
  local nfs_server nfs_version_args=()
  if [[ "$PEER" == "true" ]]; then
    local nfs_ip
    nfs_ip="$(cmd_filestore)"
    nfs_server="${nfs_ip}:/export/csx"
    nfs_version_args=(--set csx.nfsVersion=4)
  else
    local fs_ip
    fs_ip="$(filestore_ip)"
    nfs_server="${fs_ip}:/${FILESTORE_SHARE}"
  fi
  local cedana_args=(-n cedana-system -f "$CHARTS/cedana-helm/values-token-factory.yaml" \
    -f "$CHARTS/cedana-helm/values-token-factory-scale-to-zero.yaml" -f "$DIR/values-cedana-gke.yaml" \
    --set config.clusterId="$cid" --set config.authToken="$CEDANA_AUTH_TOKEN" --set config.url="$CEDANA_URL" \
    --set csx.nfsServer="$nfs_server" "${nfs_version_args[@]}" \
    --set csx.nfsPath="$CSX_MOUNT_PATH" --set csx.image.tag="$CSX_IMAGE_TAG" --set csx.image.digest="$CSX_IMAGE_DIGEST" \
    --set daemonHelper.image.tag="$CEDANA_HELPER_TAG" --set controllerManager.manager.image.tag="$CEDANA_CONTROLLER_TAG" \
    --set config.pluginsImage.repository="${PLUGINS_AR_IMAGE%@*}" --set config.pluginsImage.digest="$PLUGINS_DIGEST")
  # Each image of the render comes from registry.cedana.ai or from Artifact Registry, and the plugins image is there.
  local render="$WORKDIR/cedana-render.yaml" bad
  helm template cedana "$CHARTS/cedana-helm" "${cedana_args[@]}" --no-hooks >"$render"
  bad="$(awk '$1 == "image:" {print $2} $1 == "-" && $2 == "image:" {print $3}' "$render" | tr -d '"' \
    | grep -vE "^(registry\.cedana\.ai/|${AR_REGION}-docker\.pkg\.dev/)" || true)"
  [[ -z "$bad" ]] || die "cedana-helm renders images outside registry.cedana.ai and Artifact Registry: $bad"
  grep -F "image: $PLUGINS_AR_IMAGE" "$render" >/dev/null || die "the render has no plugins image $PLUGINS_AR_IMAGE"
  helm upgrade -i cedana "$CHARTS/cedana-helm" --create-namespace "${cedana_args[@]}"
  # Before the pool contract, node-prep mounted Filestore on every node and the system node had
  # cedana.ai/ready. The mounts stay, and the csx init container finds them mounted.
  kubectl -n kube-system delete ds singlomers-node-prep --ignore-not-found
  kubectl label nodes -l '!cloud.google.com/gke-accelerator,!cloud.google.com/gke-tpu-accelerator,cedana.ai/ready=true' \
    cedana.ai/ready-
  kubectl -n cedana-system rollout status ds/cedana-helper --timeout=600s \
    || die "timed out after 600 s waiting for the cedana-helper DaemonSet on the nodes that exist"
  log "cedana-helper is ready on every node that exists"
}

cmd_gateway() {
  [[ "$PEER" != "true" ]] || die "peer clusters have no public Gateway (use gke.sh peer)"
  use_cluster
  gcloud compute addresses describe "$GATEWAY_IP_NAME" --global --project "$PROJECT" >/dev/null 2>&1 || \
    gcloud compute addresses create "$GATEWAY_IP_NAME" --global --project "$PROJECT"
  local ip
  ip="$(gcloud compute addresses describe "$GATEWAY_IP_NAME" --global --project "$PROJECT" --format='value(address)')"
  log "Gateway static IP: $ip  (set the DNS A record $GATEWAY_HOST -> $ip)"
  gcloud compute ssl-certificates describe "$GATEWAY_CERT_NAME" --global --project "$PROJECT" >/dev/null 2>&1 || \
    gcloud compute ssl-certificates create "$GATEWAY_CERT_NAME" --domains="$GATEWAY_HOST" --global --project "$PROJECT"
  sed -e "s|__GATEWAY_HOST__|$GATEWAY_HOST|g" -e "s|__GATEWAY_IP_NAME__|$GATEWAY_IP_NAME|g" \
      -e "s|__GATEWAY_CERT_NAME__|$GATEWAY_CERT_NAME|g" "$DIR/gateway.yaml" | kubectl apply -f -
  local deadline=$(($(date +%s) + 1800))
  until [[ "$(gcloud compute ssl-certificates describe "$GATEWAY_CERT_NAME" --global --project "$PROJECT" --format='value(managed.status)')" == "ACTIVE" ]] && \
        curl -fsS "https://${GATEWAY_HOST}/health" >/dev/null 2>&1; do
    (( $(date +%s) <= deadline )) || die "timed out waiting for ACTIVE cert and https://${GATEWAY_HOST}/health"
    sleep 15
  done
  log "https://${GATEWAY_HOST}/health answers 200"
}

# Makes the Artifact Registry repository, and lets the Compute Engine default service account of the nodes read it.
ar_repo() {
  gcloud artifacts repositories describe "$AR_REPO" --project "$PROJECT" --location "$AR_REGION" >/dev/null 2>&1 || \
    gcloud artifacts repositories create "$AR_REPO" --project "$PROJECT" --location "$AR_REGION" --repository-format docker
  gcloud auth configure-docker "${AR_REGION}-docker.pkg.dev" --quiet
  local sa
  sa="$(gcloud iam service-accounts list --project "$PROJECT" --filter='displayName:"Compute Engine default service account"' --format='value(email)')"
  [[ -n "$sa" ]] || die "no Compute Engine default service account in $PROJECT"
  gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" --project "$PROJECT" --location "$AR_REGION" \
    --member="serviceAccount:${sa}" --role="roles/artifactregistry.reader" >/dev/null
}

# Copies image $1, given by digest, to repository $2 with tag $3, and checks the digest there.
# imagetools create wraps a single-platform manifest in a new index, so the tag names another digest;
# the source manifest is in the repository by its own digest.
copy_by_digest() {
  local src="$1" dst_repo="$2" tag="$3" digest="${1##*@}" got
  [[ "$digest" == sha256:* ]] || die "$src is not an image by digest"
  docker buildx imagetools inspect "${dst_repo}@${digest}" >/dev/null 2>&1 || \
    docker buildx imagetools create --tag "${dst_repo}:${tag}" "$src"
  got="$(docker buildx imagetools inspect "${dst_repo}@${digest}" --raw | sha256sum | awk '{print "sha256:"$1}')"
  [[ "$got" == "$digest" ]] || die "copied digest $got != $digest"
}

cmd_image() {
  ar_repo
  copy_by_digest "$SRC_IMAGE" "${AR_IMAGE%@*}" cifm-v1-100m-data-v1-23m
  log "image: $AR_IMAGE"
}

# Copies the TPU image of Dockerfile.tpu and, when SPOKE_SRC_IMAGE is set, the spoke image.
cmd_image_tpu() {
  [[ -n "$TPU_IMAGE_DIGEST" ]] || die "set TPU_IMAGE_DIGEST to the digest of the TPU image of singlomers-serve"
  ar_repo
  copy_by_digest "$TPU_SRC_IMAGE" "${TPU_AR_IMAGE%@*}" cifm-v1-100m-data-v1-23m-tpu
  log "TPU image: $TPU_AR_IMAGE"
  if [[ -n "$SPOKE_SRC_IMAGE" ]]; then
    copy_by_digest "$SPOKE_SRC_IMAGE" "${SPOKE_IMAGE%@*}" "spoke-${SPOKE_SRC_IMAGE: -12}"
    log "spoke image: $SPOKE_IMAGE"
  fi
}

# Writes to the build context $2 the Dockerfile of the plugins image on the base image $1 (by digest)
# and the script of its criu-deps stage. COS has none of the shared libraries of criu (open question 48):
# a stage of ubuntu:22.04 (glibc 2.35; COS 129 has 2.36) copies each library that criu loads, but
# glibc, to /plugins/criu-deps, sets the RUNPATH of criu to $ORIGIN/../lib/criu-deps and the RUNPATH
# of each library to $ORIGIN (a RUNPATH applies only to the NEEDED entries of its own file), and fails
# when the libraries do not resolve in that layout. The helper installs criu to CEDANA_PLUGINS_BIN_DIR
# (/home/kubernetes/bin/cedana/bin on COS, /usr/local/bin on Ubuntu), so the libraries must be in
# criu-deps beside CEDANA_PLUGINS_LIB_DIR. Without them there, criu uses the host libraries, as before.
# The tpu files of the context directory tpu/ go flat in /plugins.
plugins_dockerfile() {
  local base="$1" ctx="$2"
  cat >"$ctx/criu-deps.sh" <<'EOF'
#!/bin/bash
# criu-deps.sh <dir>: <dir>/bin/criu gets its libraries in <dir>/lib/criu-deps.
# shellcheck disable=SC2016 # $ORIGIN is for the dynamic loader
set -euo pipefail
criu="$1/bin/criu" lib="$1/lib/criu-deps"
glibc='^(linux-vdso|libc|libpthread|libdl|libm|librt|libresolv|libutil|ld-linux-x86-64)\.so'
mkdir -p "$lib"
ldd "$criu" | awk '$2 == "=>" {print $1, $3}' | while read -r name path; do
  [[ $name =~ $glibc ]] && continue
  [[ $path == /* ]] || { echo "criu-deps: $name of criu is not in ubuntu:22.04" >&2; exit 1; }
  cp -L "$path" "$lib/$name"
  patchelf --set-rpath '$ORIGIN' "$lib/$name"
done
patchelf --set-rpath '$ORIGIN/../lib/criu-deps' "$criu"
ldd "$criu" | awk '$2 == "=>" {print $1, $3}' | while read -r name path; do
  [[ $name =~ $glibc || $(realpath -m "$path") == "$lib/$name" ]] && continue
  echo "criu-deps: $name of criu resolves to $path, not to $lib" >&2
  exit 1
done
ls "$lib"
EOF
  cat >"$ctx/Dockerfile" <<EOF
FROM ${base} AS base

FROM ubuntu:22.04 AS criu-deps
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \\
      libbsd0 libselinux1 libgnutls30 libprotobuf-c1 libnl-3-200 libnet1 patchelf >/dev/null \\
    && rm -rf /var/lib/apt/lists/*
COPY --from=base /plugins/criu /out/bin/criu
COPY criu-deps.sh /criu-deps.sh
RUN bash /criu-deps.sh /out

FROM base
COPY --from=criu-deps /out/bin/criu /plugins/criu
COPY --from=criu-deps /out/lib/criu-deps/ /plugins/criu-deps/
COPY tpu/ /plugins/
EOF
}

# Builds the plugins image of the alpha builds on hal and copies it by digest to Artifact Registry.
# scripts/plugins-image.sh of the cedana-marshal checkout MARSHAL pushes the base image to
# PLUGINS_STAGE_REPO. 1 more build adds the libraries of criu (plugins_dockerfile) and the 2 tpu files
# of the last green Push run of cedana-gpu PLUGINS_TPU_BRANCH, flat in /plugins.
# Prints PLUGINS_DIGEST=<digest> on stdout.
cmd_image_plugins() {
  : "${CEDANA_URL:?set CEDANA_URL}" "${CEDANA_AUTH_TOKEN:?set CEDANA_AUTH_TOKEN}"
  command -v gh >/dev/null || die "missing required tool: gh"
  [[ -x "$MARSHAL/scripts/plugins-image.sh" ]] || die "no scripts/plugins-image.sh in MARSHAL=$MARSHAL"
  local stamp base run_id ctx digest f
  stamp="alpha-$(date -u +%Y%m%d%H%M%S)"
  BUILD=alpha CEDANA_VERSION=feat/singlomer-tpu CONTAINERD_RUNTIME_VERSION=feat/singlomer-tpu \
    CRIU_VERSION=criu-dev GPU_VERSION=main STREAMER_VERSION=main \
    timeout 1800 "$MARSHAL/scripts/plugins-image.sh" "${PLUGINS_STAGE_REPO}:${stamp}-base"
  base="$(docker buildx imagetools inspect "${PLUGINS_STAGE_REPO}:${stamp}-base" --format '{{json .Manifest}}' | jq -r .digest)"
  [[ "$base" == sha256:* ]] || die "no digest for ${PLUGINS_STAGE_REPO}:${stamp}-base"
  run_id="$(timeout 60 gh run list --repo cedana/cedana-gpu --workflow push.yml --branch "$PLUGINS_TPU_BRANCH" \
    --status success --limit 1 --json databaseId --jq '.[0].databaseId // empty')"
  [[ -n "$run_id" ]] || die "no green Push run of cedana-gpu $PLUGINS_TPU_BRANCH: dispatch it first"
  ctx="$WORKDIR/plugins-tpu"
  rm -rf "${ctx:?}"
  mkdir -p "$ctx/tpu"
  timeout 600 gh run download "$run_id" --repo cedana/cedana-gpu --name tpu-amd64 --dir "$ctx/tpu"
  for f in libcedana-pjrt.so cedana-pjrt-worker; do
    [[ -s "$ctx/tpu/$f" ]] || die "artifact tpu-amd64 of run $run_id has no $f"
  done
  chmod 0755 "$ctx/tpu/libcedana-pjrt.so" "$ctx/tpu/cedana-pjrt-worker"
  plugins_dockerfile "${PLUGINS_STAGE_REPO}@${base}" "$ctx"
  timeout 900 docker buildx build --platform linux/amd64 --provenance=false \
    --label "org.opencontainers.image.description=cedana plugins alpha, criu-deps of ubuntu:22.04, tpu from cedana-gpu run ${run_id}" \
    -t "${PLUGINS_STAGE_REPO}:${stamp}" --push "$ctx"
  digest="$(docker buildx imagetools inspect "${PLUGINS_STAGE_REPO}:${stamp}" --format '{{json .Manifest}}' | jq -r .digest)"
  [[ "$digest" == sha256:* ]] || die "no digest for ${PLUGINS_STAGE_REPO}:${stamp}"
  ar_repo
  copy_by_digest "${PLUGINS_STAGE_REPO}@${digest}" "${PLUGINS_AR_IMAGE%@*}" "$stamp"
  log "plugins image: ${PLUGINS_AR_IMAGE%@*}@${digest}"
  printf 'PLUGINS_DIGEST=%s\n' "$digest"
}

# Runs a command with the Wasabi key of S3_ENV_FILE as AWS_* variables, in a subshell.
# The key is not echoed and not written to disk.
wasabi() {
  (
    set -a
    # shellcheck disable=SC1090 # the operator's env file
    . "$S3_ENV_FILE"
    set +a
    : "${S3_ACCESS_KEY_ID:?no S3_ACCESS_KEY_ID in $S3_ENV_FILE}" "${S3_SECRET_ACCESS_KEY:?no S3_SECRET_ACCESS_KEY in $S3_ENV_FILE}"
    AWS_ACCESS_KEY_ID="$S3_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$S3_SECRET_ACCESS_KEY" \
      AWS_ENDPOINT_URL="$S3_ENDPOINT" AWS_DEFAULT_REGION="$S3_REGION" "$@"
  )
}

cmd_store() {
  use_cluster
  local head
  head="$(wasabi aws s3api head-bucket --bucket "$S3_BUCKET" 2>&1 >/dev/null || true)"
  case "$head" in
    "") log "bucket $S3_BUCKET exists" ;;
    *404*|*NotFound*|*"Not Found"*) wasabi aws s3api create-bucket --bucket "$S3_BUCKET" >/dev/null; log "made bucket $S3_BUCKET" ;;
    *) die "bucket $S3_BUCKET: $head (another account may own the name)" ;;
  esac
  kubectl create namespace cedana-inference --dry-run=client -o yaml | kubectl apply -f -
  # shellcheck disable=SC2016 # expanded inside the wasabi subshell
  wasabi sh -c 'printf "[default]\naws_access_key_id = %s\naws_secret_access_key = %s\n" \
      "$AWS_ACCESS_KEY_ID" "$AWS_SECRET_ACCESS_KEY"' \
    | kubectl -n cedana-inference create secret generic singlomers-s3 \
        --from-file=credentials=/dev/stdin --dry-run=client -o yaml \
    | kubectl apply -f -
}

# Writes the manifest $1 of this directory to WORKDIR with its placeholders filled in, and prints its path.
render_manifest() {
  local src="$1" out="$WORKDIR/$(basename "$1")"
  [[ -f "$src" ]] || src="$DIR/$1"
  sed -e "s|__TPU_ACCELERATOR__|$TPU_ACCELERATOR|g" -e "s|__TPU_AR_IMAGE__|$TPU_AR_IMAGE|g" \
      -e "s|__ACCELERATOR__|$ACCELERATOR|g" -e "s|__S3_ENDPOINT__|$S3_ENDPOINT|g" -e "s|__S3_REGION__|$S3_REGION|g" \
      -e "s|__AR_REPOSITORY__|${AR_REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}|g" \
      -e "s|__PEER_DATA_CLASS__|$PEER_DATA_CLASS|g" \
      "$src" >"$out"
  printf '%s\n' "$out"
}

# Adds the aliases of the live Workload of manifest $1 to the Workload of the manifest, in place.
# An apply replaces the alias list, and on a cluster with more Models the live Workload has their
# aliases too: without this, gke.sh verify and verify-tpu would drop them.
merge_workload_aliases() {
  local manifest="$1" live merged
  live="$(kubectl get -f "$manifest" --ignore-not-found -o json 2>/dev/null \
    | jq -sc '[.[] | (.items // [.])[] | select(.kind == "Workload") | .spec.aliases[]?]')" || live='[]'
  # kubectl prints 1 JSON object per manifest object; the result is 1 List.
  merged="$(kubectl create --dry-run=client -f "$manifest" -o json \
    | jq -s --argjson live "${live:-[]}" '{apiVersion: "v1", kind: "List", items: [.[] | (.items // [.])[]
        | if .kind == "Workload" then .spec.aliases = ((.spec.aliases + $live) | unique) else . end]}')"
  printf '%s\n' "$merged" >"$manifest"
}

# Mints the Model of manifest $1 and checks a restore over https://$GATEWAY_HOST with scripts/mint-model.sh.
# --uri also sends the tissue by S3 URI through the Wasabi bucket.
verify_manifest() {
  [[ "$PEER" != "true" ]] || die "verify runs against the home public Gateway; use gke.sh weights on peers"
  use_cluster
  local src="$1" uri_args=() run=() tissue="${TISSUE:?set TISSUE to the golden .h5ad path}" manifest
  shift
  if [[ "${1:-}" == "--uri" ]]; then
    uri_args=(--uri "s3://${S3_BUCKET}/verify")
    run=(wasabi)
  fi
  manifest="$(render_manifest "$src")"
  merge_workload_aliases "$manifest"
  kubectl apply -f "$manifest"
  kubectl -n cedana-token-factory create serviceaccount singlomers-check --dry-run=client -o yaml | kubectl apply -f -
  for role in viewer admin; do
    kubectl create clusterrolebinding "singlomers-check-${role}" \
      --clusterrole="tokenfactory-${role}" --serviceaccount=cedana-token-factory:singlomers-check \
      --dry-run=client -o yaml | kubectl apply -f -
  done
  kubectl -n cedana-token-factory port-forward svc/tokenfactory 18090:8090 >/dev/null 2>&1 &
  VERIFY_PF_PID=$!
  SPOKE_URL="http://127.0.0.1:18090"
  SPOKE_TOKEN="$(kubectl -n cedana-token-factory create token singlomers-check --duration=2h)"
  export SPOKE_URL SPOKE_TOKEN
  sleep 2
  local key_json
  key_json="$(curl -fsS -X POST -H "Authorization: Bearer $SPOKE_TOKEN" "$SPOKE_URL/v1/workloads/cedana-inference/singlomers-check/keys")"
  VERIFY_KEY_ID="$(jq -r .id <<<"$key_json")"
  SWITCHYARD_URL="https://${GATEWAY_HOST}" INFERENCE_KEY="$(jq -r .key <<<"$key_json")" \
    "${run[@]}" "$DIR/../../scripts/mint-model.sh" "${uri_args[@]}" --park-after 1m "$manifest" "$tissue"
}

cmd_verify() { verify_manifest singlomers-gke.yaml "$@"; }

# Applies all 10 CIFM weight manifests (and singlomers-gke.yaml / singlomers-gke-tpu.yaml) using AR_REGION.
# On home (PEER != true), also copies missing images to AR_REGION and runs scripts/mint-weights.sh.
# On peers (PEER == true), applies the manifests without mint-weights.sh (peers mint on first cold start).
cmd_weights() {
  use_cluster
  local dst_repo="${AR_REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/singlomers-serve" manifest name src digest got
  mkdir -p "$WORKDIR/weights"
  if [[ "$PEER" != "true" ]]; then
    gcloud auth configure-docker "${AR_REGION}-docker.pkg.dev" --quiet
  fi
  for manifest in "$DIR"/weights/*.yaml; do
    name="$(basename "$manifest" .yaml)"
    if [[ "$PEER" != "true" ]]; then
      src="$(awk '/singlomers\.cedana\.ai\/source-image:/ {print $2; exit}' "$manifest")"
      digest="${src##*@}"
      docker buildx imagetools inspect "${dst_repo}@${digest}" >/dev/null 2>&1 || \
        docker buildx imagetools create --tag "${dst_repo}:${name}" "$src"
      got="$(docker buildx imagetools inspect "${dst_repo}@${digest}" --raw | sha256sum | awk '{print "sha256:"$1}')"
      [[ "$got" == "$digest" ]] || die "$name: copied digest $got != $digest"
    fi
    render_manifest "$manifest" >/dev/null
    cp "$WORKDIR/$name.yaml" "$WORKDIR/weights/$name.yaml"
    if [[ "$PEER" == "true" ]]; then
      kubectl apply -f "$WORKDIR/weights/$name.yaml"
    fi
  done
  local base_m tpu_m
  base_m="$(render_manifest singlomers-gke.yaml)"
  merge_workload_aliases "$base_m"
  kubectl apply -f "$base_m"
  if [[ -n "$TPU_IMAGE_DIGEST" ]]; then
    tpu_m="$(render_manifest singlomers-gke-tpu.yaml)"
    merge_workload_aliases "$tpu_m"
    kubectl apply -f "$tpu_m"
  fi
  if [[ "$PEER" == "true" ]]; then
    log "peer weights: applied 10 weight manifests and base manifests (skipped mint-weights.sh)"
    return 0
  fi
  kubectl -n cedana-token-factory create serviceaccount singlomers-check --dry-run=client -o yaml | kubectl apply -f -
  for role in viewer admin; do
    kubectl create clusterrolebinding "singlomers-check-${role}" \
      --clusterrole="tokenfactory-${role}" --serviceaccount=cedana-token-factory:singlomers-check \
      --dry-run=client -o yaml | kubectl apply -f -
  done
  kubectl -n cedana-token-factory port-forward svc/tokenfactory 18090:8090 >/dev/null 2>&1 &
  VERIFY_PF_PID=$!
  SPOKE_URL="http://127.0.0.1:18090"
  SPOKE_TOKEN="$(kubectl -n cedana-token-factory create token singlomers-check --duration=2h)"
  export SPOKE_URL SPOKE_TOKEN
  sleep 2
  local key_json
  key_json="$(curl -fsS -X POST -H "Authorization: Bearer $SPOKE_TOKEN" "$SPOKE_URL/v1/workloads/cedana-inference/singlomers-check/keys")"
  VERIFY_KEY_ID="$(jq -r .id <<<"$key_json")"
  INFERENCE_KEY="$(jq -r .key <<<"$key_json")" SWITCHYARD_URL="https://${GATEWAY_HOST}" \
    "$DIR/../../scripts/mint-weights.sh" "$@" "$WORKDIR/weights"
}

# Reserves 2 static regional internal IPs for a peer, enables VPC-global peerAccess restricted to
# home CIDRs, applies peer-workload.yaml, ensures a peer key, writes home Secrets, updates home
# spoke.peers + switchyard.peerKeys, and restarts home switchyard + tokenfactory.
cmd_peer() {
  if [[ "${1:-}" == "--check" ]]; then
    shift
    cmd_peer_check "$@"
    return
  fi
  [[ "$PEER" == "true" && -n "$PEER_NAME" ]] || die "run gke.sh peer with a peer region env (PEER=true, PEER_NAME=usw4|euw4)"
  local router_addr="${CLUSTER}-router-ip" sy_addr="${CLUSTER}-switchyard-ip"
  for addr in "$router_addr" "$sy_addr"; do
    gcloud compute addresses describe "$addr" --region "$REGION" --project "$PROJECT" >/dev/null 2>&1 || \
      gcloud compute addresses create "$addr" --region "$REGION" --subnet default --purpose GCE_ENDPOINT --project "$PROJECT"
  done
  local router_ip sy_ip home_pod_cidr home_subnet_cidr
  router_ip="$(gcloud compute addresses describe "$router_addr" --region "$REGION" --project "$PROJECT" --format='value(address)')"
  sy_ip="$(gcloud compute addresses describe "$sy_addr" --region "$REGION" --project "$PROJECT" --format='value(address)')"
  home_pod_cidr="$(gcloud container clusters describe "$HOME_CLUSTER" --zone "$HOME_ZONE" --project "$PROJECT" --format='value(clusterIpv4Cidr)')"
  home_subnet_cidr="$(gcloud compute networks subnets describe default --region "$HOME_REGION" --project "$PROJECT" --format='value(ipCidrRange)')"
  [[ -n "$router_ip" && -n "$sy_ip" && -n "$home_pod_cidr" && -n "$home_subnet_cidr" ]] || die "failed to resolve peer IPs or home CIDRs"
  log "peer $PEER_NAME: router=$router_ip switchyard=$sy_ip sourceRanges=[$home_subnet_cidr,$home_pod_cidr]"

  use_cluster "$CLUSTER" "$ZONE"
  local peer_vals="$WORKDIR/peer-access-${PEER_NAME}.yaml"
  cat >"$peer_vals" <<EOF
peerAccess:
  enabled: true
  routerIP: "$router_ip"
  switchyardIP: "$sy_ip"
  sourceRanges:
    - "$home_subnet_cidr"
    - "$home_pod_cidr"
EOF
  helm upgrade cedana-token-factory "$CHARTS/cedana-token-factory" -n cedana-token-factory --reuse-values -f "$peer_vals"
  local wl_manifest
  wl_manifest="$(render_manifest peer-workload.yaml)"
  kubectl apply -f "$wl_manifest"

  # Ensure a Workload key exists for peer-singlomers-tf on this peer cluster.
  local peer_key peer_gw_token
  peer_key="$(kubectl -n cedana-token-factory get secret tokenfactory-keys -o json 2>/dev/null \
    | jq -r '.data // {} | to_entries[] | select(.key | startswith("cedana-inference_peer-singlomers-tf_")) | .value' | head -n1 | base64 -d || true)"
  if [[ -z "$peer_key" ]]; then
    kubectl -n cedana-token-factory create serviceaccount singlomers-check --dry-run=client -o yaml | kubectl apply -f -
    for role in viewer admin; do
      kubectl create clusterrolebinding "singlomers-check-${role}" \
        --clusterrole="tokenfactory-${role}" --serviceaccount=cedana-token-factory:singlomers-check \
        --dry-run=client -o yaml | kubectl apply -f -
    done
    kubectl -n cedana-token-factory port-forward svc/tokenfactory 18091:8090 >/dev/null 2>&1 &
    local pf=$!
    sleep 3
    local tok
    tok="$(kubectl -n cedana-token-factory create token singlomers-check --duration=15m)"
    peer_key="$(curl -fsS -X POST -H "Authorization: Bearer $tok" "http://127.0.0.1:18091/v1/workloads/cedana-inference/peer-singlomers-tf/keys" | jq -r .key)"
    kill "$pf" 2>/dev/null || true
  fi
  peer_gw_token="$(kubectl -n cedana-token-factory get secret tokenfactory-gateway -o jsonpath='{.data.token}' | base64 -d)"
  [[ -n "$peer_key" && -n "$peer_gw_token" ]] || die "missing peer key or peer gateway token on $CLUSTER"

  # Write peer Secrets onto home cluster and merge this peer into home Helm values.
  use_cluster "$HOME_CLUSTER" "$HOME_ZONE"
  kubectl -n cedana-token-factory create secret generic "tokenfactory-peer-${PEER_NAME}" \
    --from-literal=gatewayToken="$peer_gw_token" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  kubectl -n cedana-token-factory create secret generic "switchyard-peer-${PEER_NAME}" \
    --from-literal=key="$peer_key" --dry-run=client -o yaml | kubectl apply -f - >/dev/null

  local cur_vals="$WORKDIR/home-cur.json" next_vals="$WORKDIR/home-peers.yaml"
  helm -n cedana-token-factory get values cedana-token-factory -o json >"$cur_vals"
  python3 - "$cur_vals" "$next_vals" "$PEER_NAME" "http://${router_ip}:8090" "http://${sy_ip}:4000" "$PEER_DATA_CLASSES" <<'PY'
import json, sys
cur_path, out_path, name, router_url, sy_url, dc_csv = sys.argv[1:7]
data = json.load(open(cur_path))
dcs = [x.strip() for x in dc_csv.split(",") if x.strip()]
peers = [p for p in (data.get("spoke", {}).get("peers") or []) if p.get("name") != name]
peers.append({
    "name": name,
    "routerURL": router_url,
    "switchyardURL": sy_url,
    "gatewayTokenSecret": {"name": f"tokenfactory-peer-{name}", "key": "gatewayToken"},
    "dataClasses": dcs,
})
order = {"usw4": 0, "euw4": 1}
peers.sort(key=lambda p: (order.get(p["name"], 99), p["name"]))
keys = [{"name": p["name"], "secret": {"name": f"switchyard-peer-{p['name']}", "key": "key"}} for p in peers]
out = {"spoke": {"peers": peers}, "switchyard": {"peerKeys": keys}}
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
PY
  helm upgrade cedana-token-factory "$CHARTS/cedana-token-factory" -n cedana-token-factory --reuse-values -f "$next_vals"
  kubectl -n cedana-token-factory rollout restart deploy/switchyard deploy/tokenfactory
  kubectl -n cedana-token-factory rollout status deploy/tokenfactory --timeout=300s
  kubectl -n cedana-token-factory rollout status deploy/switchyard --timeout=300s
  log "peer $PEER_NAME wired into $HOME_CLUSTER"
}

# Compares spoke, Switchyard, cedana-helper and cedana-csx image pins plus static Model specDigests
# across home (singlomers-tf) and both peers (singlomers-usw4, singlomers-euw4). Exits 0 only when
# every cluster matches home.
cmd_peer_check() {
  local base_pins="" base_digests="" rc=0 envfile f
  for envfile in "" "$DIR/regions/us-west4.env" "$DIR/regions/europe-west4.env"; do
    local tag="home"
    [[ -n "$envfile" ]] && tag="$(basename "$envfile" .env)"
    (
      GKE_TMP_KUBECONFIG=""
      if [[ -n "$envfile" ]]; then
        set -a
        # shellcheck disable=SC1090
        . "$envfile"
        set +a
      else
        CLUSTER="$HOME_CLUSTER"
        ZONE="$HOME_ZONE"
      fi
      use_cluster "$CLUSTER" "$ZONE"
      local pins gw_tok pf digests imgs
      pins="$(kubectl -n cedana-token-factory get deploy tokenfactory switchyard -o jsonpath='{range .items[*]}{.metadata.name}={.spec.template.spec.containers[0].image}{" "}{end}'; \
              kubectl -n cedana-system get ds cedana-helper cedana-csx -o jsonpath='{range .items[*]}{.metadata.name}={.spec.template.spec.containers[0].image}{" "}{end}')"
      gw_tok="$(kubectl -n cedana-token-factory get secret tokenfactory-gateway -o jsonpath='{.data.token}' | base64 -d)"
      kubectl -n cedana-token-factory port-forward svc/tokenfactory 18190:8090 >/dev/null 2>&1 &
      pf=$!
      trap 'kill "$pf" 2>/dev/null || true; [[ -z "$GKE_TMP_KUBECONFIG" ]] || rm -f "$GKE_TMP_KUBECONFIG"' EXIT
      sleep 2
      digests="$(curl -fsS -H "Authorization: Bearer $gw_tok" http://127.0.0.1:18190/v1/router/routes \
        | jq -r '[.routes[].targets[] | select((.cluster == null or .cluster == "") and (.model | contains("/ft-") | not)) | "\(.model)=\(.specDigest)"] | unique | join(",")')"
      imgs="$(kubectl -n cedana-inference get models.tokenfactory.cedana.ai -o json \
        | jq -r '[.items[] | select(.metadata.name | startswith("ft-") | not) | "\(.metadata.name)=\(.spec.image // "")"] | sort | join(",")')"
      printf '%s\tpins=%s\tdigests=%s\timages=%s\n' "$CLUSTER" "$pins" "$digests" "$imgs"
    ) >"$WORKDIR/check-${tag}.out"
  done
  base_pins="$(cut -f2 "$WORKDIR/check-home.out")"
  base_digests="$(cut -f3 "$WORKDIR/check-home.out")"
  for f in "$WORKDIR/check-home.out" "$WORKDIR/check-us-west4.out" "$WORKDIR/check-europe-west4.out"; do
    cat "$f"
    if [[ "$(cut -f2 "$f")" != "$base_pins" ]]; then
      log "MISMATCH pins in $(cut -f1 "$f")"
      rc=1
    fi
    if [[ "$(cut -f3 "$f")" != "$base_digests" ]]; then
      log "MISMATCH digests in $(cut -f1 "$f")"
      rc=1
    fi
  done
  return "$rc"
}

# Resizes the TPU pool to 1 node when it has none, and waits up to TPU_UP_TIMEOUT seconds (900)
# for the node to have cedana.ai/ready=true. With --grow-pools a request wakes a Model at 0 TPU nodes
# itself (scale-to-zero.org); this adds the node ahead of the request, so the wake skips the boot.
cmd_tpu_up() {
  use_cluster
  local start=$SECONDS deadline=$((SECONDS + ${TPU_UP_TIMEOUT:-900})) node_json
  if [[ -z "$(tpu_node_json)" ]]; then
    gcloud container clusters resize "$CLUSTER" --project "$PROJECT" --location "$ZONE" \
      --node-pool "$TPU_POOL" --num-nodes 1 --quiet
    log "tpu-up: resize call returned after $((SECONDS - start)) s"
  fi
  while ((SECONDS < deadline)); do
    node_json="$(tpu_node_json)"
    if [[ "$(jq -r '.metadata.labels["cedana.ai/ready"] // ""' <<<"$node_json")" == "true" ]]; then
      log "tpu-up: $(jq -r .metadata.name <<<"$node_json") has cedana.ai/ready after $((SECONDS - start)) s"
      return 0
    fi
    sleep 10
  done
  die "tpu-up: no TPU node with cedana.ai/ready=true after ${TPU_UP_TIMEOUT:-900} s"
}

# The TPU Model cifm-v1-100m-data-v1-23m-tpu in its own Policy singlomers-tpu.
cmd_verify_tpu() {
  [[ -n "$TPU_IMAGE_DIGEST" ]] || die "set TPU_IMAGE_DIGEST to the digest that gke.sh image-tpu copied"
  cmd_tpu_up
  verify_manifest singlomers-gke-tpu.yaml "$@"
}

# Sets the GPU pool and the TPU pool to 0 nodes. A pool that does not exist is skipped.
cmd_park() {
  local pool
  for pool in "$GPU_POOL" "$TPU_POOL" "$TPU_SPOT_POOL"; do
    [[ -n "$pool" ]] || continue
    if gcloud container node-pools describe "$pool" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" >/dev/null 2>&1; then
      gcloud container clusters resize "$CLUSTER" --project "$PROJECT" --location "$ZONE" \
        --node-pool "$pool" --num-nodes 0 --quiet
    else
      log "park: no node pool $pool"
    fi
  done
}

cmd_down() {
  use_cluster
  if [[ "$PEER" == "true" ]]; then
    local pv_name
    pv_name="$(kubectl -n cedana-system get pvc cedana-nfs-data -o jsonpath='{.spec.volumeName}' 2>/dev/null || true)"
    kubectl -n cedana-system delete deploy/cedana-nfs --ignore-not-found --wait=true || true
    kubectl -n cedana-system wait --for=delete pod -l app=cedana-nfs --timeout=120s 2>/dev/null || true
    kubectl -n cedana-system delete pvc/cedana-nfs-data --ignore-not-found --wait=true || true
    if [[ -n "$pv_name" ]]; then
      kubectl wait --for=delete "pv/$pv_name" --timeout=180s 2>/dev/null || true
    fi
    gcloud compute addresses delete "${CLUSTER}-router-ip" "${CLUSTER}-switchyard-ip" --region "$REGION" --project "$PROJECT" --quiet 2>/dev/null || true
  else
    kubectl delete -f "$DIR/gateway.yaml" --ignore-not-found 2>/dev/null || true
  fi
  helm -n cedana-system uninstall cedana --wait 2>/dev/null || true
  helm -n cedana-token-factory uninstall cedana-token-factory --wait 2>/dev/null || true
  gcloud container clusters delete "$CLUSTER" --project "$PROJECT" --location "$ZONE" --quiet || true
  if [[ "$PEER" != "true" ]]; then
    gcloud compute ssl-certificates delete "$GATEWAY_CERT_NAME" --global --project "$PROJECT" --quiet || true
    gcloud compute addresses delete "$GATEWAY_IP_NAME" --global --project "$PROJECT" --quiet || true
    gcloud filestore instances delete "$FILESTORE" --project "$PROJECT" --zone "$ZONE" --quiet || true
  fi
  # Clusters of other regions pull from this repository: only the cluster of its region deletes it.
  if [[ "$AR_REGION" == "$REGION" ]]; then
    gcloud artifacts repositories delete "$AR_REPO" --project "$PROJECT" --location "$AR_REGION" --quiet || true
  fi
  log "kept: the Wasabi bucket $S3_BUCKET and the Cedana hub registration (if HUB_REPORTING=true)"
}

usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}" >&2; exit 2; }

main() {
  local sub="${1:-}"
  [[ -n "$sub" ]] || usage
  shift
  local fn="cmd_${sub//-/_}"
  declare -F "$fn" >/dev/null || usage
  "$fn" "$@"
}

main "$@"
