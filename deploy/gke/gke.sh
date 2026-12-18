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
  [[ -n "$GPU_QUOTA_METRIC" ]] || die "set GPU_QUOTA_METRIC for ACCELERATOR=$ACCELERATOR"
  local q_gpu
  q_gpu="$(gcloud compute regions describe "$REGION" --project "$PROJECT" --format=json \
    | jq -r --arg m "$GPU_QUOTA_METRIC" '.quotas[] | select(.metric==$m) | (.limit - .usage)')"
  [[ -n "$q_gpu" && "${q_gpu%.*}" -ge 1 ]] || die "$GPU_QUOTA_METRIC available in $REGION is ${q_gpu:-0} (need >= 1)"
  [[ -n "$SPOKE_TAG" && -n "$SWITCHYARD_TAG" ]] || log "warning: SPOKE_TAG and SWITCHYARD_TAG are needed by gke.sh cedana"
  log "Cost estimate ($REGION): ~${USD_PER_HOUR} USD/h with 1 $MACHINE_TYPE ($ACCELERATOR); ~10-11 USD/day after park."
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
    local spot=()
    [[ "$GPU_SPOT" == "true" ]] && spot=(--spot)
    if [[ "$GPU_ZONE" == "auto" ]]; then
      GPU_ZONE="$(cmd_probe)" || exit 1
    fi
    gcloud container node-pools create "$GPU_POOL" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" "${spot[@]}" \
      --machine-type "$MACHINE_TYPE" --node-locations "$GPU_ZONE" \
      --accelerator "type=${ACCELERATOR},count=1,gpu-driver-version=disabled" \
      --image-type UBUNTU_CONTAINERD \
      --node-labels gke-no-default-nvidia-gpu-device-plugin=true \
      --disk-type pd-ssd --disk-size 200 --num-nodes 1
  fi
  # Autoscaling on-demand e2-highmem-4 CPU Job pool (0..4 nodes, designs/web-runtime.org, Q28).
  local cpu_pool="${CPU_JOB_POOL:-cpu-jobs}"
  if ! gcloud container node-pools describe "$cpu_pool" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" >/dev/null 2>&1; then
    gcloud container node-pools create "$cpu_pool" --project "$PROJECT" --cluster "$CLUSTER" --location "$ZONE" \
      --machine-type e2-highmem-4 --disk-type pd-balanced --disk-size 100 \
      --image-type UBUNTU_CONTAINERD \
      --enable-autoscaling --min-nodes 0 --max-nodes 4 --num-nodes 0 \
      --node-labels workload=singlomers-cpu-jobs
  fi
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

cmd_filestore() {
  if ! gcloud filestore instances describe "$FILESTORE" --project "$PROJECT" --zone "$ZONE" >/dev/null 2>&1; then
    gcloud filestore instances create "$FILESTORE" --project "$PROJECT" --zone "$ZONE" \
      --tier "$FILESTORE_TIER" --file-share "name=${FILESTORE_SHARE},capacity=${FILESTORE_SIZE}" \
      --network "name=default"
  fi
  filestore_ip
}

cmd_gpu() {
  local fs_ip
  fs_ip="$(filestore_ip)"
  kubectl create namespace gpu-operator --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply -f "$DIR/gpu-operator-quota.yaml"
  sed -e "s|__FILESTORE_EXPORT__|${fs_ip}:/${FILESTORE_SHARE}|g" \
      -e "s|__CSX_MOUNT_PATH__|$CSX_MOUNT_PATH|g" "$DIR/node-prep.yaml" | kubectl apply -f -
  kubectl -n kube-system rollout status ds/singlomers-node-prep --timeout=300s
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

# Checks the node contract rows that a shell on the GPU node can see (rows 1-4, 8-11).
# Rows 5-7 need a GPU pod and a restore: work plan steps 8, 11 and 13 check them.
cmd_check() {
  local node pod fail=0
  node="$(gpu_node_json | jq -r '.metadata.name // empty')"
  [[ -n "$node" ]] || die "no GPU node with cloud.google.com/gke-accelerator=$ACCELERATOR"
  if gpu_node_json | jq -e '.spec.taints[]? | select(.key=="nvidia.com/gpu" and .effect=="NoSchedule")' >/dev/null; then
    echo "PASS row11 taint nvidia.com/gpu:NoSchedule on $node"
  else
    echo "FAIL row11 no nvidia.com/gpu:NoSchedule taint on $node"; fail=1
  fi
  pod="$(kubectl -n kube-system get pod -l app=singlomers-node-prep --field-selector "spec.nodeName=$node" \
    -o jsonpath='{.items[0].metadata.name}')"
  [[ -n "$pod" ]] || die "no singlomers-node-prep pod on $node (run gke.sh gpu)"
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

# Installs cedana-token-factory, then cedana-helm, and waits for the GPU node to be ready.
# CEDANA_URL and CEDANA_AUTH_TOKEN come from the caller (singlomers-serve/.env).
cmd_cedana() {
  : "${CEDANA_URL:?set CEDANA_URL}" "${CEDANA_AUTH_TOKEN:?set CEDANA_AUTH_TOKEN}"
  [[ -n "$SPOKE_TAG" ]] || die "set SPOKE_TAG to the cedana-token-factory-test commit tag"
  [[ -n "$SWITCHYARD_TAG" ]] || die "set SWITCHYARD_TAG to the cedana-switchyard-test commit tag"
  local cid hub_args=()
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
  log "cluster id: $cid (HUB_REPORTING=$HUB_REPORTING)"
  kubectl create namespace cedana-inference --dry-run=client -o yaml | kubectl apply -f -
  # Without Dynamo the spoke still watches DynamoGraphDeployment and exits when the CRD is absent.
  kubectl get crd dynamographdeployments.nvidia.com >/dev/null 2>&1 || kubectl apply -f "$DIR/dynamo-dgd-crd.yaml"
  helm upgrade -i cedana-token-factory "$CHARTS/cedana-token-factory" \
    -n cedana-token-factory --create-namespace -f "$DIR/values-token-factory-gke.yaml" \
    --set clusterId="$cid" --set agentToken="$CEDANA_AUTH_TOKEN" --set url="$CEDANA_URL" \
    --set spoke.image.tag="$SPOKE_TAG" --set switchyard.image.tag="$SWITCHYARD_TAG" \
    --set spoke.singlomers.image="$AR_IMAGE" --set "enginePrepull.images={$AR_IMAGE}" \
    --set "enginePrepull.nodeSelector.cloud\.google\.com/gke-accelerator=$ACCELERATOR" \
    --set switchyard.publicURL="https://$GATEWAY_HOST" \
    "${hub_args[@]}"
  kubectl -n cedana-token-factory rollout status deploy/tokenfactory --timeout=300s
  kubectl -n cedana-token-factory rollout status deploy/switchyard --timeout=300s
  helm upgrade -i cedana "$CHARTS/cedana-helm" -n cedana-system --create-namespace \
    -f "$CHARTS/cedana-helm/values-token-factory.yaml" \
    -f "$DIR/values-cedana-gke.yaml" \
    --set config.clusterId="$cid" --set config.authToken="$CEDANA_AUTH_TOKEN" --set config.url="$CEDANA_URL" \
    --set csx.nfsPath="$CSX_MOUNT_PATH"
  local deadline=$(($(date +%s) + 600))
  until [[ "$(gpu_node_json | jq -r '.metadata.labels["cedana.ai/ready"] // ""')" == "true" ]] && \
        ! gpu_node_json | jq -e '.spec.taints[]? | select(.key=="cedana.ai/not-ready")' >/dev/null; do
    (( $(date +%s) <= deadline )) || die "timed out waiting for cedana.ai/ready=true on GPU node"
    sleep 5
  done
  log "GPU node is cedana.ai/ready=true"
}

cmd_gateway() {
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

cmd_image() {
  gcloud artifacts repositories describe "$AR_REPO" --project "$PROJECT" --location "$REGION" >/dev/null 2>&1 || \
    gcloud artifacts repositories create "$AR_REPO" --project "$PROJECT" --location "$REGION" --repository-format docker
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
  local dst_repo="${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/singlomers-serve"
  # imagetools create wraps a single-platform manifest in a new index, so the tag names
  # another digest; the source manifest is in the repository by its own digest.
  docker buildx imagetools inspect "${dst_repo}@${IMAGE_DIGEST}" >/dev/null 2>&1 || \
    docker buildx imagetools create --tag "${dst_repo}:cifm-v1-100m-data-v1-23m" "$SRC_IMAGE"
  local got
  got="$(docker buildx imagetools inspect "${dst_repo}@${IMAGE_DIGEST}" --raw | sha256sum | awk '{print "sha256:"$1}')"
  [[ "$got" == "$IMAGE_DIGEST" ]] || die "copied digest $got != $IMAGE_DIGEST"
  local sa
  sa="$(gcloud iam service-accounts list --project "$PROJECT" --filter='displayName:"Compute Engine default service account"' --format='value(email)')"
  [[ -n "$sa" ]] || die "no Compute Engine default service account in $PROJECT"
  gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" --project "$PROJECT" --location "$REGION" \
    --member="serviceAccount:${sa}" --role="roles/artifactregistry.reader" >/dev/null
  log "image: $AR_IMAGE"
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

# Revokes the temporary Workload key of cmd_verify and stops its port-forward, however the run ends.
VERIFY_KEY_ID=""
VERIFY_PF_PID=""
verify_cleanup() {
  if [[ -n "$VERIFY_KEY_ID" ]]; then
    curl -sf -X DELETE -H "Authorization: Bearer $SPOKE_TOKEN" \
      "$SPOKE_URL/v1/workloads/cedana-inference/singlomers-check/keys/$VERIFY_KEY_ID" >/dev/null \
      || log "warning: could not revoke key $VERIFY_KEY_ID of Workload singlomers-check"
  fi
  [[ -z "$VERIFY_PF_PID" ]] || kill "$VERIFY_PF_PID" 2>/dev/null || true
}

# Mints the model and checks a restore over https://$GATEWAY_HOST with scripts/mint-model.sh.
# --uri also sends the tissue by S3 URI through the Wasabi bucket.
cmd_verify() {
  local uri_args=() run=() tissue="${TISSUE:?set TISSUE to the golden .h5ad path}"
  if [[ "${1:-}" == "--uri" ]]; then
    uri_args=(--uri "s3://${S3_BUCKET}/verify")
    run=(wasabi)
  fi
  sed -e "s|__ACCELERATOR__|$ACCELERATOR|g" -e "s|__S3_ENDPOINT__|$S3_ENDPOINT|g" -e "s|__S3_REGION__|$S3_REGION|g" \
    "$DIR/singlomers-gke.yaml" >"$WORKDIR/manifest.yaml"
  kubectl apply -f "$WORKDIR/manifest.yaml"
  kubectl -n cedana-token-factory create serviceaccount singlomers-check --dry-run=client -o yaml | kubectl apply -f -
  for role in viewer admin; do
    kubectl create clusterrolebinding "singlomers-check-${role}" \
      --clusterrole="tokenfactory-${role}" --serviceaccount=cedana-token-factory:singlomers-check \
      --dry-run=client -o yaml | kubectl apply -f -
  done
  # An EXIT trap, not RETURN: set -e leaves the shell without a RETURN when mint-model.sh fails.
  trap verify_cleanup EXIT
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
    "${run[@]}" "$DIR/../../scripts/mint-model.sh" "${uri_args[@]}" --park-after 1m "$WORKDIR/manifest.yaml" "$tissue"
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
