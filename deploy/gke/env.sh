#!/usr/bin/env bash
# Non-secret configuration for the GKE Token Factory deploy of singlomers-serve.
# Override any variable in the caller's environment before running gke.sh.
# Secrets (CEDANA_AUTH_TOKEN, the Wasabi key) never go in this file.

: "${PROJECT:?set PROJECT to the Google Cloud project id}"
export PEER="${PEER:-false}"
export PEER_NAME="${PEER_NAME:-}"
export PEER_DATA_CLASS="${PEER_DATA_CLASS:-internal}"
export PEER_DATA_CLASSES="${PEER_DATA_CLASSES:-public,internal}"
export HOME_CLUSTER="${HOME_CLUSTER:-singlomers-tf}"
export HOME_ZONE="${HOME_ZONE:-us-central1-a}"
export HOME_REGION="${HOME_REGION:-us-central1}"
export SYSTEM_MACHINE_TYPE="${SYSTEM_MACHINE_TYPE:-e2-standard-4}"
if [[ "$PEER" != "true" ]]; then
  : "${GATEWAY_HOST:?set GATEWAY_HOST to the public DNS hostname for Switchyard}"
else
  export GATEWAY_HOST="${GATEWAY_HOST:-}"
fi

export REGION="${REGION:-us-central1}"
export ZONE="${ZONE:-us-central1-a}"
export CLUSTER="${CLUSTER:-singlomers-tf}"
# true: a new cluster runs GKE Dataplane V2 (eBPF) instead of kube-proxy. kube-proxy on GKE
# updates Service rules at most every 10 s (--iptables-min-sync-period=10s), so a woken
# worker's Service refuses connections for up to 10 s; Dataplane V2 updates them as endpoints change.
# Off by default: no Cedana dump or restore has run on a Dataplane V2 cluster, and Switchyard's
# 20 s retry covers the 10 s. Only cluster creation reads it.
export DATAPLANE_V2="${DATAPLANE_V2:-false}"
# Empty: no GPU pool (a TPU-only cluster); unset: a2-ultra-pool.
export GPU_POOL="${GPU_POOL-a2-ultra-pool}"
# The zone of the GPU node: another zone of REGION when ZONE has no GPU capacity
# (ZONE_RESOURCE_POOL_EXHAUSTED). Filestore in ZONE is reachable from every zone of the region.
# auto: gke.sh cluster runs gke.sh probe and uses the first zone with capacity.
export GPU_ZONE="${GPU_ZONE:-$ZONE}"
# true: the GPU node is a Spot VM (about 35% of the on-demand price; Google can reclaim it).
export GPU_SPOT="${GPU_SPOT:-false}"
# The most nodes the autoscaler adds to the GPU pool; it grows from and shrinks to 0 nodes.
export GPU_MAX_NODES="${GPU_MAX_NODES:-1}"
export MACHINE_TYPE="${MACHINE_TYPE:-a2-ultragpu-1g}"
export ACCELERATOR="${ACCELERATOR:-nvidia-a100-80gb}"
# The regional quota of the GPU and the list price per hour of the whole deploy with the GPU node up.
# A project with no A100 80 GB quota can use MACHINE_TYPE=a2-highgpu-1g ACCELERATOR=nvidia-tesla-a100.
case "$ACCELERATOR" in
  nvidia-a100-80gb) _quota=NVIDIA_A100_80GB_GPUS _usd_hour=5.55 ;;
  nvidia-tesla-a100) _quota=NVIDIA_A100_GPUS _usd_hour=4.17 ;;
  nvidia-l4) _quota=NVIDIA_L4_GPUS _usd_hour=1.35 ;;
  *) _quota="" _usd_hour="?" ;;
esac
export GPU_QUOTA_METRIC="${GPU_QUOTA_METRIC:-$_quota}"
export USD_PER_HOUR="${USD_PER_HOUR:-$_usd_hour}"
unset _quota _usd_hour

# The TPU pool: 1 TPU v5e chip, topology 1x1, on Container-Optimized OS. GKE has no Ubuntu image for TPUs.
export TPU_POOL="${TPU_POOL:-tpu-v5e-pool}"
export TPU_MACHINE_TYPE="${TPU_MACHINE_TYPE:-ct5lp-hightpu-1t}"
# The value of the node label cloud.google.com/gke-tpu-accelerator.
export TPU_ACCELERATOR="${TPU_ACCELERATOR:-tpu-v5-lite-podslice}"
# The zone of the TPU pool. auto: gke.sh tpu uses the first zone that gke.sh tpu-probe finds.
export TPU_ZONE="${TPU_ZONE:-$ZONE}"
# true: a Spot TPU node. false: on demand at about 1.20 USD/h while the node runs. gke.sh tpu makes
# an on-demand pool only with TPU_ON_DEMAND_APPROVED=true, which only the user sets.
export TPU_SPOT="${TPU_SPOT:-true}"
export TPU_ON_DEMAND_APPROVED="${TPU_ON_DEMAND_APPROVED:-false}"
# A second TPU pool of Spot nodes beside TPU_POOL, the same machine type, labels and taint; empty: none.
# The autoscaler adds a node to whichever pool has capacity.
export TPU_SPOT_POOL="${TPU_SPOT_POOL:-}"
# The most nodes the autoscaler adds to the TPU pools; they grow from and shrink to 0 nodes.
export TPU_MAX_NODES="${TPU_MAX_NODES:-1}"
export TPU_SPOT_MAX_NODES="${TPU_SPOT_MAX_NODES:-1}"
# false: gke.sh tpu makes the pools in TPU_ZONE without a probe VM. A pool at 0 nodes needs no capacity.
export TPU_PROBE="${TPU_PROBE:-true}"
# The regional Compute Engine quotas of TPU v5e chips, Spot and on demand.
export TPU_SPOT_QUOTA_METRIC="${TPU_SPOT_QUOTA_METRIC:-PREEMPTIBLE_TPU_LITE_PODSLICE_V5}"
export TPU_QUOTA_METRIC="${TPU_QUOTA_METRIC:-TPU_LITE_PODSLICE_V5}"

export FILESTORE="${FILESTORE:-singlomers-csx}"
export FILESTORE_SHARE="${FILESTORE_SHARE:-cedana_csx}"
export FILESTORE_TIER="${FILESTORE_TIER:-BASIC_HDD}"
export FILESTORE_SIZE="${FILESTORE_SIZE:-1TB}"
# The same path on Ubuntu and on Container-Optimized OS, where / is read-only and /var is writable.
export CSX_MOUNT_PATH="${CSX_MOUNT_PATH:-/var/lib/cedana-csx}"

export AR_REPO="${AR_REPO:-singlomers}"
# The region of the Artifact Registry repository. A cluster in another region pulls from it, so
# every cluster runs the same images by digest.
export AR_REGION="${AR_REGION:-$REGION}"
export IMAGE_DIGEST="sha256:34c12a33a7a4c77d969933aacd3238370a9897e093cb10d0ba02acad95812979"
export SRC_IMAGE="${SRC_IMAGE:-cr.jamesgornet.com/singlomers/singlomers-serve@${IMAGE_DIGEST}}"
export AR_IMAGE="${AR_REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/singlomers-serve@${IMAGE_DIGEST}"
# The TPU image of singlomers-serve (Dockerfile.tpu), by digest. gke.sh image-tpu and verify-tpu need it.
export TPU_IMAGE_DIGEST="${TPU_IMAGE_DIGEST:-}"
export TPU_SRC_IMAGE="${TPU_SRC_IMAGE:-cr.jamesgornet.com/singlomers/singlomers-serve@${TPU_IMAGE_DIGEST}}"
export TPU_AR_IMAGE="${AR_REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/singlomers-serve@${TPU_IMAGE_DIGEST}"

export GATEWAY_IP_NAME="${GATEWAY_IP_NAME:-singlomers-switchyard-ip}"
export GATEWAY_CERT_NAME="${GATEWAY_CERT_NAME:-singlomers-switchyard-cert}"
export S3_BUCKET="${S3_BUCKET:-singlomers-gke}"
export S3_ENDPOINT="${S3_ENDPOINT:-https://s3.wasabisys.com}"
export S3_REGION="${S3_REGION:-us-east-1}"
export S3_ENV_FILE="${S3_ENV_FILE:-$HOME/Dropbox/GitHub/task-dashboard/.env}"
export HUB_REPORTING="${HUB_REPORTING:-true}"

export CHARTS="${CHARTS:-$HOME/Dropbox/GitHub/cedana-helm-charts/worktrees/feat/multi-cluster-routing}"
# Commit tags of cedana/cedana-token-factory-test and cedana/cedana-switchyard-test.
# Only gke.sh cedana needs them, so park, down and the other subcommands run without.
export SPOKE_TAG="${SPOKE_TAG:-}"
export SWITCHYARD_TAG="${SWITCHYARD_TAG:-}"
export SWITCHYARD_SRC_IMAGE="${SWITCHYARD_SRC_IMAGE:-}"
export SWITCHYARD_IMAGE="${SWITCHYARD_SRC_IMAGE:+${AR_REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/cedana-switchyard@${SWITCHYARD_SRC_IMAGE##*@}}"
# The tag of the alpha build of cedana/cedana-helper-test. Only gke.sh cedana needs it.
export CEDANA_HELPER_TAG="${CEDANA_HELPER_TAG:-}"
# The commit tag of cedana/cedana-controller-test with the node-join ready sync and the GPU or TPU
# gate (scale-to-zero.org step 37). Only gke.sh cedana needs it.
export CEDANA_CONTROLLER_TAG="${CEDANA_CONTROLLER_TAG:-}"
# The CSX image with the COS paths of cedana/csx feat/singlomer-tpu (step 8b of singlomer-tpu-gke.org):
# cedana/cedana-csx-test, the only repository of the csx workflows. gke.sh cedana pins it by
# CSX_IMAGE_DIGEST; the chart ignores the tag when the digest is set.
export CSX_IMAGE_TAG="${CSX_IMAGE_TAG:-feat-singlomer-tpu}"
export CSX_IMAGE_DIGEST="${CSX_IMAGE_DIGEST:-sha256:a0f063b982175cef196a38c7dac8c86f6f9c92533bf5912d1e7d55ffcb09826f}"
# The plugins image of gke.sh image-plugins: the cedana-marshal checkout that builds it, the
# registry of the build on hal, the cedana-gpu branch of the tpu files, and the digest in
# Artifact Registry that gke.sh image-plugins prints. Only gke.sh cedana needs PLUGINS_DIGEST.
export MARSHAL="${MARSHAL:-$HOME/Dropbox/GitHub/cedana-marshal}"
export PLUGINS_STAGE_REPO="${PLUGINS_STAGE_REPO:-cr.jamesgornet.com/singlomers/cedana-plugins}"
export PLUGINS_TPU_BRANCH="${PLUGINS_TPU_BRANCH:-feat/tpu-pjrt-k8s}"
export PLUGINS_DIGEST="${PLUGINS_DIGEST:-}"
export PLUGINS_AR_IMAGE="${AR_REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/cedana-plugins@${PLUGINS_DIGEST}"
# A spoke image by digest, built on hal. Set: gke.sh image-tpu copies it to Artifact Registry,
# and gke.sh cedana runs it in place of cedana/cedana-token-factory-test:$SPOKE_TAG.
export SPOKE_SRC_IMAGE="${SPOKE_SRC_IMAGE:-}"
export SPOKE_IMAGE="${SPOKE_SRC_IMAGE:+${AR_REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/cedana-token-factory@${SPOKE_SRC_IMAGE##*@}}"
