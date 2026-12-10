#!/usr/bin/env bash
# Non-secret configuration for the GKE Token Factory deploy of singlomers-serve.
# Override any variable in the caller's environment before running gke.sh.
# Secrets (CEDANA_AUTH_TOKEN, the Wasabi key) never go in this file.

: "${PROJECT:?set PROJECT to the Google Cloud project id}"
: "${GATEWAY_HOST:?set GATEWAY_HOST to the public DNS hostname for Switchyard}"

export REGION="${REGION:-us-central1}"
export ZONE="${ZONE:-us-central1-a}"
export CLUSTER="${CLUSTER:-singlomers-tf}"
# true: a new cluster runs GKE Dataplane V2 (eBPF) instead of kube-proxy. kube-proxy on GKE
# updates Service rules at most every 10 s (--iptables-min-sync-period=10s), so a woken
# worker's Service refuses connections for up to 10 s; Dataplane V2 updates them as endpoints change.
# Off by default: no Cedana dump or restore has run on a Dataplane V2 cluster, and Switchyard's
# 20 s retry covers the 10 s. Only cluster creation reads it.
export DATAPLANE_V2="${DATAPLANE_V2:-false}"
export GPU_POOL="${GPU_POOL:-a2-ultra-pool}"
# The zone of the GPU node: another zone of REGION when ZONE has no GPU capacity
# (ZONE_RESOURCE_POOL_EXHAUSTED). Filestore in ZONE is reachable from every zone of the region.
# auto: gke.sh cluster runs gke.sh probe and uses the first zone with capacity.
export GPU_ZONE="${GPU_ZONE:-$ZONE}"
# true: the GPU node is a Spot VM (about 35% of the on-demand price; Google can reclaim it).
export GPU_SPOT="${GPU_SPOT:-false}"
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

export FILESTORE="${FILESTORE:-singlomers-csx}"
export FILESTORE_SHARE="${FILESTORE_SHARE:-cedana_csx}"
export FILESTORE_TIER="${FILESTORE_TIER:-BASIC_HDD}"
export FILESTORE_SIZE="${FILESTORE_SIZE:-1TB}"
export CSX_MOUNT_PATH="${CSX_MOUNT_PATH:-/mnt/cedana-csx}"

export AR_REPO="${AR_REPO:-singlomers}"
export IMAGE_DIGEST="sha256:34c12a33a7a4c77d969933aacd3238370a9897e093cb10d0ba02acad95812979"
export SRC_IMAGE="${SRC_IMAGE:-cr.jamesgornet.com/singlomers/singlomers-serve@${IMAGE_DIGEST}}"
export AR_IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/singlomers-serve@${IMAGE_DIGEST}"

export GATEWAY_IP_NAME="${GATEWAY_IP_NAME:-singlomers-switchyard-ip}"
export GATEWAY_CERT_NAME="${GATEWAY_CERT_NAME:-singlomers-switchyard-cert}"
export S3_BUCKET="${S3_BUCKET:-singlomers-gke}"
export S3_ENDPOINT="${S3_ENDPOINT:-https://s3.wasabisys.com}"
export S3_REGION="${S3_REGION:-us-east-1}"
export S3_ENV_FILE="${S3_ENV_FILE:-$HOME/Dropbox/GitHub/task-dashboard/.env}"
export HUB_REPORTING="${HUB_REPORTING:-true}"

export CHARTS="${CHARTS:-$HOME/Dropbox/GitHub/cedana-helm-charts/worktrees/feat/singlomer-mint}"
# Commit tags of cedana/cedana-token-factory-test and cedana/cedana-switchyard-test.
# Only gke.sh cedana needs them, so park, down and the other subcommands run without.
export SPOKE_TAG="${SPOKE_TAG:-}"
export SWITCHYARD_TAG="${SWITCHYARD_TAG:-}"
