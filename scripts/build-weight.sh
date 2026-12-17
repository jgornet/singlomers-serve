#!/usr/bin/env bash
# Builds and pushes the image of 1 weight of deploy/token-factory/weights.tsv, and writes its
# manifest for the GKE cluster of singlomer-gke.org, deploy/gke/weights/<name>.yaml.
#
#   scripts/build-weight.sh [--no-push] <name>
#
# The image is cr.jamesgornet.com/singlomers/singlomers-serve:<name>-<commit of singlomers-serve>.
# The manifest has the Model, with the image by digest in Artifact Registry, and its own Policy.
# gke.sh weights copies the image to Artifact Registry and fills in the placeholders.
#
# Environment:
#   HF_TOKEN       a Hugging Face read token that sees the repository of the row, or
#   HF_TOKEN_FILE  a file with it (default ~/.cache/huggingface/token)
#   SSH_KEY        the key that reads jgornet/singlomers (default ~/.ssh/id_ed25519)
#   REGISTRY       default cr.jamesgornet.com/singlomers/singlomers-serve
#
# The script stops when the checkout has changes that are not committed, so that the tag names the
# code of the image. --no-push builds into the local Docker images and writes no manifest.
set -euo pipefail

usage="usage: build-weight.sh [--no-push] <name>"
push=true
[[ "${1:-}" == --no-push ]] && { push=false; shift; }
name="${1:?$usage}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
table="$root/deploy/token-factory/weights.tsv"
REGISTRY="${REGISTRY:-cr.jamesgornet.com/singlomers/singlomers-serve}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"

log() { printf '%s %s\n' "$(date +%T)" "$*" >&2; }
die() { log "error: $*"; exit 1; }

# The row of the weight: name repo revision path format classifier.
row="$(awk -F'\t' -v n="$name" 'NR > 1 && $1 == n' "$table")"
[[ -n "$row" ]] || die "no row $name in $table"
IFS=$'\t' read -r _ repo revision path format classifier <<<"$row"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || die "the revision of $name is not a full commit hash: $revision"
[[ "$classifier" == - ]] && classifier=""

# The manifests that this script writes are not in the image, so they may be new.
[[ -z "$(git -C "$root" status --porcelain -- . ':!deploy/gke/weights')" ]] \
  || die "the checkout has changes that are not committed"
commit="$(git -C "$root" rev-parse --short HEAD)"
tag="$REGISTRY:$name-$commit"

if [[ -z "${HF_TOKEN:-}" ]]; then
  [[ -r "$HF_TOKEN_FILE" ]] || die "set HF_TOKEN or HF_TOKEN_FILE"
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi
# The build reads the token from the environment: it is in no file and no layer.
export HF_TOKEN
secret=(--secret "id=hf_token,env=HF_TOKEN")

# The Hub must know the revision with this login. Only the HTTP status is printed.
status="$(curl -sS -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/models/$repo/revision/$revision")"
[[ "$status" == 200 ]] || die "the Hub answers $status for $repo at $revision with this login"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
log "building $tag from $repo $path ($format)"
output=(--load)
$push && output=(--push)
docker buildx build "${output[@]}" --metadata-file "$work/metadata.json" \
  --ssh "default=$SSH_KEY" "${secret[@]}" \
  --build-arg "MODEL_REPO=$repo" --build-arg "MODEL_REVISION=$revision" \
  --build-arg "MODEL_PATH=$path" --build-arg "MODEL_NAME=$name" \
  --build-arg "MODEL_FORMAT=$format" --build-arg "MODEL_CLASSIFIER=$classifier" \
  -t "$tag" "$root" >&2
$push || { log "built $tag"; exit 0; }

digest="$(jq -r '."containerimage.digest"' "$work/metadata.json")"
[[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || die "no image digest in the build metadata"

engine_args=""
[[ -n "$classifier" ]] && engine_args="
    - --classifier
    - /models/current/$classifier"

manifest="$root/deploy/gke/weights/$name.yaml"
mkdir -p "$(dirname "$manifest")"
cat >"$manifest" <<EOF
# The singlomers model $name on the GKE Token Factory cluster (singlomer-gke.org).
# Written by scripts/build-weight.sh from the row of deploy/token-factory/weights.tsv.
# The weight: $repo, folder $path, at $revision ($format).
# gke.sh weights copies the source image to Artifact Registry and fills in the placeholders.
apiVersion: tokenfactory.cedana.ai/v1alpha1
kind: Model
metadata:
  name: $name
  namespace: cedana-inference
  labels:
    app.kubernetes.io/part-of: cifm
  annotations:
    singlomers.cedana.ai/source-image: $REGISTRY@$digest
spec:
  engine: singlomers
  repo: $repo
  revision: $revision
  image: __AR_REPOSITORY__/singlomers-serve@$digest
  gpus: 1
  nodeSelector:
    cloud.google.com/gke-accelerator: __ACCELERATOR__
  tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
  engineArgs:
    - --s3-endpoint
    - __S3_ENDPOINT__
    - --s3-region
    - __S3_REGION__$engine_args
---
# 1 Policy for each alias: a Policy routes its aliases to the shares of its models. All the
# singlomers Policies have priority 0, so a waiting model takes the GPU of a model that has been
# quiet for 10 s (equal-priority preemption of cedana-token-factory #4).
apiVersion: tokenfactory.cedana.ai/v1alpha1
kind: Policy
metadata:
  name: $name
  namespace: cedana-inference
spec:
  description: Singlomers $name on GKE; wakes on request and parks after 5 idle minutes.
  order: 0
  scope:
    aliases: [$name]
  serve:
    models:
      - name: $name
        share: 100
  speed: wake
  overrides:
    replicas: {min: 0, max: 1}
    perReplica: 1
    wakeQueue: 8
    parkAfter: 5m
  budget:
    gpus: 1
  priority: 0
EOF
log "pushed $tag ($digest), wrote ${manifest#"$root"/}"
echo "$REGISTRY@$digest"
