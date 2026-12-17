#!/usr/bin/env bash
# Deploys singlomers-web on the GKE singlomer Token Factory cluster of singlomer-gke.org.
# kubectl must point at that cluster. The subcommands, in order:
#   web.sh image         build web/Dockerfile and mcp/Dockerfile at HEAD and push them to Artifact Registry
#   web.sh workload      apply the Workload singlomers-web, Policy singlomers-trained, and viewer binding
#   web.sh secrets       make the 2 Secrets (Workload key + S3 file, and OAuth credentials + SERVER_KEY + MCP_KEY)
#   web.sh lifecycle     put the 7-day rule on runs/ of the bucket
#   web.sh deploy        helm upgrade --install, then wait for the pod, the certificate and the host
#   web.sh stage-dataset sync an LMDB bundle from S3/GCS onto Filestore NFS and register it
#   web.sh all           the 5 deploy subcommands above
#   web.sh down          remove the release and the namespace (with the samples)
# No secret is printed. OAuth credentials come from the environment or $OAUTH_ENV_FILE.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
REGION="${REGION:-us-central1}"
AR_REPO="${AR_REPO:-singlomers}"
NAMESPACE="${NAMESPACE:-singlomers-web}"
WEB_HOST="${WEB_HOST:-${GATEWAY_HOST:-singlomers.com}}"
if [[ -z "${OAUTH_ENV_FILE:-}" ]]; then
  if [[ -r "$HOME/.cache/singlomer-gke/oauth.env" ]]; then
    OAUTH_ENV_FILE="$HOME/.cache/singlomer-gke/oauth.env"
  else
    OAUTH_ENV_FILE="$ROOT/.env"
  fi
fi
ADMIN_EMAILS="${ADMIN_EMAILS:-}"
ADMIN_GITHUB_LOGINS="${ADMIN_GITHUB_LOGINS:-jgornet}"
S3_BUCKET="${S3_BUCKET:-singlomers-gke}"
S3_ENDPOINT="${S3_ENDPOINT:-https://s3.wasabisys.com}"
S3_REGION="${S3_REGION:-us-east-1}"
S3_ENV_FILE="${S3_ENV_FILE:-$HOME/Dropbox/GitHub/task-dashboard/.env}"
SPOKE_NS=cedana-token-factory
ADMIN_SA="${ADMIN_SA:-singlomers-check}"
FILESTORE_NFS_SERVER="${FILESTORE_NFS_SERVER:-}"
FILESTORE_NFS_PATH="${FILESTORE_NFS_PATH:-/cedana_csx}"
FILESTORE_MOUNT_PATH="${FILESTORE_MOUNT_PATH:-/mnt/cedana-csx}"

log() { printf '%s %s\n' "$(date +%T)" "$*" >&2; }
die() { log "error: $*"; exit 1; }

require_project() {
  : "${PROJECT:?set PROJECT to the Google Cloud project id}"
  IMAGE_REPO="${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/singlomers-web"
  IMAGE_TAG="${IMAGE_TAG:-$(git -C "$ROOT" rev-parse HEAD)}"
}

cmd_image() {
  require_project
  local mcp_repo="${IMAGE_REPO}-mcp"
  git -C "$ROOT" diff --quiet HEAD -- web mcp || die "web/ or mcp/ has changes that are not in a commit"
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
  # web/Dockerfile reads the private repository jgornet/singlomers through --mount=type=ssh. BUILD_SSH names the
  # agent (default) or a key file, as in default=$HOME/.ssh/id_ed25519. The key is in no layer of the image.
  local ssh_spec="${BUILD_SSH:-}"
  if [[ -z "$ssh_spec" ]]; then
    if ssh-add -l >/dev/null 2>&1; then
      ssh_spec="default"
    elif [[ -r "$HOME/.ssh/id_ed25519" ]]; then
      ssh_spec="default=$HOME/.ssh/id_ed25519"
    else
      ssh_spec="default"
    fi
  fi
  docker buildx build --ssh "$ssh_spec" --load \
    -f "$ROOT/web/Dockerfile" -t "${IMAGE_REPO}:${IMAGE_TAG}" "$ROOT"
  # The sidecar singlomers-mcp (designs/agent-mcp.org): the chart takes <image.repository>-mcp with the same tag.
  docker buildx build --load --build-arg VERSION="$IMAGE_TAG" \
    -f "$ROOT/mcp/Dockerfile" -t "${mcp_repo}:${IMAGE_TAG}" "$ROOT"
  docker push "${IMAGE_REPO}:${IMAGE_TAG}"
  docker push "${mcp_repo}:${IMAGE_TAG}"
  log "images: ${IMAGE_REPO}:${IMAGE_TAG} and ${mcp_repo}:${IMAGE_TAG}"
}

cmd_workload() {
  kubectl apply -f "$ROOT/deploy/token-factory/singlomers-web.yaml"
  kubectl apply -f "$ROOT/deploy/token-factory/singlomers-trained-policy.yaml"
  kubectl create namespace "$NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
  kubectl create clusterrolebinding singlomers-web-viewer --clusterrole=tokenfactory-viewer \
    --serviceaccount="${NAMESPACE}:default" --dry-run=client -o yaml | kubectl apply -f -
}

issue_key() {
  local token pf key
  token="$(kubectl -n "$SPOKE_NS" create token "$ADMIN_SA" --duration=10m)"
  kubectl -n "$SPOKE_NS" port-forward svc/tokenfactory 18091:8090 >/dev/null 2>&1 &
  pf=$!
  # shellcheck disable=SC2064
  trap "kill $pf 2>/dev/null || true" RETURN
  for _ in $(seq 30); do curl -s -o /dev/null http://127.0.0.1:18091/ && break; sleep 1; done
  key="$(curl -fsS -X POST -H "Authorization: Bearer $token" \
    http://127.0.0.1:18091/v1/workloads/cedana-inference/singlomers-web/keys | jq -r '.key // empty')"
  [[ -n "$key" ]] || die "the spoke gave no key"
  printf '%s' "$key"
}

cmd_secrets() {
  kubectl create namespace "$NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
  if kubectl -n "$NAMESPACE" get secret singlomers-web-secrets >/dev/null 2>&1; then
    log "Secret singlomers-web-secrets exists: no new key"
  else
    kubectl -n "$NAMESPACE" create secret generic singlomers-web-secrets \
      --from-literal=INFERENCE_KEY="$(issue_key)" \
      --from-literal=credentials="$(kubectl -n cedana-inference get secret singlomers-s3 -o jsonpath='{.data.credentials}' | base64 -d)"
  fi

  # Remove legacy HTTP Basic authentication secret if present.
  kubectl -n "$NAMESPACE" delete secret singlomers-web-auth --ignore-not-found >/dev/null

  (
    if [[ -r "$OAUTH_ENV_FILE" ]]; then
      set -a
      # shellcheck disable=SC1090
      . "$OAUTH_ENV_FILE"
      set +a
    fi
    : "${GOOGLE_CLIENT_ID:?set GOOGLE_CLIENT_ID (in env or $OAUTH_ENV_FILE)}"
    : "${GOOGLE_CLIENT_SECRET:?set GOOGLE_CLIENT_SECRET (in env or $OAUTH_ENV_FILE)}"
    : "${GITHUB_CLIENT_ID:?set GITHUB_CLIENT_ID (in env or $OAUTH_ENV_FILE)}"
    : "${GITHUB_CLIENT_SECRET:?set GITHUB_CLIENT_SECRET (in env or $OAUTH_ENV_FILE)}"

    local_session="${SESSION_SECRET:-}"
    if [[ -z "$local_session" ]] && kubectl -n "$NAMESPACE" get secret singlomers-web-oauth >/dev/null 2>&1; then
      local_session="$(kubectl -n "$NAMESPACE" get secret singlomers-web-oauth -o jsonpath='{.data.SESSION_SECRET}' | base64 -d)"
    fi
    if [[ -z "$local_session" ]]; then
      local_session="$(openssl rand -base64 48 | tr -d '\n')"
    fi
    # SERVER_KEY and MCP_KEY of singlomers-mcp (designs/agent-mcp.org): a second call keeps them.
    keep_or_make() {
      local value=""
      if kubectl -n "$NAMESPACE" get secret singlomers-web-oauth >/dev/null 2>&1; then
        value="$(kubectl -n "$NAMESPACE" get secret singlomers-web-oauth -o "jsonpath={.data.$1}" | base64 -d)"
      fi
      [[ -n "$value" ]] || value="$(openssl rand -base64 48 | tr -d '\n')"
      printf '%s' "$value"
    }
    local_server_key="$(keep_or_make SERVER_KEY)"
    local_mcp_key="$(keep_or_make MCP_KEY)"

    kubectl -n "$NAMESPACE" create secret generic singlomers-web-oauth \
      --from-literal=SESSION_SECRET="$local_session" \
      --from-literal=GOOGLE_CLIENT_ID="$GOOGLE_CLIENT_ID" \
      --from-literal=GOOGLE_CLIENT_SECRET="$GOOGLE_CLIENT_SECRET" \
      --from-literal=GITHUB_CLIENT_ID="$GITHUB_CLIENT_ID" \
      --from-literal=GITHUB_CLIENT_SECRET="$GITHUB_CLIENT_SECRET" \
      --from-literal=SERVER_KEY="$local_server_key" \
      --from-literal=MCP_KEY="$local_mcp_key" \
      --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  )
  log "Secret singlomers-web-oauth configured (Google + GitHub OAuth, SERVER_KEY and MCP_KEY)"
}

cmd_lifecycle() {
  (
    set -a
    # shellcheck disable=SC1090
    . "$S3_ENV_FILE"
    set +a
    AWS_ACCESS_KEY_ID="${S3_ACCESS_KEY_ID:?}" AWS_SECRET_ACCESS_KEY="${S3_SECRET_ACCESS_KEY:?}" \
      AWS_ENDPOINT_URL="$S3_ENDPOINT" AWS_DEFAULT_REGION="$S3_REGION" \
      aws s3api put-bucket-lifecycle-configuration --bucket "$S3_BUCKET" --lifecycle-configuration \
      '{"Rules":[{"ID":"expire-singlomers-web-runs","Filter":{"Prefix":"runs/"},"Status":"Enabled","Expiration":{"Days":7}}]}'
  )
  log "7-day rule on s3://${S3_BUCKET}/runs/"
}

cmd_deploy() {
  require_project
  if [[ -r "$OAUTH_ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    . "$OAUTH_ENV_FILE"
    set +a
  fi
  local host="$WEB_HOST"
  local extra_args=(
    --set image.repository="$IMAGE_REPO"
    --set image.tag="$IMAGE_TAG"
    --set imagePullSecrets=null
    --set gateway.host="$host"
    --set auth.publicURL="https://${host}"
    --set s3.bucket="$S3_BUCKET"
    --set s3.endpoint="$S3_ENDPOINT"
    --set s3.region="$S3_REGION"
    --set training.filestoreNfsServer="$FILESTORE_NFS_SERVER"
  )
  [[ -n "$ADMIN_EMAILS" ]] && extra_args+=(--set-string auth.adminEmails="$ADMIN_EMAILS")
  [[ -n "$ADMIN_GITHUB_LOGINS" ]] && extra_args+=(--set-string auth.adminGitHubLogins="$ADMIN_GITHUB_LOGINS")

  # Adopt pre-existing trainer Role/RoleBinding if created outside Helm before rbac-trainer.yaml existed.
  for kind in role rolebinding; do
    if kubectl -n cedana-inference get "$kind" singlomers-web-trainer >/dev/null 2>&1; then
      kubectl -n cedana-inference label "$kind" singlomers-web-trainer app.kubernetes.io/managed-by=Helm --overwrite >/dev/null
      kubectl -n cedana-inference annotate "$kind" singlomers-web-trainer \
        meta.helm.sh/release-name=singlomers-web meta.helm.sh/release-namespace="$NAMESPACE" --overwrite >/dev/null
    fi
  done

  helm upgrade --install singlomers-web "$ROOT/deploy/helm/singlomers-web" -n "$NAMESPACE" \
    -f "$DIR/singlomers-web.yaml" "${extra_args[@]}"
  kubectl -n "$NAMESPACE" rollout status deploy/singlomers-web --timeout=10m
  local deadline=$(($(date +%s) + 1800))
  until curl -fsS "https://${host}/api/auth/me" 2>/dev/null | jq -e '.auth_enabled == true' >/dev/null 2>&1 \
    && [[ "$(curl -s -o /dev/null -w '%{http_code}' "https://${host}/api/config" 2>/dev/null)" == "401" ]]; do
    (( $(date +%s) <= deadline )) || die "timed out waiting for OAuth endpoint https://${host}/api/auth/me"
    sleep 15
  done
  log "https://${host} answers with Google + GitHub OAuth enabled"
  until curl -fsS "https://${host}/.well-known/oauth-authorization-server" 2>/dev/null | jq -e '.issuer' >/dev/null 2>&1; do
    (( $(date +%s) <= deadline )) || die "timed out waiting for the OAuth metadata of singlomers-mcp on https://${host}"
    sleep 15
  done
  log "https://${host}/mcp answers through singlomers-mcp"
}

cmd_stage_dataset() {
  local ds_id="" s3_uri="" ds_name="" dry_run=0 has_manifest="false"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dry-run) dry_run=1; shift ;;
      --name) ds_name="${2:?missing --name value}"; shift 2 ;;
      --has-manifest) has_manifest="true"; shift ;;
      -*) die "unknown option for stage-dataset: $1" ;;
      *)
        if [[ -z "$ds_id" ]]; then ds_id="$1"
        elif [[ -z "$s3_uri" ]]; then s3_uri="$1"
        else die "unexpected positional argument: $1"
        fi
        shift
        ;;
    esac
  done
  [[ -n "$ds_id" && -n "$s3_uri" ]] || die "usage: web.sh stage-dataset <dataset-id> <s3-or-gs-uri> [--name NAME] [--has-manifest] [--dry-run]"
  [[ "$ds_id" =~ ^[a-z0-9][a-z0-9-]{0,62}$ ]] || die "invalid dataset id: $ds_id"
  ds_name="${ds_name:-$ds_id}"
  local target_dir="${FILESTORE_MOUNT_PATH}/datasets/${ds_id}"
  local job_name="stage-dataset-${ds_id}"

  local job_yaml
  job_yaml="$(cat <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ${job_name}
  namespace: cedana-inference
spec:
  ttlSecondsAfterFinished: 3600
  backoffLimit: 1
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: stage
          image: amazon/aws-cli:2.22.0
          command: ["/bin/sh", "-ec"]
          args:
            - |
              mkdir -p "${target_dir}"
              aws s3 sync "${s3_uri}" "${target_dir}" --endpoint-url "${S3_ENDPOINT}" --delete
              touch "${target_dir}/.ready"
          env:
            - name: AWS_SHARED_CREDENTIALS_FILE
              value: /var/run/s3/credentials
            - name: AWS_DEFAULT_REGION
              value: "${S3_REGION}"
          volumeMounts:
            - name: s3-credentials
              mountPath: /var/run/s3
              readOnly: true
            - name: filestore
              mountPath: "${FILESTORE_MOUNT_PATH}"
      volumes:
        - name: s3-credentials
          secret:
            secretName: singlomers-s3
        - name: filestore
          nfs:
            server: "${FILESTORE_NFS_SERVER:-10.0.0.2}"
            path: "${FILESTORE_NFS_PATH}"
EOF
)"

  if (( dry_run )); then
    printf '%s\n' "$job_yaml"
    log "[dry-run] would sync ${s3_uri} -> ${target_dir} and register dataset ${ds_id} (has_manifest=${has_manifest})"
    return 0
  fi

  [[ -n "$FILESTORE_NFS_SERVER" ]] || die "set FILESTORE_NFS_SERVER to stage onto Filestore NFS"
  kubectl -n cedana-inference delete job "$job_name" --ignore-not-found
  printf '%s\n' "$job_yaml" | kubectl apply -f -
  kubectl -n cedana-inference wait --for=condition=complete "job/${job_name}" --timeout=60m

  local reg_args=(dataset register --id "$ds_id" --name "$ds_name" --s3-uri "$s3_uri" --nfs-path "${target_dir}" --ready)
  [[ "$has_manifest" == "true" ]] && reg_args+=(--has-manifest)
  kubectl -n "$NAMESPACE" exec deploy/singlomers-web -- singlomers-web "${reg_args[@]}" >/dev/null
  log "staged and registered dataset ${ds_id}"
}

cmd_down() {
  helm -n "$NAMESPACE" uninstall singlomers-web --ignore-not-found
  kubectl delete namespace "$NAMESPACE" --ignore-not-found
  kubectl delete clusterrolebinding singlomers-web-viewer --ignore-not-found
  kubectl delete -f "$ROOT/deploy/token-factory/singlomers-web.yaml" --ignore-not-found
  kubectl delete -f "$ROOT/deploy/token-factory/singlomers-trained-policy.yaml" --ignore-not-found
}

sub="${1:-}"
shift || true
case "$sub" in
  image|workload|secrets|lifecycle|deploy|down) "cmd_${sub}" "$@" ;;
  stage-dataset) cmd_stage_dataset "$@" ;;
  all) for step in image workload secrets lifecycle deploy; do "cmd_${step}"; done ;;
  *) sed -n '2,/^set /s/^# \{0,1\}//p' "${BASH_SOURCE[0]}" | sed '$d' >&2; exit 2 ;;
esac
