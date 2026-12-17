# Cluster setup for singlomers-web

One-time setup performed by an operator with admin access to `dispatcher.k8s`, the GKE singlomer Token Factory cluster (`singlomer-gke.org`), Harbor (`cr.jamesgornet.com`), GitHub, and AWS S3. Do not commit any secret value to this repository.

## Prerequisites on the GKE singlomer Token Factory cluster

The GKE deploy (`deploy/gke/gke.sh` in `singlomer-gke.org`) provides:

- Public HTTPS Switchyard Gateway at `https://<GATEWAY_HOST>` (`GCPBackendPolicy` `timeoutSec: 300`, `HealthCheckPolicy` on `/health`).
- Private `svc/tokenfactory` on `ClusterIP` (port 8090).
- `Model` `cifm-v1-100m-data-v1-23m`, contract `Policy` `singlomers`, and Secret `singlomers-s3` in `cedana-inference`.

Before issuing keys or running cluster verification, confirm the GPU pool is not parked at 0 nodes (e.g. after `gke.sh park`):

```bash
kubectl get nodes -l accelerator=nvidia-a100-80gb
# If 0 nodes are Ready, resize the GPU pool to 1 node before running verification.
curl -fsS "https://${GATEWAY_HOST}/health"
```

Register the dedicated `Workload` `singlomers-web` (`dataClass: restricted`) and issue `INFERENCE_KEY` (requires `tokenfactory-admin`):

```bash
kubectl apply -f deploy/token-factory/singlomers-web.yaml
kubectl -n cedana-token-factory port-forward svc/tokenfactory 8090:8090 &
PF_PID=$!
# The spoke prints the key once. Store it only in Secret singlomers-web-secrets on dispatcher.k8s.
curl -sS -X POST -H "Authorization: Bearer ${ADMIN_TOKEN}" \
  http://127.0.0.1:8090/v1/workloads/cedana-inference/singlomers-web/keys
kill "$PF_PID"
```

Verify the Workload exists:

```bash
kubectl -n cedana-inference get workload singlomers-web
```

## Setup on dispatcher.k8s and AWS S3 (6 parts)

### 1. AWS S3 lifecycle rule and bucket-scoped IAM key

URI-form runs (bodies above 256 MiB) write temporary objects under `s3://<S3_BUCKET>/runs/`. Add a 7-day lifecycle rule scoped strictly to `runs/` (leaving `singlomers-gke/` untouched) and create an IAM access key restricted to `s3://<S3_BUCKET>/runs/*` and `ListBucket` on `s3://<S3_BUCKET>`:

```bash
aws s3api put-bucket-lifecycle-configuration --bucket "${S3_BUCKET}" --lifecycle-configuration '{
  "Rules": [{
    "ID": "expire-singlomers-web-runs",
    "Filter": { "Prefix": "runs/" },
    "Status": "Enabled",
    "Expiration": { "Days": 7 }
  }]
}'
```

Write the IAM key to a local temporary file (never inside the git repo):

```ini
[default]
aws_access_key_id = <IAM_ACCESS_KEY_ID>
aws_secret_access_key = <IAM_SECRET_ACCESS_KEY>
```

### 2. Namespace and 3 Secrets on dispatcher.k8s

Switch `kubectl` context to `dispatcher.k8s` and create the namespace and 3 Secrets:

```bash
kubectl create namespace singlomers-web

# Secret 1: INFERENCE_KEY (from GKE spoke) + AWS S3 credentials INI file
kubectl -n singlomers-web create secret generic singlomers-web-secrets \
  --from-literal=INFERENCE_KEY="${INFERENCE_KEY}" \
  --from-file=credentials=/path/to/s3-credentials.ini

# Secret 2: Google and GitHub OAuth credentials + session signing secret
kubectl -n singlomers-web create secret generic singlomers-web-oauth \
  --from-literal=SESSION_SECRET="$(openssl rand -base64 48 | tr -d '\n')" \
  --from-literal=GOOGLE_CLIENT_ID="${GOOGLE_CLIENT_ID}" \
  --from-literal=GOOGLE_CLIENT_SECRET="${GOOGLE_CLIENT_SECRET}" \
  --from-literal=GITHUB_CLIENT_ID="${GITHUB_CLIENT_ID}" \
  --from-literal=GITHUB_CLIENT_SECRET="${GITHUB_CLIENT_SECRET}"

# Secret 3: Harbor pull secret for private project cr.jamesgornet.com/singlomers
kubectl -n singlomers-web create secret docker-registry harbor-pull \
  --docker-server=cr.jamesgornet.com \
  --docker-username="${HARBOR_PULL_USER}" \
  --docker-password="${HARBOR_PULL_TOKEN}"
```

Verify all 3 Secrets exist:

```bash
kubectl -n singlomers-web get secret
```

### 3. Harbor robot account and GitHub Actions secrets

1. In Harbor (`https://harbor.2-31-36-126.sslip.io`), create private project `singlomers` and a robot account with push permission to `singlomers`.
2. In GitHub (`jgornet/singlomers-serve` → Settings → Secrets and variables → Actions), store `HARBOR_USER` and `HARBOR_TOKEN`.

### 4. Argo CD deploy key and repository secret

1. Create a read-only SSH deploy key on `jgornet/singlomers-serve`.
2. Register the repository secret in namespace `argocd` on `dispatcher.k8s` for `git@github.com:jgornet/singlomers-serve.git`.

### 5. Runner scale set `singlomers-linux`

1. Grant the existing ARC GitHub App access to `jgornet/singlomers-serve`.
2. Install the scale set (reusing the existing `arc-github-app` Secret in `arc-runners`):

```bash
helm upgrade --install singlomers-linux -n arc-runners --create-namespace \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set \
  --version 0.15.0 -f deploy/cluster/arc-runners.yaml
```

### 6. Update cluster values and apply Argo CD Application

Replace `<GATEWAY_HOST>`, `<S3_BUCKET>`, and `<AWS_REGION>` in `deploy/cluster/singlomers-web.yaml` on `main`, then apply the Argo CD Application on `dispatcher.k8s`:

```bash
kubectl apply -f deploy/argocd/singlomers-web.yaml
```
