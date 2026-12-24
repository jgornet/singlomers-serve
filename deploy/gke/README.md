# GKE: the Token Factory with 1 A2 Ultra GPU node

`gke.sh` makes a zonal GKE cluster in `us-central1-a` with 1 `e2-standard-4`
system node and 1 `a2-ultragpu-1g` node (1 A100 80 GB). The cluster runs the
Cedana Token Factory (`cedana-token-factory`, then `cedana-helm`), keeps
`csx://` checkpoints on a 1 TiB `BASIC_HDD` Filestore share and serves the
singlomers model `cifm-v1-100m-data-v1-23m` through Switchyard on
`https://$GATEWAY_HOST`. The spoke stays private. Design:
`cedana/designs/singlomer-gke.org`.

While the GPU node runs, the deploy costs about 5.55 USD per hour (about
133 USD per day). After `gke.sh park` it costs about 10-11 USD per day.

## Files

| File                            | What it is                                                                  |
|---------------------------------|-----------------------------------------------------------------------------|
| `env.sh`                        | Non-secret names and defaults; override any of them in the environment      |
| `gke.sh`                        | The subcommands below                                                       |
| `gpu-operator-quota.yaml`       | Lets the GPU Operator's critical pods run outside `kube-system`             |
| `gpu-operator-values.yaml`      | GPU Operator v26.7.3: driver container, toolkit fix for GKE, DCGM exporter |
| `node-prep.yaml`                | DaemonSet: host `nfs-common` and the Filestore mount at `/mnt/cedana-csx`   |
| `values-token-factory-gke.yaml` | `cedana-token-factory` values: `-test` images, no Dynamo, engine prepull    |
| `values-cedana-gke.yaml`        | `cedana-helm` values: v0.9.414 pins and the `nvidia.com/gpu` toleration    |
| `gateway.yaml`                  | Public HTTPS Gateway, route, 300 s backend timeout, `/health` check         |
| `singlomers-gke.yaml`           | The `Model`, its contract `Policy` and the `Workload` `singlomers-check`    |
| `dynamo-dgd-crd.yaml`           | Stand-in `DynamoGraphDeployment` CRD: the spoke watches DGDs with Dynamo off |
| `caltech.env`                   | The variables of the deploy on `caltech-thomson-cifm-retrain`              |

## Before you start

The user does these once:

1. Make the Google Cloud project, link billing and get the
   `NVIDIA_A100_80GB_GPUS` quota (>= 1) and the `GPUs (all regions)` quota
   (>= 1) in `us-central1`.
2. Choose the public hostname `GATEWAY_HOST`, on a domain where you can set
   an `A` record.
3. Install `gcloud` and `gke-gcloud-auth-plugin`, and run `gcloud auth login`.
4. Approve the cost estimate that `gke.sh preflight` prints.

The workstation also needs `kubectl`, `helm`, `docker` (with `buildx` and a
login to `cr.jamesgornet.com`), `aws`, `jq`, `curl` and `python3`, and the
chart checkout of `cedana-helm-charts` branch `feat/singlomer-mint` at
`$CHARTS`.

Set these in the shell:

```sh
export PROJECT=<project id>
export GATEWAY_HOST=<public hostname>
export SPOKE_TAG=<cedana/cedana-token-factory-test tag>
export SWITCHYARD_TAG=<cedana/cedana-switchyard-test tag>
set -a; . ./.env; set +a          # CEDANA_URL and CEDANA_AUTH_TOKEN
export TISSUE=<golden .h5ad>      # for gke.sh verify
# Optional: HUB_REPORTING=false for a test run with no Cedana hub registration.
# Optional: S3_ENV_FILE (default ~/Dropbox/GitHub/task-dashboard/.env) holds
# S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY, the Wasabi key.
```

### On caltech-thomson-cifm-retrain

The project has no A100 80 GB quota, and on-demand A100 40 GB is often out of stock, so
`caltech.env` uses a Spot `a2-highgpu-1g` (A100 40 GB) in the first zone of `us-central1` with
capacity (`GPU_ZONE=auto`):

```sh
set -a; . deploy/gke/caltech.env; . ./.env; set +a
deploy/gke/gke.sh probe   # optional: prints the zone that gke.sh cluster would use
```

`gke.sh probe` makes a throwaway VM in each zone, `ZONE` first, and deletes it at once. A zone
with capacity can be out of stock a minute later, when `gke.sh cluster` makes the pool. Google can
reclaim a Spot node; the checkpoint stays on Filestore.

## Order

```sh
deploy/gke/gke.sh preflight     # no cost
deploy/gke/gke.sh cluster       # billed from here; GPU_ZONE=auto runs gke.sh probe first
deploy/gke/gke.sh filestore
deploy/gke/gke.sh gpu
deploy/gke/gke.sh check
deploy/gke/gke.sh image
deploy/gke/gke.sh cedana
deploy/gke/gke.sh check
deploy/gke/gke.sh gateway       # prints the IP: set the DNS A record of $GATEWAY_HOST to it
deploy/gke/gke.sh store         # Wasabi bucket singlomers-gke and Secret singlomers-s3
deploy/gke/gke.sh verify        # body form
deploy/gke/gke.sh verify --uri  # body and S3 URI forms
deploy/gke/gke.sh park          # GPU pool to 0 nodes
```

`gke.sh gateway` waits up to 30 minutes for the certificate to become
`ACTIVE` and for `https://$GATEWAY_HOST/health` to answer. Google issues the
certificate only after the `A` record resolves to the printed IP.

`gke.sh verify` opens a port-forward to the spoke, makes a 2-hour token for
the ServiceAccount `singlomers-check` and a temporary key of the `Workload`
`singlomers-check`, and runs `scripts/mint-model.sh --park-after 1m` against
`https://$GATEWAY_HOST`. It revokes the key at the end, also when the run
fails. The last line of output is the JSON result of `mint-model.sh`.

After the GPU pool grows from 0, `cedana.ai/ready` can come before the GPU driver. When
`gke.sh check` shows row 4 as `INFO` after `gke.sh cedana`, delete the GPU node's `cedana-helper`
pod and run `gke.sh check` again.

`gke.sh check` prints `PASS` or `FAIL` for the node contract rows that a
shell on the GPU node can see. Before `gke.sh cedana`, row 4 shows `INFO`:
the helper adds the driver libraries to the host `ldconfig`.

## Stop and delete

```sh
deploy/gke/gke.sh park   # keeps the cluster, the Gateway and the Filestore mint
deploy/gke/gke.sh down   # deletes the Gateway, certificate, IP, releases, cluster, Filestore and AR repository
```

To bring the GPU node back after `park`, resize the pool:

```sh
gcloud container clusters resize singlomers-tf --project "$PROJECT" --location us-central1-a \
  --node-pool a2-ultra-pool --num-nodes 1
```

`gke.sh down` keeps the Wasabi bucket `singlomers-gke`: delete it on Wasabi
when you no longer need it. With `HUB_REPORTING=true`, the cluster's
registration on the Cedana hub also stays.

## singlomers-web: release, rollback and recovery

`web.sh` deploys the web application. The server and the worker are 1 release: `web.sh image`
builds `singlomers-web` and `singlomers-web-worker` from the same commit, and `cpu_jobs.spec`
has a shape that only the paired worker reads. Do not deploy one without the other. Design:
`designs/web-runtime-run-fixes.org`.

Set `PROJECT` and `OAUTH_ENV_FILE` first. The SQL below uses this helper:

```sh
pg() { kubectl -n "${NAMESPACE:-singlomers-web}" exec -i singlomers-pg-1 -c postgres -- psql -d app "$@"; }
```

### 1. Staging

```sh
deploy/gke/web.sh image
TAG="$(git rev-parse HEAD)"   # the image is only on Artifact Registry
helm upgrade singlomers-web deploy/helm/singlomers-web -n singlomers-web-staging \
  -f deploy/gke/singlomers-web-staging.yaml --set gateway.enabled=false --set imagePullSecrets=null \
  --set image.repository=us-central1-docker.pkg.dev/$PROJECT/singlomers/singlomers-web --set image.tag="$TAG" \
  --set-string auth.adminEmails="$ADMIN_EMAILS" --set-string auth.adminGitHubLogins="$ADMIN_GITHUB_LOGINS"
kubectl -n singlomers-web-staging rollout status deploy/singlomers-web
kubectl -n singlomers-web-staging port-forward svc/singlomers-web 18280:8080
```

`staging.singlomers.com` has no DNS record (2026-12-23). `web.sh deploy` waits 30 minutes for the host and then
stops, so staging uses `helm` directly and a port-forward. Google and GitHub cannot return to a port-forward:
the checks use a session row of the staging user `Staging Drill`, and the row is deleted after the checks.

Then do test T25 of the design on staging: body and URI runs of `embedding` and `simulation`, a URI
`classification`, a batch of 2 samples, a recluster, an annotated download, 1 cold wake of a Spot
node, 1 worker interruption, and the MCP tools. The body output and the URI output of 1 sample must
agree: `max abs diff <= 1e-5 * max abs body`. Do not continue when a check fails.

### 2. Production, admin only

```sh
unset NAMESPACE WEB_HOST S3_BUCKET VALUES
helm -n singlomers-web history singlomers-web          # record the revision of 681e9cd8
kubectl -n singlomers-web get deploy singlomers-web -o jsonpath='{..image}'   # record the images
deploy/gke/web.sh deploy --set smokeAdminOnly=true
```

With `smokeAdminOnly=true` the server refuses the writes of users who are not an admin, and it does
not start the queued work from before the rollout. As an admin, make 1 new run for each task and each
request form, and 1 batch. Open the writes when all of them are `done`:

```sh
deploy/gke/web.sh deploy --set smokeAdminOnly=false
```

### 3. Rollback

A rollback to the `681e9cd8` revision is permitted **only while `smokeAdminOnly=true`**. The worker of
that revision does not read the output of a run: it writes arrays of zeros and reports success. Thus
no job of the new release can stay active when the old worker starts. After you open the writes, do
not roll back: fix the fault and deploy a new release.

1. Stop the server, so that it does not start more jobs, and stop the worker Jobs:

   ```sh
   kubectl -n singlomers-web scale deploy/singlomers-web --replicas=0
   kubectl -n singlomers-web get jobs                  # then delete the Jobs of the canary runs
   ```

2. Cancel all active jobs, also those from before the rollout, and put the waiting runs back in the
   queue. The old server does not claim a `waiting` run:

   ```sh
   pg -v ON_ERROR_STOP=1 <<'SQL'
   BEGIN;
   UPDATE runs SET state = 'cancelled', finished_at = now()
    WHERE state = 'deriving'
      AND id IN (SELECT ref_id::bigint FROM cpu_jobs
                  WHERE ref_type = 'run' AND state IN ('queued', 'launching', 'running'));
   UPDATE cpu_jobs SET state = 'cancelled', finished_at = now()
    WHERE state IN ('queued', 'launching', 'running');
   UPDATE batches SET state = 'cancelled', finished_at = now() WHERE state = 'deriving';
   UPDATE runs SET state = 'queued', lease_until = NULL WHERE state = 'waiting';
   SELECT state, count(*) FROM cpu_jobs GROUP BY 1;
   SELECT state, count(*) FROM runs GROUP BY 1;
   COMMIT;
   SQL
   ```

3. Roll back: `helm -n singlomers-web rollback singlomers-web <revision of 681e9cd8>`.

### 4. Recovery of failed runs

The server does not run a failed run again by itself. Get the approval of the owner of the
application for the list of runs before you start. Read the list first; this changes nothing:

```sh
pg -c "SELECT id, state, status, left(error, 60) AS error FROM runs
       WHERE state = 'failed' AND output_key IS NULL AND batch_id IS NULL ORDER BY id"
pg -c "SELECT id, state, lease_until FROM runs WHERE state IN ('running', 'waiting', 'deriving')
       AND COALESCE(lease_until, created_at) < now() - interval '1 hour'"
```

Then retry the approved runs as an admin, in groups of 5 to 10. Wait until each group ends, and record
its results, before you start the next group:

| What failed                                   | Call                           | Result                                    |
|-----------------------------------------------|--------------------------------|-------------------------------------------|
| A single run with no model output             | `POST /api/runs/{id}/retry`    | 200: the run is `queued` again             |
| A single run with an output, no artifacts     | `POST /api/runs/{id}/retry`    | 202: 1 `derive_run` job, no model request |
| A run of a batch                              | `POST /api/batches/{id}/retry` | The failed runs of the batch start again  |

`POST /api/runs/{id}/retry` gives 409 for a run of a batch. A run from before the rollout with
`normalize` in its input gives 422 in its derive job: make a new run.

### 5. Release of `designs/web-runtime-parity.org`

First list the generations that miss a file of the exports. The script only reads, and it takes some minutes:

```sh
scripts/inventory-export-files.py      # production; --namespace and --bucket select another installation
```

Exit code 0 and `0 with a missing file` in each line is the expected result. Do not continue when a line names a
missing file: the CSV files and the archive of that run or batch would fail.

Then install both images on staging as in part 1, and do test T18: the browser cases of `web/e2e` with a real
sample, 1 training job that ends its `build_request` job with `done`, and the MCP tools
`singlomers_query_run_records` with a filter and `singlomers_preprocess_sample` as a dry run and as a run. Measure
M1 to M6 of the design. Production follows as in part 2.

A rollback to `c212499` is permitted, also after you open the writes: the old server reads all rows of this release.
The old worker does not know the new job specifications, so cancel those jobs before `helm rollback`:

```sh
pg -c "UPDATE cpu_jobs SET state = 'cancelled', cancel_requested = TRUE, finished_at = now()
       WHERE kind IN ('ingest', 'preprocess', 'preprocess_dry_run', 'build_request')
       AND state IN ('queued', 'launching', 'running')"
```
