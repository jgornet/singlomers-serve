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
