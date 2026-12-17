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
| `node-shell.yaml`               | DaemonSet: a shell on the host of each GPU and TPU node for `gke.sh check` and `check-tpu`; it mounts nothing |
| `values-token-factory-gke.yaml` | `cedana-token-factory` values: `-test` images, no Dynamo, engine prepull    |
| `values-cedana-gke.yaml`        | `cedana-helm` values: the alpha builds of `singlomer-tpu-gke.org`, full image paths, the `nvidia.com/gpu` and `google.com/tpu` tolerations |
| `gateway.yaml`                  | Public HTTPS Gateway, route, 900 s backend timeout, `/health` check         |
| `singlomers-gke.yaml`           | The `Model`, its contract `Policy` and the `Workload` `singlomers-check`    |
| `singlomers-gke-tpu.yaml`       | The TPU `Model`, its own `Policy` `singlomers-tpu` and the `Workload` with both aliases |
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

The TPU subcommands (`singlomer-tpu-gke.org`) also need `gh` with read access to
`cedana/cedana-gpu`, the `cedana-marshal` checkout at `$MARSHAL` with
`scripts/plugins-image.sh`, a `docker buildx` builder that builds for each arch of
`scripts/components.json` of that checkout, and a login to `cr.jamesgornet.com`.

Set these in the shell:

```sh
export PROJECT=<project id>
export GATEWAY_HOST=<public hostname>
export SPOKE_TAG=<cedana/cedana-token-factory-test tag>
export SWITCHYARD_TAG=<cedana/cedana-switchyard-test tag>
export CEDANA_HELPER_TAG=<alpha cedana/cedana-helper-test tag>
export PLUGINS_DIGEST=<digest printed by gke.sh image-plugins>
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
deploy/gke/gke.sh image
deploy/gke/gke.sh cedana        # needs CEDANA_HELPER_TAG and CEDANA_CONTROLLER_TAG; CSX mounts Filestore
deploy/gke/gke.sh check
deploy/gke/gke.sh gateway       # prints the IP: set the DNS A record of $GATEWAY_HOST to it
deploy/gke/gke.sh store         # Wasabi bucket singlomers-gke and Secret singlomers-s3
deploy/gke/gke.sh verify        # body form
deploy/gke/gke.sh verify --uri  # body and S3 URI forms
deploy/gke/gke.sh park          # GPU pool to 0 nodes
```

### The TPU node

GKE has no Ubuntu image for TPUs, so the TPU pool runs Container-Optimized OS (COS). 1 TPU v5e chip
(`ct5lp-hightpu-1t`), Spot, 0 nodes with autoscaling to 1. Run these after `gke.sh filestore` (and
after `gke.sh gpu` when the GPU pool is in use):

```sh
deploy/gke/gke.sh preflight          # also checks both TPU v5e quotas
deploy/gke/gke.sh tpu-probe          # optional: prints the zone with Spot TPU capacity (cents)
deploy/gke/gke.sh tpu                # TPU pool with 0 nodes, node shell; no cost at 0 nodes
deploy/gke/gke.sh image-tpu          # TPU_IMAGE_DIGEST (and SPOKE_SRC_IMAGE) to Artifact Registry
deploy/gke/gke.sh image-plugins      # prints PLUGINS_DIGEST=...: put it in caltech.env
deploy/gke/gke.sh cedana             # needs CEDANA_HELPER_TAG and PLUGINS_DIGEST
deploy/gke/gke.sh tpu-up             # TPU pool to 1 node, waits for cedana.ai/ready
deploy/gke/gke.sh check-tpu          # PASS or FAIL per row of the TPU node contract
deploy/gke/gke.sh verify-tpu         # tpu-up, then the body form
deploy/gke/gke.sh verify-tpu --uri   # body and S3 URI forms
deploy/gke/gke.sh park               # GPU pool and TPU pool to 0 nodes
```

### TPU clusters in other regions

A node pool stays in its cluster's region, and `us-central1-a` is the only zone of `us-central1`
with TPU v5e. `regions/us-west4.env` and `regions/europe-west4.env` make a TPU-only cluster in
another region: 1 system node, 1 on-demand and 1 Spot TPU pool from 0 nodes, its own Filestore,
Cedana and Token Factory, and the images of the `us-central1` Artifact Registry (`AR_REGION`).

```sh
set -a; . deploy/gke/caltech.env; . deploy/gke/regions/us-west4.env; . ./.env; set +a
deploy/gke/gke.sh cluster; deploy/gke/gke.sh filestore; deploy/gke/gke.sh tpu; deploy/gke/gke.sh cedana
```

`GPU_POOL=` (empty) makes no GPU pool. `TPU_SPOT_POOL` adds a Spot pool beside `TPU_POOL`;
`TPU_PROBE=false` makes the pools in `TPU_ZONE` without a probe VM. `gke.sh down` of such a
cluster keeps the Artifact Registry repository, which the other clusters use. A cluster has no
public Gateway until its `GATEWAY_HOST` has a DNS record.

### Pools that grow from 0 nodes

Both pools follow the pool contract of the `cedana-helm-charts` README ("Scale to Zero with Token
Factory"): autoscaling from 0 nodes, the pool label `cedana.ai/ready=true` and Cedana on accelerator
nodes only. `gke.sh cluster` and `gke.sh tpu` bring a pool that exists to the contract with
`gcloud container node-pools update`. `gke.sh cedana` installs both charts with the scale-to-zero
overlays, so the spoke runs with `--grow-pools=nvidia.com/gpu,google.com/tpu`.

A request to a parked Model with no node in its pool wakes it: the pod waits while the autoscaler
adds a node, and Switchyard holds the request up to the `wakeTimeout` of its contract (set it to
`12m` for a pool at 0 nodes). The Gateway holds a request 900 s. The autoscaler removes a node about
10 minutes after its Model parks. `gke.sh tpu-up` still adds a TPU node ahead of a request.

The `cedana-csx` pod mounts Filestore on each GPU and TPU node. `gke.sh cedana` deletes the
`singlomers-node-prep` DaemonSet of earlier deploys and removes `cedana.ai/ready` from the system
node; the mounts it made stay.

`TPU_SPOT=false` makes an on-demand pool at about 1.20 USD per hour per node. `gke.sh tpu` makes it
only with `TPU_ON_DEMAND_APPROVED=true`, which only the user sets. When `tpu-probe` finds Spot capacity
in another zone than `TPU_ZONE`, `gke.sh tpu` stops and makes no pool.

`gke.sh image-plugins` builds the plugins image on hal: the alpha builds of `plugins-image.sh`, the
shared libraries of `criu` from `ubuntu:22.04` in `/plugins/criu-deps` (COS has none of them; `criu`
finds them through its RUNPATH `$ORIGIN/../lib/criu-deps`), and the 2 `tpu` files of the last green
`Push` run of `cedana-gpu` `PLUGINS_TPU_BRANCH`.

`gke.sh gateway` waits up to 30 minutes for the certificate to become
`ACTIVE` and for `https://$GATEWAY_HOST/health` to answer. Google issues the
certificate only after the `A` record resolves to the printed IP.

`gke.sh verify` opens a port-forward to the spoke, makes a 2-hour token for
the ServiceAccount `singlomers-check` and a temporary key of the `Workload`
`singlomers-check`, and runs `scripts/mint-model.sh --park-after 1m` against
`https://$GATEWAY_HOST`. It revokes the key at the end, also when the run
fails. The last line of output is the JSON result of `mint-model.sh`.

After the GPU pool grows from 0, the helper waits up to 540 s for the GPU driver, and the controller
sets `cedana.ai/ready` only once the node has an allocatable GPU.

`gke.sh check` prints `PASS` or `FAIL` for the node contract rows that a shell on the GPU node can
see. Run it after `gke.sh cedana`: the CSX pod mounts Filestore (row 10), and the helper adds the
driver libraries to the host `ldconfig` (row 4).

## Stop and delete

```sh
deploy/gke/gke.sh park   # both pools to 0 nodes; keeps the cluster, the pools, the Gateway and the Filestore mint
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

## Multi-cluster peer routing (`feat/multi-cluster-routing`)

Set `CHARTS` to the `feat/multi-cluster-routing` checkout of `cedana-helm-charts` (default in
`deploy/gke/env.sh`). Home (`singlomers-tf` in `us-central1-a`) keeps the public Gateway and 1 TiB
Filestore; peer clusters (`singlomers-usw4` in `us-west4-b` and `singlomers-euw4` in
`europe-west4-a`) set `PEER=true`, run on `e2-standard-2` with in-cluster NFSv4 (`peer-nfs.yaml`,
100 GiB `pd-balanced` PVC, `csx.nfsVersion=4`), and expose VPC-global internal load balancers
restricted to `singlomers-tf` CIDRs.

```sh
# 1. Deploy a peer cluster (example: usw4)
(set -a; . deploy/gke/caltech.env; . deploy/gke/regions/us-west4.env; . ./.env; set +a
 deploy/gke/gke.sh cluster
 deploy/gke/gke.sh gpu
 deploy/gke/gke.sh tpu
 deploy/gke/gke.sh cedana
 deploy/gke/gke.sh weights
 deploy/gke/gke.sh peer)

# 2. Verify pins and Model specDigests match across home, usw4, and euw4
(set -a; . deploy/gke/caltech.env; . ./.env; set +a; deploy/gke/gke.sh peer --check)
```
