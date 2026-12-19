# singlomers-serve

An HTTP server for 1 [singlomers](https://github.com/jgornet/singlomers) model. Cedana can mint it (checkpoint
the server with its model loaded on the GPU) and restore it on demand. The design is
`cedana/designs/singlomer-mint.org`.

## Run

```bash
uv sync
uv run singlomers-serve --model /models/cifm-v1-100m-data-v1-23m --port 8000
```

The server loads the model, runs 1 warm-up pass on a synthetic tissue of 128 cells, releases the allocator
cache and then starts to listen.

| Method | Path                         | Body in    | Body out                  |
|--------|------------------------------|------------|---------------------------|
| GET    | `/v1/models`                 |            | OpenAI list shape         |
| GET    | `/live`                      |            | 200 while the process runs |
| GET    | `/metrics`                   |            | Prometheus text           |
| POST   | `/v1/tissue/embedding`       | h5ad bytes | `.npy` bytes              |
| POST   | `/v1/tissue/simulation`      | h5ad bytes | h5ad bytes                |
| POST   | `/v1/tissue/classification`  | h5ad bytes | JSON class probabilities  |

The body has `Content-Type: application/x-hdf5`. The query string has the pipeline arguments: `sample_key`,
`radius`, `knn`, `knn_radius`, `min_cells_per_sample`, `coordinates_key`, `cells_per_batch`, `num_hops`,
`gene_key` (an `adata.var` column with the gene IDs, or `index`) and, for embedding, `with_centre_cells`. Each
task response has the header `x-singlomers-cells`. Classification needs `--classifier <skops file>`.

## The URI form

A tissue larger than the 256 MiB body limit of Switchyard goes through S3. The request has
`Content-Type: application/json` and the same query string:

```json
{"input_uri": "s3://bucket/in.h5ad", "output_uri": "s3://bucket/out.npy"}
```

Embedding and simulation write the output to `output_uri` and return `{"output_uri": ..., "cells": N}`.
Classification returns the probabilities and needs no `output_uri`. The server reads an object of up to
`--max-uri-bytes` (default 8 GiB) and returns 413 for a larger one, 400 for a URI that is not `s3://`, and 502
when S3 refuses a read or a write.

Start the server with `--s3-credentials <file>`, an AWS credentials file with a `[default]` profile, and
`--s3-endpoint <url>` for a store other than AWS. The server reads the file and builds a new S3 client for each
request and closes the client after it. A mint then holds no open S3 connection and no client with a key, and a
rotated key works without a new mint.

## A demonstration of the 3 tasks

`scripts/demo_tasks.py` runs the 3 tasks on a public tumour and scores each task against a control. The data are
the 10x Genomics Xenium FFPE human breast cancer sections: 2 sections of 1 tumour, 313 genes and 1 row for each
cell. The script downloads 44 MB. Section 1 is the reference. Section 2 is the query: the server gets
no cell type of it.

```bash
uv run python scripts/demo_tasks.py --model /models/cifm-v1-100m-data-v1-23m
uv run python scripts/demo_tasks.py --url http://127.0.0.1:8000
INFERENCE_KEY=<key> uv run python scripts/demo_tasks.py --token-factory cifm-v1-100m-data-v1-23m
INFERENCE_KEY=<key> uv run python scripts/demo_tasks.py --url https://<host>/v1/models/<logical model>
```

With `--model`, the script starts a server on a free port, and starts it again with the classifier that it fits.
With `--url`, the script uses an `http://` or `https://` endpoint on any host: a server, or a model on
Switchyard. It appends `/v1/tissue/<task>` to the URL. When `INFERENCE_KEY` is set, each request has the header
`Authorization: Bearer <key>`, and the script sends the key only over HTTPS or to this machine. For a certificate
of a private certificate authority, set `REQUESTS_CA_BUNDLE` to the CA file. `--timeout` sets the read timeout of
a request, 3600 s by default. Classification needs an endpoint that was started with
`--classifier <out>/classifier.skops`. The script writes `results.json`, `query.png` and
`classifier.skops` to `--out`, and exits with status 1 when a check fails.

With `--token-factory <model>`, the script calls the model on a Cedana Token Factory cluster through Switchyard, at
`SWITCHYARD_URL` (default `http://127.0.0.1:30400`), with a key of `tokenfactory-keys` in `INFERENCE_KEY`. It
checks first that Switchyard lists the model, and it sends a request again after a 503 with `Retry-After`, for a
model that wakes. It runs embedding and simulation: a Model has no place for the file of a fitted classifier.

The results of 2026-11-30 on 1 RTX 3090 Ti, with `cifm-v1-100m-data-v1-23m` and the default 2 mm by 2 mm part of
each section (22,236 reference cells and 16,913 query cells), in 4 min 50 s:

| Task           | Score on the query                                          | Server | Baseline | Control |
|----------------|-------------------------------------------------------------|--------|----------|---------|
| embedding      | R2 of the share of each class in the cells within 50 um     | 0.88   | 0.89     | 0.69    |
| classification | Accuracy on 8 classes                                       | 0.75   | 0.70     | 0.35    |
| simulation     | Median Pearson r of a gene with the measured expression     | 0.25   | 0.24     | 0.00    |

- Embedding describes the neighbourhood of each cell. A linear model reads the classes of the cells near a cell
  from the embedding of the cell. The baseline is the mean expression within 40 um, and the control is the
  expression of the cell alone.
- Classification gives the class at a position from the neighbours of the cell. The baseline is a classifier on
  the mean expression of the neighbours, and the control is the most frequent class.
- Simulation predicts the expression of a cell from its neighbours. The baseline is the mean of the neighbours,
  and the control is the same request with the positions of the cells shuffled. The Pearson r of a cell over its
  genes is 0.50 for the server and 0.54 for the baseline.

Each check compares the server with its control. A baseline uses no model, and it is there to read the score: the
model is 4.8 points above its baseline on classification, and within 0.01 of its baseline on the 2 other scores.

Notes:

- The model reads cells that are about 20 um apart. For Visium spots, which are 100 um apart, the simulation
  output has no relation to the measured expression: the median Pearson r of a gene is 0.00 on section 151673 of
  the public DLPFC data. The Parkinson's example of `singlomers` uses a checkpoint that is fine-tuned on spots.
- The script fits a logistic regression on scaled embeddings. The SGD classifier of
  `singlomers.fit_tissue_classifier()` reads embeddings that are not scaled, and its accuracy on these data
  changes with its seed: 0.50 to 0.69 for 5 seeds.
- A request of 16,913 cells and 313 genes takes 29 s to 43 s.

## On a Cedana Token Factory cluster

The Token Factory serves the model as a `Model` with `engine: singlomers`. The spoke runs the image with the
`cedana` runtime, mints the server once it is ready and no request is in flight, parks it when it is idle, and
restores it on the next request. Switchyard forwards each request to the server with no change.
`deploy/token-factory/cifm-v1-100m-data-v1-23m.yaml` has the Model, its contract Policy (1 replica at most, 1 request at a time, and a park after 5 minutes without demand) and the `Workload` `singlomers-check`.

The spoke needs these, in the namespace of the Model:

| Name                     | What                                                                                        |
|--------------------------|---------------------------------------------------------------------------------------------|
| Chart value `spoke.singlomers.image` | The image by digest. It must hold the weights of `repo` at `revision`. A Model can set `image` instead |
| Secret `singlomers-pull` | The pull secret of the private registry                                                     |
| Secret `singlomers-s3`   | Optional. An AWS credentials file under the key `credentials`, for the URI form            |
| A caller key             | Issued for the `Workload` `singlomers-check` through the spoke API (`POST /v1/workloads/cedana-inference/singlomers-check/keys`) |
| `SPOKE_URL` and `SPOKE_TOKEN` | A port-forward to `svc/tokenfactory:8090` and a Kubernetes token with the role `tokenfactory-viewer`, for `mint-model.sh` |

For the URI form, put `--s3-endpoint` and `--s3-region` of a store other than AWS in the `engineArgs` of the
Model. The arguments are part of the checkpoint name, so a change gives a new mint.

```bash
NS=cedana-token-factory
kubectl apply -f deploy/token-factory/cifm-v1-100m-data-v1-23m.yaml
kubectl -n $NS create serviceaccount singlomers-check
kubectl create clusterrolebinding singlomers-check-viewer \
  --clusterrole=tokenfactory-viewer --serviceaccount=$NS:singlomers-check
kubectl -n $NS port-forward svc/tokenfactory 8090:8090 >/dev/null 2>&1 &
export SPOKE_URL=http://127.0.0.1:8090
export SPOKE_TOKEN="$(kubectl -n $NS create token singlomers-check --duration=2h)"
# Issue a caller key for the Workload once (requires a tokenfactory-admin token):
# curl -sS -X POST -H "Authorization: Bearer $ADMIN_TOKEN" \
#   "$SPOKE_URL/v1/workloads/cedana-inference/singlomers-check/keys"
SWITCHYARD_URL=http://127.0.0.1:30400 INFERENCE_KEY=<key> \
  scripts/mint-model.sh --park-after 1m deploy/token-factory/cifm-v1-100m-data-v1-23m.yaml tissue.h5ad
INFERENCE_KEY=<key> uv run python scripts/demo_tasks.py --token-factory cifm-v1-100m-data-v1-23m
```

`scripts/mint-model.sh` wakes the model with a request, waits for the mint and the park, wakes it again and
compares the 2 outputs. It passes when the largest difference is at most 1e-5 of the largest cold value and the
spoke shows the checkpoint as verified. A tissue for it comes from `golden_tissue()` in `scripts/golden_request.py`.

## Settings for a checkpoint

The server sets the thread count from the CPU limit of the container before `torch` loads, sets
`HF_HUB_OFFLINE=1`, uses no DataLoader worker processes and runs 1 uvicorn process. See
`src/singlomers_serve/process.py`.

## Develop

```bash
UV_PYTHON_PREFERENCE=only-managed uv sync --extra testing --extra quality
uv run pytest
uv run ruff check src tests && uv run ruff format --check src tests
```

`singlomers` is a private git dependency at a pinned commit. `uv sync` needs SSH access to
`jgornet/singlomers`.

## The web application

`web/` holds `singlomers-web`, a standalone FastAPI backend and Svelte 5 + Tailwind CSS UI (using the visual asset library of `cedana-bench/cedana-bench-viz`) with no dependency on `torch` or `singlomers`. The design is in `designs/web-app.org`.

```bash
cd web && uv sync
(cd web/ui && npm ci && npm run build)
# Against the GKE singlomer Token Factory Gateway:
INFERENCE_KEY=<key> uv run --project web singlomers-web --switchyard-url "https://$GATEWAY_HOST"
# Against a local singlomers-serve with no key:
uv run --project web singlomers-web --endpoint local=http://127.0.0.1:8000
```

See `deploy/gke/web.sh` and `designs/web-runtime.org` for deploying the unified Go `singlomers-web` server, standalone CloudNativePG PostgreSQL 17 cluster, and ephemeral `singlomers-worker` Kubernetes Jobs on GKE.

## Agents: the MCP server and the plugin

`https://singlomers.com/mcp` is a remote MCP server served directly by the unified Go `singlomers-web` control plane (`server/internal/mcp/`). A client signs in to singlomers.com with Google or GitHub, and the consent page gives it `read` or `read write`. The design is in `designs/agent-mcp.org` and `designs/web-runtime.org`.

The plugin `singlomers` connects that server and adds the skills `singlomers-inference` and `singlomers-training` (`skills/`). This repository is its marketplace. Claude Code clones it with your git credentials, so you need read access to `jgornet/singlomers-serve`.

```bash
# In Claude Code 2.1.275 or later:
/plugin install singlomers --marketplace jgornet/singlomers-serve
# Or in 2 steps:
/plugin marketplace add jgornet/singlomers-serve
/plugin install singlomers@singlomers
# Only the tools, with no skill:
claude mcp add --transport http singlomers https://singlomers.com/mcp
```

On a machine with no browser, such as a Claude Code session over SSH (`ssh -t`), sign in with the paste
flow. No port forward is needed:

```bash
claude mcp login plugin:singlomers:singlomers --no-browser   # or the name you gave to claude mcp add
# 1. Open the printed URL in a browser on any computer, sign in, and click Allow.
# 2. The browser then shows a localhost page that does not load. Copy its whole URL.
# 3. Paste it at the prompt "Or paste the redirect URL here". It works for 10 minutes.
```

`claude plugin validate .` checks `.claude-plugin/plugin.json` and `.claude-plugin/marketplace.json`. Antigravity reads the same skills from `.agents/skills/`.
