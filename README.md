# singlomers-serve

An HTTP server for 1 [singlomers](https://github.com/jgornet/singlomers) model. Cedana can mint it (checkpoint
the server with its model loaded on the GPU) and restore it on demand. The design is
`cedana/designs/singlomer-mint.org`.

## Run

```bash
uv sync
uv run singlomers-serve --model /models/cifm-v1-100m-data-v1-23m --port 8000
```

The server loads the model, runs 1 warm-up pass on a synthetic tissue of 512 cells, releases the allocator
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
