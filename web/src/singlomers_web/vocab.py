"""The gene vocabulary of a model, with no call that wakes a scaled-to-zero Switchyard pod.

3 sources, in order (open question 10 of designs/qc-and-normalization.org):

1. The vocabularies that singlomers bundles for the CIFM models.
2. The `config.json` of a model that a training job of this application deployed, read from S3 and cached.
3. `GET /v1/vocabulary` of a direct endpoint (`--endpoint NAME=URL`), which is always on.

`None` means that the vocabulary is not known before the run: the checks give `gene_vocab_unknown`, and the server
checks the overlap when it runs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path

import httpx
import numpy as np
from singlomers.data.vocabularies import resolve_known_vocabulary


async def resolve_model_vocabulary(deps, model_name: str | None) -> list[list[str]] | None:
    """The vocabulary of `model_name`, or `None`. `deps` is the `TrainingManager`: settings, store, client, objects."""
    if not model_name:
        return None
    known = resolve_known_vocabulary(model_name)
    if known is not None:
        return known
    job = deps.store.one(
        "SELECT model_uri FROM training_jobs WHERE deployed_model = ? AND recipe != 'classifier-fit' "
        "AND model_uri IS NOT NULL ORDER BY id DESC LIMIT 1",
        model_name,
    )
    if job is not None and deps.objects is not None:
        return await asyncio.to_thread(_read_cached_s3_vocab, deps.settings, deps.objects, job["model_uri"])
    if model_name in deps.settings.endpoints:
        base_url = deps.settings.endpoints[model_name].rstrip("/")
        try:
            response = await deps.client.http.get(f"{base_url}/v1/vocabulary", timeout=5.0)
            if response.status_code == 200:
                return _channels(response.json().get("gene_vocabulary"))
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
    return None


# The config.json of each built-in 100m CIFM weight gives hidden_size 1024 (read 2026-12-17 from the HF cache).
KNOWN_HIDDEN_SIZES = {
    "cifm-v1-100m-data-v1-23m": 1024,
    "cifm-v2-100m-data-v1-23m": 1024,
    "cifm-v2-100m-data-v1-23m-finetuned-als": 1024,
}


async def resolve_model_hidden_size(deps, model_name: str | None) -> int | None:
    """The embedding width of `model_name`, or `None` when no source knows it. No call wakes a model.

    `deps` is the `TrainingManager`. The sources, in order: the static table, `hidden_size` of the `config.json` of a
    model that a training job deployed (read from S3 and cached), and the width of the newest `done` embedding run.
    """
    if not model_name:
        return None
    if model_name in KNOWN_HIDDEN_SIZES:
        return KNOWN_HIDDEN_SIZES[model_name]
    job = deps.store.one(
        "SELECT model_uri FROM training_jobs WHERE deployed_model = ? AND recipe != 'classifier-fit' "
        "AND model_uri IS NOT NULL ORDER BY id DESC LIMIT 1",
        model_name,
    )
    if job is not None and deps.objects is not None:
        prefix = f"s3://{deps.settings.s3_bucket}/"
        if job["model_uri"].startswith(prefix):
            key = f"{job['model_uri'][len(prefix) :].rstrip('/')}/config.json"
            try:
                config = await asyncio.to_thread(deps.objects.read_json_optional, key)
            except Exception:  # an S3 fault leaves the width unknown; the check is then info, not error
                config = None
            if isinstance((config or {}).get("hidden_size"), int):
                return int(config["hidden_size"])
    run = deps.store.one(
        "SELECT id FROM runs WHERE model = ? AND task = 'embedding' AND state = 'done' ORDER BY id DESC LIMIT 1",
        model_name,
    )
    if run is not None:
        path = Path(deps.settings.data_dir) / "runs" / str(run["id"]) / "output.npy"
        try:
            return int(np.load(path, mmap_mode="r").shape[1])
        except (OSError, ValueError, IndexError):
            return None
    return None


def _channels(raw) -> list[list[str]] | None:
    if not isinstance(raw, list) or not raw:
        return None
    return [[str(g) for g in entry] if isinstance(entry, list) else [str(entry)] for entry in raw]


def _read_cached_s3_vocab(settings, objects, model_uri: str) -> list[list[str]] | None:
    """`gene_vocabulary` of `<model_uri>/config.json`, cached in `data_dir/cache/vocabs/` with mode 0600."""
    cache = Path(settings.data_dir) / "cache" / "vocabs" / f"{hashlib.sha256(model_uri.encode()).hexdigest()}.json"
    if cache.is_file():
        try:
            return _channels(json.loads(cache.read_text(encoding="utf-8")))
        except ValueError:
            cache.unlink(missing_ok=True)
    prefix = f"s3://{settings.s3_bucket}/"
    if not model_uri.startswith(prefix):
        return None
    config = objects.read_json_optional(f"{model_uri[len(prefix) :].rstrip('/')}/config.json")
    vocabulary = _channels((config or {}).get("gene_vocabulary") or (config or {}).get("gene_ids"))
    if vocabulary is None:
        return None
    cache.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = cache.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(vocabulary), encoding="utf-8")
    os.chmod(temp, 0o600)
    os.replace(temp, cache)
    return vocabulary
