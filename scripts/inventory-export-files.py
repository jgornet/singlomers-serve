#!/usr/bin/env python3
"""List the generations of singlomers-web that miss a file of the exports. It only reads.

Usage: scripts/inventory-export-files.py [--namespace singlomers-web] [--bucket singlomers-gke-hot]

It reads the rows with kubectl and the objects with gcloud, both with the identity of the caller. It prints 1 line for
each generation that misses a file, then the counts. The exit code is 0 for an empty list and 1 for a list with a line.
The files are those of step 18 of designs/web-runtime-parity.org. A run without gene_stats.npy is not in the list: the
exports leave its columns empty.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

ROWS = """
SET default_transaction_read_only = on;
SELECT json_build_object('kind', kind, 'id', id, 'task', task, 'generation', generation) FROM (
  SELECT 'run' AS kind, id::text, task, COALESCE(artifact_generation, '') AS generation FROM runs WHERE state = 'done'
  UNION ALL
  SELECT 'batch', id::text, task, COALESCE(artifact_generation, '') FROM batches WHERE state = 'done'
  UNION ALL
  SELECT 'sample', id, '', COALESCE(artifact_generation, '') FROM samples
) AS done ORDER BY kind, id;
"""


def columns(*names: str) -> list[str]:
    return [f"columns/{name}.bin" for name in names]


NECESSARY = {
    ("run", "embedding"): ["view.json", "agent.json", *columns("cluster", "umap_1", "umap_2", "pca_1", "pca_2")],
    ("run", "simulation"): ["view.json", "agent.json", "gene_r.npy"],
    ("run", "classification"): ["view.json", "agent.json", *columns("pred_class", "confidence", "margin")],
    ("batch", "embedding"): [
        "view.json",
        *columns("x", "y", "sample", "cluster", "umap_1", "umap_2", "pca_1", "pca_2"),
    ],
    ("batch", "classification"): ["view.json", *columns("x", "y", "sample", "pred_class", "confidence", "margin")],
    ("batch", "simulation"): ["view.json"],
}


def output(command: list[str], stdin: str | None = None) -> str:
    return subprocess.run(command, input=stdin, check=True, stdout=subprocess.PIPE, text=True).stdout


def read_documents(bucket: str, keys: list[str]) -> dict[str, dict]:
    """The JSON document of each key. `gcloud storage cat` writes the objects in the order of its arguments."""
    found, decoder = {}, json.JSONDecoder()
    for start in range(0, len(keys), 50):
        part = keys[start : start + 50]
        text, at = output(["gcloud", "storage", "cat", *(f"gs://{bucket}/{key}" for key in part)]), 0
        for key in part:
            while text[at].isspace():
                at += 1
            found[key], at = decoder.raw_decode(text, at)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--namespace", default="singlomers-web")
    parser.add_argument("--bucket", default="singlomers-gke-hot")
    args = parser.parse_args()

    psql = ["psql", "-d", "app", "-qAt", "-v", "ON_ERROR_STOP=1"]
    pod = ["kubectl", "-n", args.namespace, "exec", "-i", "singlomers-pg-1", "-c", "postgres", "--"]
    rows = [json.loads(line) for line in output([*pod, *psql], ROWS).splitlines() if line.strip()]
    listing = output(["gcloud", "storage", "ls", f"gs://{args.bucket}/gen/**"])
    objects = {line.removeprefix(f"gs://{args.bucket}/") for line in listing.split()}

    # The manifest of a generation names its files, and a file can be in an older generation: a recluster writes only
    # the new clusters. A sample has columns/manifest.json, and a generation of the backfill can have no manifest.
    names = {"sample": "columns/manifest.json"}
    keys = [f"gen/{row['generation']}/{names.get(row['kind'], 'manifest.json')}" for row in rows]
    manifests = read_documents(args.bucket, sorted({key for key in keys if key in objects}))

    def stored(row: dict, key: str, name: str) -> str:
        """The key of a file of a generation, from its manifest."""
        files = manifests.get(key, {}).get("files") or {}
        return files.get(name) or files.get(name.removeprefix("columns/")) or f"gen/{row['generation']}/{name}"

    views = {
        key: stored(row, key, "view.json")
        for row, key in zip(rows, keys, strict=True)
        if (row["kind"], row["task"]) == ("run", "classification")
    }
    labels = read_documents(args.bucket, sorted({view for view in views.values() if view in objects}))

    missing, counts = 0, {}
    for row, key in zip(rows, keys, strict=True):
        need = (
            [key]
            if row["kind"] == "sample"
            else [stored(row, key, name) for name in NECESSARY[row["kind"], row["task"]]]
        )
        if row["kind"] == "sample" and key in manifests:
            need.append(manifests[key].get("cell_id_key") or "the cell_id_key of the manifest")
        if view := labels.get(views.get(key, "")):
            need += [stored(row, key, f"columns/prob_{k}.bin") for k in range(len(view["classification"]["labels"]))]
        absent = [name for name in need if name not in objects] if row["generation"] else ["a generation"]
        kind = f"{row['task']} {row['kind']}".strip()
        total, bad = counts.get(kind, (0, 0))
        counts[kind] = (total + 1, bad + bool(absent))
        if absent:
            missing += 1
            print(f"{kind} {row['id']} misses {', '.join(absent)}")
    for kind, (total, bad) in sorted(counts.items()):
        print(f"{kind}: {total} done, {bad} with a missing file")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
