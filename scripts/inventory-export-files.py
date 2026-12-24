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
    ("sample", ""): ["columns/manifest.json"],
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

    # 2 kinds of resource name more files in a document: the labels of a classification, and the cell IDs of a sample.
    documents = {}
    for row in rows:
        name = {"sample": "columns/manifest.json", "run": "view.json"}.get(row["kind"])
        if name and (row["kind"] == "sample" or row["task"] == "classification"):
            key = f"gen/{row['generation']}/{name}"
            if key in objects:
                documents[key] = row
    read = read_documents(args.bucket, list(documents))

    missing, counts = 0, {}
    for row in rows:
        prefix = f"gen/{row['generation']}/"
        need = [prefix + name for name in NECESSARY[row["kind"], row["task"]]]
        if row["kind"] == "sample" and (manifest := read.get(prefix + "columns/manifest.json")):
            need.append(manifest.get("cell_id_key") or prefix + "the cell_id_key of the manifest")
        if row["task"] == "classification" and row["kind"] == "run" and (view := read.get(prefix + "view.json")):
            need += [prefix + f"columns/prob_{k}.bin" for k in range(len(view["classification"]["labels"]))]
        absent = [key for key in need if key not in objects] if row["generation"] else ["a generation"]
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
