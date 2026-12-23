# Run 1: embedding of odd sample.h5ad

## Run

| Field | Value |
|---|---|
| model | cifm-v1 |
| state | done |
| cells | 6 |
| genes | 5 |

## Sanity and anomalies

- Sanity passed: True. Warnings: 0.
- No anomaly.

## Results

| Cluster | Cells | Spatial 15-NN | Top genes |
|---|---|---|---|
| 0 | 3 | 0.4 | g/4, MALAT1, g:5, TP53 |
| 1 | 1 | 0.0 | TP53, g:5 |
| 2 | 2 | 0.2 | g:5, g/4 |

## Artifacts

| Artifact | Path |
|---|---|
| view | /api/runs/1/view |
| raw_output | /api/runs/1/output |
| annotated_h5ad | /api/runs/1/download |
| table_csv | /api/runs/1/table.csv |
| digest_json | /api/runs/1/agent |
| report_md | /api/runs/1/report.md |
| records_jsonl | /api/runs/1/records.jsonl |
