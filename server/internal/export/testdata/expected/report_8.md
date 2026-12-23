# Run 8: classification of two sample.h5ad

## Run

| Field | Value |
|---|---|
| model | cifm-v1 |
| state | done |
| cells | 5 |
| genes | 3 |

## Sanity and anomalies

- Sanity passed: True. Warnings: 0.
- Anomaly: low_median_confidence

## Results

| Class | Cells | Median confidence | Median margin |
|---|---|---|---|
| T | 3 | 0.4286 | 0.7619 |
| B | 1 | 0.0 | 0.3333 |
| T, "naive" | 1 | 0.2857 | 0.6191 |

## Artifacts

| Artifact | Path |
|---|---|
| view | /api/runs/8/view |
| raw_output | /api/runs/8/output |
| annotated_h5ad | /api/runs/8/download |
| table_csv | /api/runs/8/table.csv |
| digest_json | /api/runs/8/agent |
| report_md | /api/runs/8/report.md |
| records_jsonl | /api/runs/8/records.jsonl |
