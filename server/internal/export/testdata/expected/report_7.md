# Run 7: classification of odd sample.h5ad

## Run

| Field | Value |
|---|---|
| model | cifm-v1 |
| state | done |
| cells | 6 |
| genes | 5 |

## Sanity and anomalies

- Sanity passed: True. Warnings: 0.
- Anomaly: low_median_confidence

## Results

| Class | Cells | Median confidence | Median margin |
|---|---|---|---|
| T | 3 | 0.4286 | 0.7619 |
| B | 2 | 0.3571 | 0.6905 |
| T, "naive" | 1 | 0.2857 | 0.6191 |

## Artifacts

| Artifact | Path |
|---|---|
| view | /api/runs/7/view |
| raw_output | /api/runs/7/output |
| annotated_h5ad | /api/runs/7/download |
| table_csv | /api/runs/7/table.csv |
| digest_json | /api/runs/7/agent |
| report_md | /api/runs/7/report.md |
| records_jsonl | /api/runs/7/records.jsonl |
