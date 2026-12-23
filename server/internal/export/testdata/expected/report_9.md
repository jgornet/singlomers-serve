# Run 9: classification of three sample.h5ad

## Run

| Field | Value |
|---|---|
| model | cifm-v1 |
| state | done |
| cells | 4 |
| genes | 2 |

## Sanity and anomalies

- Sanity passed: True. Warnings: 1.
- Anomaly: low_median_confidence

## Results

| Class | Cells | Median confidence | Median margin |
|---|---|---|---|
| T | 2 | 0.2857 | 0.6191 |
| B | 1 | 0.0 | 0.3333 |
| T, "naive" | 1 | 0.2857 | 0.6191 |

## Artifacts

| Artifact | Path |
|---|---|
| view | /api/runs/9/view |
| raw_output | /api/runs/9/output |
| annotated_h5ad | /api/runs/9/download |
| table_csv | /api/runs/9/table.csv |
| digest_json | /api/runs/9/agent |
| report_md | /api/runs/9/report.md |
| records_jsonl | /api/runs/9/records.jsonl |
