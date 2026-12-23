# Run 5: simulation of two sample.h5ad

## Run

| Field | Value |
|---|---|
| model | cifm-v1 |
| state | done |
| cells | 5 |
| genes | 3 |

## Sanity and anomalies

- Sanity passed: True. Warnings: 0.
- Anomaly: negative_median_delta_r

## Results

- Median gene r: model 0.0, baseline 0.1234

| Gene | r model | r baseline | delta r |
|---|---|---|---|
| MALAT1 | 0.1234 | 0.0 | 0.1234 |
| SOX2 | -0.05 | 0.1234 | -0.1734 |
| TP53 | 0.0 | 1.0 | -1.0 |

## Artifacts

| Artifact | Path |
|---|---|
| view | /api/runs/5/view |
| raw_output | /api/runs/5/output |
| annotated_h5ad | /api/runs/5/download |
| table_csv | /api/runs/5/table.csv |
| digest_json | /api/runs/5/agent |
| report_md | /api/runs/5/report.md |
| records_jsonl | /api/runs/5/records.jsonl |
