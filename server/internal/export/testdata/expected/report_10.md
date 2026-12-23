# Run 10: simulation of odd sample.h5ad

## Run

| Field | Value |
|---|---|
| model | cifm-v1 |
| state | done |
| cells | 6 |
| genes | 5 |

## Sanity and anomalies

- Sanity passed: True. Warnings: 0.
- Anomaly: high_isolated_cell_fraction

## Results

- Median gene r: model 0.1234, baseline 0.1234

| Gene | r model | r baseline | delta r |
|---|---|---|---|
| g:5 | 0.7501 | -0.05 | 0.8001 |
| TP53 | 1.0 | 0.3334 | 0.6666 |
| MALAT1 | 0.1234 | 0.0 | 0.1234 |
| g/4 | -0.05 | 0.1234 | -0.1734 |
| MALAT1 | 0.0 | 1.0 | -1.0 |

## Artifacts

| Artifact | Path |
|---|---|
| view | /api/runs/10/view |
| raw_output | /api/runs/10/output |
| annotated_h5ad | /api/runs/10/download |
| table_csv | /api/runs/10/table.csv |
| digest_json | /api/runs/10/agent |
| report_md | /api/runs/10/report.md |
| records_jsonl | /api/runs/10/records.jsonl |
