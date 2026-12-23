# Run 4: simulation of odd sample.h5ad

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
- Anomaly: negative_median_delta_r

## Results

- Median gene r: model 0.3334, baseline 0.4167

| Gene | r model | r baseline | delta r |
|---|---|---|---|
| MALAT1 | 1.0 | 0.3334 | 0.6666 |
| g:5 | 0.1234 | 0.0 | 0.1234 |
| MALAT1 | 0.3334 | 0.5 | -0.1666 |
| g/4 | 0.0 | 1.0 | -1.0 |

## Artifacts

| Artifact | Path |
|---|---|
| view | /api/runs/4/view |
| raw_output | /api/runs/4/output |
| annotated_h5ad | /api/runs/4/download |
| table_csv | /api/runs/4/table.csv |
| digest_json | /api/runs/4/agent |
| report_md | /api/runs/4/report.md |
| records_jsonl | /api/runs/4/records.jsonl |
