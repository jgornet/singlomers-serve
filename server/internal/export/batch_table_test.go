package export_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/export"
)

func goldenBatch(t *testing.T, id int64) export.BatchExportInput {
	t.Helper()
	runs := goldenRuns(t)
	batch := export.BatchExportInput{ID: id, ArtifactGeneration: fmt.Sprintf("batch-%d", id)}
	for run := 3*id - 2; run <= 3*id; run++ {
		batch.Task = runs[run].Task
		batch.Members = append(batch.Members, export.BatchMember{RunExportInput: runs[run]})
	}
	return batch
}

// T7: the summary and the table of each batch equal the ones of iter_batch_summary_csv() and iter_batch_table_csv().
func TestBatchTableGoldens(t *testing.T) {
	obj, fake := goldenStore(t)
	ctx := context.Background()
	table := func(batch export.BatchExportInput, step int) ([]byte, error) {
		var out bytes.Buffer
		err := export.StreamBatchTableCSV(ctx, &out, nil, obj, batch, step)
		return out.Bytes(), err
	}
	for id := int64(1); id <= 3; id++ {
		batch := goldenBatch(t, id)
		var summary bytes.Buffer
		if err := export.StreamBatchSummaryCSV(ctx, &summary, nil, obj, batch); err != nil {
			t.Errorf("summary %d: %v", id, err)
		}
		sameText(t, fmt.Sprintf("summary %d", id), summary.Bytes(), expected(t, fmt.Sprintf("batch_summary_%d.csv", id)))
		got, err := table(batch, 0)
		if err != nil {
			t.Errorf("table %d: %v", id, err)
		}
		sameText(t, fmt.Sprintf("table %d", id), got, expected(t, fmt.Sprintf("batch_table_%d.csv", id)))
		for step := 1; step <= 3; step++ {
			got, err := table(batch, step)
			if batch.Task != "simulation" || step == 3 {
				if !errors.Is(err, export.ErrBadStep) || len(got) != 0 {
					t.Errorf("batch %d, step %d: %v with %d bytes", id, step, err, len(got))
				}
				continue
			}
			sameText(t, fmt.Sprintf("step %d: %v", step, err), got, expected(t, fmt.Sprintf("batch_table_2_step_%d.csv", step)))
		}
	}
	batch := goldenBatch(t, 1)
	batch.Members = batch.Members[:2]
	if got, err := table(batch, 0); err == nil || len(got) != 0 {
		t.Errorf("a member that is not done: %v with %d bytes", err, len(got))
	}
	fake.Put("hot", "gen/three-gen/columns/cell_ids.json", []byte(`["c0"]`))
	if err := export.StreamBatchTableCSV(ctx, io.Discard, nil, obj, goldenBatch(t, 1), 0); err == nil {
		t.Error("a sample with fewer names than cells gives no error")
	}
}

// T7: the medians and the ranges of the leaderboard have the interpolation of numpy and the rounding of Python.
func TestBatchLeaderboardStatistics(t *testing.T) {
	var cases [][2]json.RawMessage
	if err := json.Unmarshal(expected(t, "leaderboard_stats.json"), &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		var scores []json.RawMessage
		var want [4]string
		if err := errors.Join(json.Unmarshal(c[0], &scores), json.Unmarshal(c[1], &want)); err != nil {
			t.Fatal(err)
		}
		if got := export.LeaderboardStats(t, scores, "0.12345"); got != want {
			t.Errorf("%s: %v, want %v", c[0], got, want)
		}
	}
	if len(cases) != 54 {
		t.Errorf("%d cases", len(cases))
	}
}
