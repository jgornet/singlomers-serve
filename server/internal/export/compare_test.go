package export_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/export"
)

// sameJSON compares the JSON of a value with a golden object.
func sameJSON(t *testing.T, what string, got any, want json.RawMessage) {
	t.Helper()
	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var a, b any
	if err := errors.Join(json.Unmarshal(raw, &a), json.Unmarshal(want, &b)); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Errorf("%s:\ngot  %s\nwant %s", what, raw, want)
	}
}

func goldenObjects(t *testing.T, name string) map[string]json.RawMessage {
	t.Helper()
	var out map[string]json.RawMessage
	if err := json.Unmarshal(expected(t, name), &out); err != nil || len(out) == 0 {
		t.Fatal(len(out), err)
	}
	return out
}

// T9: the comparison of a run and a batch equals the one of Python. The sample `three` has no truth column.
func TestCompareGoldens(t *testing.T) {
	obj, _ := goldenStore(t)
	ctx, runs := context.Background(), goldenRuns(t)
	for name, want := range goldenObjects(t, "compare_runs.json") {
		id, obs, _ := strings.Cut(name, "/")
		run, _ := strconv.ParseInt(id, 10, 64)
		got, err := export.CompareRun(ctx, nil, obj, runs[run], obs)
		if err != nil {
			t.Errorf("%s: %v", name, err)
		}
		sameJSON(t, name, got, want)
	}
	for obs, want := range goldenObjects(t, "compare_batch_3.json") {
		got, err := export.CompareBatch(ctx, nil, obj, goldenBatch(t, 3), obs)
		if err != nil {
			t.Errorf("batch, %s: %v", obs, err)
		}
		sameJSON(t, "batch, "+obs, got, want)
	}
}

func TestCompareRefuses(t *testing.T) {
	obj, fake := goldenStore(t)
	ctx, run := context.Background(), goldenRuns(t)[7]
	for obs, want := range map[string]error{
		"": export.ErrNoColumn, "missing": export.ErrNoColumn, "a score": export.ErrBadTruth, "x": export.ErrBadTruth,
	} {
		if _, err := export.CompareRun(ctx, nil, obj, run, obs); !errors.Is(err, want) {
			t.Errorf("run, %q: %v", obs, err)
		}
		if _, err := export.CompareBatch(ctx, nil, obj, goldenBatch(t, 3), obs); !errors.Is(err, want) {
			t.Errorf("batch, %q: %v", obs, err)
		}
	}
	// A bool column of an older ingest has numbers, and view.json has its categories.
	view := `{"classification": {"labels": ["False", "True", "other"]}, "columns": [{"name": "obs:x", "kind": "category"}]}`
	fake.Put("hot", "gen/run-7/view.json", []byte(view))
	if got, err := export.CompareRun(ctx, nil, obj, run, "x"); err != nil || got.PerClass[1].Support != 6 {
		t.Errorf("an older bool column: %+v, %v", got, err)
	}
	// A column of names has too many labels for a matrix.
	labels := make([]string, 1_001)
	for i := range labels {
		labels[i] = fmt.Sprint("cell ", i)
	}
	if _, err := export.ManyLabels(labels); !errors.Is(err, export.ErrBadTruth) {
		t.Errorf("1,001 labels: %v", err)
	}
}
