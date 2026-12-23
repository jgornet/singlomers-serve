package httpapi_test

import (
	"context"
	"encoding/json"
	"reflect"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
)

// T6: a completed job gives the full Sample, at the top level for the UI and in "sample" for the agent tools.
func TestJobSample(t *testing.T) {
	ctx := context.Background()
	srv, st, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	const up, dry, gone = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002", "00000000-0000-0000-0000-000000000003"
	for _, sql := range []string{
		`INSERT INTO samples (id, name, source, conversion, bytes, cells, genes, summary, preview) VALUES
			('s1','a.zip','xenium','{"min_counts":20}',10,3,2,'{"checks":[]}','[[1,2]]')`,
		`INSERT INTO cpu_jobs (id, kind, lane, ref_type, ref_id, state, spec, result) VALUES
			('` + up + `','ingest','bulk','sample','u','done','{}','{"sample_id":"s1","name":"worker","artifact_generation":"g"}'),
			('` + dry + `','preprocess_dry_run','interactive','sample','s1','done','{}','{"dry_run":true,"report":{"cells":1}}'),
			('` + gone + `','ingest','bulk','sample','v','done','{}','{"sample_id":"s9","name":"worker"}')`,
	} {
		if _, err := st.Pool().Exec(ctx, sql); err != nil {
			t.Fatal(err)
		}
	}
	read := func(path string) map[string]any {
		t.Helper()
		var out map[string]any
		rec := get(h, path)
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil || rec.Code != 200 {
			t.Fatalf("%s: %d %s", path, rec.Code, rec.Body)
		}
		return out
	}
	sample := read("/api/samples/s1")
	result, _ := read("/api/jobs/" + up)["result"].(map[string]any)
	if !reflect.DeepEqual(result["sample"], any(sample)) || sample["conversion"].(map[string]any)["min_counts"] != 20.0 {
		t.Errorf("sample %v\nwant %v", result["sample"], sample)
	}
	for key, value := range sample {
		if !reflect.DeepEqual(result[key], value) {
			t.Errorf("%s: %v at the top level, want %v", key, result[key], value)
		}
	}
	if len(sample["summary"].(map[string]any)["preview"].([]any)) != 1 {
		t.Error("no preview")
	}
	if got := read("/api/jobs/" + dry)["result"]; !reflect.DeepEqual(got, map[string]any{"dry_run": true, "report": map[string]any{"cells": 1.0}}) {
		t.Errorf("dry run %v", got)
	}
	if got := read("/api/jobs/" + gone)["result"]; !reflect.DeepEqual(got, map[string]any{"sample_id": "s9", "name": "worker"}) {
		t.Errorf("deleted sample %v", got)
	}
}
