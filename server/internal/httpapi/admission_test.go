package httpapi_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// call sends 1 JSON request to the routes and decodes the answer into out (nil: not decoded).
func call(t *testing.T, h http.Handler, method, path string, body any, out any) int {
	t.Helper()
	raw, _ := json.Marshal(body)
	req := httptest.NewRequest(method, "http://singlomers.com"+path, bytes.NewReader(raw))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Singlomers-Web", "1")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if out != nil {
		if err := json.Unmarshal(rec.Body.Bytes(), out); err != nil {
			t.Fatalf("%s %s: %d %s", method, path, rec.Code, rec.Body.String())
		}
	}
	return rec.Code
}

// seedSample inserts a sample with a manifest in the fake object store.
func seedSample(t *testing.T, st *store.Store, fake *storage.FakeS3, id string, cells int, summary string) {
	t.Helper()
	ctx := context.Background()
	if _, err := st.Pool().Exec(ctx, `
		INSERT INTO samples (id, name, source, bytes, cells, genes, summary, artifact_generation)
		VALUES ($1, $1, 'h5ad', 10, $2, 2, $3, $1 || '-gen')`, id, cells, summary); err != nil {
		t.Fatal(err)
	}
	man, _ := json.Marshal(storage.SampleManifest{
		Version: 1, Cells: cells, Genes: 2, RequestKey: "gen/" + id + "-gen/request.h5ad",
		Var:  map[string][]string{"index": {"A", "B"}, "ensembl": {"ENSG1", "ENSG2"}},
		Obsm: map[string]storage.ObsmMeta{"X_pos": {Dims: 2, Finite: true}},
	})
	fake.Put("singlomers-gke-hot", "gen/"+id+"-gen/columns/manifest.json", man)
	fake.Put("singlomers-gke-hot", "gen/"+id+"-gen/request.h5ad", []byte("REQUEST"))
}

// T4: the shared admission of runs and batches.
func TestAdmission(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	ctx := context.Background()
	seedSample(t, st, fake, "two", 2, `{}`)
	seedSample(t, st, fake, "three", 3, `{}`)
	seedSample(t, st, fake, "four", 4, `{"coordinates":["X_umap","spatial"],"gene_key":"ids"}`)
	if _, err := st.Pool().Exec(ctx, `
		INSERT INTO classifiers (id, name, source, hidden_size, classes, s3_uri, sha256)
		VALUES ('c1', 'c1', 'upload', 8, '["a","b"]', 's3://b/k', 'abc'), ('c2', 'c2', 'upload', 8, '[]', '', '')`); err != nil {
		t.Fatal(err)
	}

	type report struct {
		Passed bool
		Checks []struct{ Name, Status, Code, Level string }
	}
	run := func(sample, task string) map[string]any {
		return map[string]any{
			"sample_id": sample, "model": "m", "task": task,
			"input": map[string]any{"gene_key": "ensembl", "coordinates_key": "X_pos", "sample_key": nil},
		}
	}
	for _, tc := range []struct {
		sample, task string
		passed       bool
		create       int
	}{
		{"two", "embedding", false, 400},
		{"three", "embedding", true, 201},
		{"two", "simulation", true, 201},
	} {
		var got report
		if code := call(t, h, "POST", "/api/runs/check", run(tc.sample, tc.task), &got); code != 200 || got.Passed != tc.passed {
			t.Fatalf("check %s/%s: %d %+v", tc.sample, tc.task, code, got)
		}
		if last := got.Checks[len(got.Checks)-1]; !tc.passed && (last.Status != "fail" || last.Level != "error" || last.Code != "embedding_cells") {
			t.Fatalf("the failed check is %+v", last)
		}
		if code := call(t, h, "POST", "/api/runs", run(tc.sample, tc.task), nil); code != tc.create {
			t.Fatalf("create %s/%s: %d, want %d", tc.sample, tc.task, code, tc.create)
		}
	}
	for name, body := range map[string]struct {
		body map[string]any
		code int
	}{
		"unknown sample":       {run("none", "embedding"), 404},
		"unknown task":         {run("three", "other"), 400},
		"unknown classifier":   {map[string]any{"sample_id": "three", "model": "m", "task": "classification", "classifier_id": "none"}, 400},
		"classifier, no file":  {map[string]any{"sample_id": "three", "model": "m", "task": "classification", "classifier_id": "c2"}, 400},
		"classifier with file": {map[string]any{"sample_id": "three", "model": "m", "task": "classification", "classifier_id": "c1"}, 201},
	} {
		if code := call(t, h, "POST", "/api/runs", body.body, nil); code != body.code {
			t.Fatalf("%s: %d, want %d", name, code, body.code)
		}
	}

	batch := func(task string, ids ...string) map[string]any {
		return map[string]any{
			"name": "b", "model": "m", "task": task, "sample_ids": ids, "classifier_id": "c1",
			"input_policy": map[string]any{"gene_key": "auto", "coordinates_key": "auto", "sample_key": nil},
		}
	}
	var check struct {
		Passed bool
		Totals map[string]any
		Items  []struct {
			SampleID string `json:"sample_id"`
			Passed   bool
			Form     string
			Checks   []struct{ Code, Level string }
			Resolved map[string]any `json:"resolved_input"`
		}
	}
	if code := call(t, h, "POST", "/api/batches/check", batch("embedding", "two", "three"), &check); code != 200 || check.Passed {
		t.Fatalf("batch check: %d %+v", code, check)
	}
	if two := check.Items[0]; two.Passed || two.SampleID != "two" || len(two.Checks) != 1 || two.Checks[0].Code != "embedding_cells" {
		t.Fatalf("the 2-cell member is not flagged: %+v", two)
	}
	if three := check.Items[1]; !three.Passed || three.Form != "body" || three.Resolved["gene_key"] != "ensembl" || three.Resolved["coordinates_key"] != "X_pos" {
		t.Fatalf("the 3-cell member: %+v", three)
	}
	if check.Totals["blocked_samples"] != 1.0 || check.Totals["samples"] != 2.0 {
		t.Fatalf("totals = %v", check.Totals)
	}
	for name, tc := range map[string]struct {
		body map[string]any
		code int
	}{
		"2-cell embedding": {batch("embedding", "two", "three"), 400},
		"duplicate":        {batch("embedding", "three", "three"), 400},
		"unknown sample":   {batch("embedding", "three", "none"), 404},
		"empty":            {batch("embedding"), 400},
		"empty members":    {map[string]any{"name": "b", "model": "m", "task": "embedding", "members": []any{}}, 400},
	} {
		if code := call(t, h, "POST", "/api/batches", tc.body, nil); code != tc.code {
			t.Fatalf("batch, %s: %d, want %d", name, code, tc.code)
		}
	}
	var made struct {
		ID           int64
		ClassifierID string `json:"classifier_id"`
		TotalRuns    int    `json:"total_runs"`
		Runs         []struct {
			ClassifierID string `json:"classifier_id"`
			Input        map[string]any
		}
	}
	if code := call(t, h, "POST", "/api/batches", batch("classification", "three", "four"), &made); code != 201 {
		t.Fatalf("batch create: %d", code)
	}
	if made.ClassifierID != "c1" || made.TotalRuns != 2 || len(made.Runs) != 2 {
		t.Fatalf("batch = %+v", made)
	}
	for _, member := range made.Runs {
		if member.ClassifierID != "c1" {
			t.Fatalf("a member has no classifier: %+v", member)
		}
	}
	var four string
	_ = st.Pool().QueryRow(ctx, `SELECT input->>'gene_key' || ' ' || (input->>'coordinates_key') FROM runs WHERE batch_id = $1 AND sample_id = 'four'`, made.ID).Scan(&four)
	if four != "ids spatial" {
		t.Fatalf("the input of the member = %q", four)
	}
	members := map[string]any{"name": "m", "model": "m", "task": "embedding", "members": []any{
		map[string]any{"sample_id": "three", "input": map[string]any{"gene_key": "ensembl", "coordinates_key": "X_pos"}},
		map[string]any{"sample_id": "four"},
	}}
	if code := call(t, h, "POST", "/api/batches", members, nil); code != 201 {
		t.Fatalf("batch with members: %d", code)
	}
}
