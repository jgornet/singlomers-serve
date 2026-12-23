package httpapi_test

import (
	"archive/tar"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"reflect"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
)

// T8: the archive has the manifest, the summary and the output of each done member. A member that is not done is in
// the list `excluded`.
func TestBatchArchive(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h, ctx := srv.Routes(), context.Background()
	putWorld(t, st, fake)
	big := bytes.Repeat([]byte("0123456789abcdef"), 40_000)
	fake.Put("singlomers-gke", "runs/1/output.npy", big)
	fake.Put("singlomers-gke", "runs/2/output-a1.npy", []byte("second"))
	if _, err := st.Pool().Exec(ctx, `UPDATE runs SET output_key = 'runs/2/output-a1.npy' WHERE id = 2`); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Pool().Exec(ctx, `UPDATE runs SET state = 'failed', error = 'no GPU' WHERE id = 3`); err != nil {
		t.Fatal(err)
	}
	for _, query := range []string{"", "?kind=output"} {
		rec := get(h, "/api/batches/1/archive.tar"+query)
		if got := rec.Header().Get("Content-Disposition"); rec.Code != 200 || got != `attachment; filename="Cohort_1__all-embedding-1.tar"` {
			t.Fatalf("%d with the name %q: %.200s", rec.Code, got, rec.Body)
		}
		var names []string
		files := map[string][]byte{}
		for archive := tar.NewReader(rec.Body); ; {
			header, err := archive.Next()
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			raw, err := io.ReadAll(archive)
			if err != nil || int64(len(raw)) != header.Size {
				t.Fatalf("%s: %d of %d bytes, %v", header.Name, len(raw), header.Size, err)
			}
			names, files[header.Name] = append(names, header.Name), raw
		}
		want := []string{"manifest.json", "summary.csv", "odd_sample-embedding-1.npy", "two_sample-embedding-2.npy"}
		if !reflect.DeepEqual(names, want) {
			t.Fatalf("the files are %v", names)
		}
		if !bytes.Equal(files[want[1]], golden(t, "batch_summary_1.csv")) || !bytes.Equal(files[want[2]], big) || string(files[want[3]]) != "second" {
			t.Error("a file has other bytes")
		}
		var manifest map[string]any
		if err := json.Unmarshal(files["manifest.json"], &manifest); err != nil {
			t.Fatal(err)
		}
		member := func(id int, sample string) map[string]any {
			return map[string]any{"run_id": float64(id), "sample_id": sample, "sample_name": sample + " sample.h5ad"}
		}
		failed := member(3, "three")
		failed["state"], failed["error"] = "failed", "no GPU"
		if wanted := (map[string]any{
			"batch":   map[string]any{"id": 1.0, "name": "Cohort 1, all", "model": "cifm-v1", "task": "embedding", "arguments": "{}"},
			"members": []any{member(1, "odd"), member(2, "two")}, "excluded": []any{failed}, "kind": "output",
		}); !reflect.DeepEqual(manifest, wanted) {
			t.Errorf("manifest.json is %v", manifest)
		}
	}
	for path, code := range map[string]int{
		"1/archive.tar?kind=other": 400, "1/archive.tar?kind=annotated": 202, "9/archive.tar": 404,
		"2/archive.tar": 404, // the outputs of batch 2 are not in the store, and no byte is sent
	} {
		if rec := get(h, "/api/batches/"+path); rec.Code != code || rec.Header().Get("Content-Type") != "application/json" {
			t.Errorf("%s: %d, want %d", path, rec.Code, code)
		}
	}
	if _, err := st.Pool().Exec(ctx, `UPDATE batches SET state = 'deriving' WHERE id = 1`); err != nil {
		t.Fatal(err)
	}
	for _, query := range []string{"", "?kind=annotated"} {
		if rec := get(h, "/api/batches/1/archive.tar"+query); rec.Code != 409 {
			t.Errorf("a batch that is not done, %q: %d", query, rec.Code)
		}
	}
}
