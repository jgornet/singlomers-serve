package httpapi_test

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// putWorld inserts the samples, the batches and the runs of rows.json, each in the state done, and their objects.
func putWorld(t *testing.T, st *store.Store, fake *storage.FakeS3) {
	t.Helper()
	putGoldens(t, fake)
	raw, err := os.ReadFile(filepath.Join(goldenDir, "rows.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, sql := range []string{
		`INSERT INTO samples (id, name, source, bytes, cells, genes, summary, preview, artifact_generation)
		 SELECT r->>'id', r->>'name', r->>'source', (r->>'bytes')::int, (r->>'cells')::int, (r->>'genes')::int,
		        (r->>'summary')::jsonb - 'preview', (r->>'summary')::jsonb->'preview', (r->>'id') || '-gen'
		 FROM jsonb_array_elements($1::jsonb->'samples') r`,
		`INSERT INTO batches (id, name, model, task, arguments, input_policy, state, total_runs, artifact_generation, created_at)
		 OVERRIDING SYSTEM VALUE
		 SELECT (r->>'id')::int, r->>'name', r->>'model', r->>'task', (r->>'arguments')::jsonb, '{}', r->>'state', 3,
		        'batch-' || (r->>'id'), now()
		 FROM jsonb_array_elements($1::jsonb->'batches') r`,
		`INSERT INTO runs (id, sample_id, batch_id, batch_order, model, task, arguments, input, state, artifact_generation)
		 OVERRIDING SYSTEM VALUE
		 SELECT (r->>'id')::int, r->>'sample_id', b.id, (r->>'batch_order')::int, r->>'model', r->>'task',
		        (r->>'arguments')::jsonb, (r->>'input')::jsonb, r->>'state', 'run-' || (r->>'id')
		 FROM jsonb_array_elements($1::jsonb->'runs') r LEFT JOIN batches b ON b.id = (r->>'batch_id')::int`,
	} {
		if _, err := st.Pool().Exec(context.Background(), sql, string(raw)); err != nil {
			t.Fatal(err)
		}
	}
}

// T7: the route of the run table: the golden bytes, the name of the file, and the errors before the first byte.
func TestRunTableRoute(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	putWorld(t, st, fake)
	for path, want := range map[string]string{
		"1/table.csv": "run_table_1.csv", "8/table.csv": "run_table_8.csv", "4/table.csv": "run_table_4.csv",
		"4/table.csv?step=1": "run_table_4_step_1.csv", "1/table.csv?step=1": "run_table_1.csv",
	} {
		rec := get(h, "/api/runs/"+path)
		if rec.Code != 200 || !bytes.Equal(rec.Body.Bytes(), golden(t, want)) {
			t.Errorf("%s: %d %.300s", path, rec.Code, rec.Body)
		}
	}
	rec := get(h, "/api/runs/1/table.csv")
	if got := rec.Header().Get("Content-Disposition"); got != `attachment; filename="odd_sample-embedding-1.csv"` {
		t.Errorf("Content-Disposition %q", got)
	}
	if got := rec.Header().Get("Content-Type"); got != "text/csv; charset=utf-8" {
		t.Errorf("Content-Type %q", got)
	}
	if _, err := st.Pool().Exec(context.Background(), `UPDATE runs SET state = 'deriving' WHERE id = 2`); err != nil {
		t.Fatal(err)
	}
	for path, code := range map[string]int{
		"4/table.csv?step=3": 400, "4/table.csv?step=0": 400, "4/table.csv?step=x": 400, "2/table.csv": 404, "99/table.csv": 404,
	} {
		if rec := get(h, "/api/runs/"+path); rec.Code != code || rec.Header().Get("Content-Type") != "application/json" {
			t.Errorf("%s: %d as %s, want %d", path, rec.Code, rec.Header().Get("Content-Type"), code)
		}
	}
	var names map[string]string
	if err := json.Unmarshal(golden(t, "download_names.json"), &names); err != nil {
		t.Fatal(err)
	}
	for name, want := range names {
		if got := httpapi.DownloadName(name, "embedding", 7, "csv"); got != want {
			t.Errorf("%q: %q, want %q", name, got, want)
		}
	}
}

// T7: a fault after the first byte stops the connection, so a client does not take a part for the whole.
func TestRunTableStopsTheConnection(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	putWorld(t, st, fake)
	const cells = 70_000 // 2 blocks, and the names end in the second one
	raw := make([]byte, 4*cells)
	fake.Put("singlomers-gke-hot", "gen/big/raw", raw)
	ids, _ := json.Marshal(strings.Split(strings.Repeat("c ", 66_000), " "))
	fake.Put("singlomers-gke-hot", "gen/big/ids", ids)
	man, _ := json.Marshal(storage.SampleManifest{Cells: cells, CellIDKey: "gen/big/ids",
		Obsm: map[string]storage.ObsmMeta{"X_umap": {XKey: "gen/big/raw", YKey: "gen/big/raw"}}})
	fake.Put("singlomers-gke-hot", "gen/odd-gen/columns/manifest.json", man)
	for _, name := range []string{"cluster", "umap_1", "umap_2", "pca_1", "pca_2"} {
		fake.Put("singlomers-gke-hot", "gen/run-1/columns/"+name+".bin", raw)
	}
	web := httptest.NewServer(srv.Routes())
	defer web.Close()
	req := httptest.NewRequest("GET", web.URL+"/api/runs/1/table.csv", nil)
	req.RequestURI, req.Host = "", "singlomers.com"
	resp, err := web.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 || len(body) == 0 || err == nil {
		t.Errorf("%d with %d bytes and the error %v", resp.StatusCode, len(body), err)
	}
}
