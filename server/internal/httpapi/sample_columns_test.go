package httpapi_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

type goldenRow struct {
	Row struct {
		ID, Name, Source, Summary string
		Conversion, Preprocessing *string
		Parent                    *string `json:"parent_sample_id"`
		CreatedAt                 string  `json:"created_at"`
		Bytes, Cells, Genes       int
	}
	Sample map[string]any
}

// putSampleRows inserts the rows of sample_rows.json, each with 2 runs.
func putSampleRows(t *testing.T, st *store.Store) []goldenRow {
	t.Helper()
	var rows []goldenRow
	if err := json.Unmarshal(golden(t, "sample_rows.json"), &rows); err != nil {
		t.Fatal(err)
	}
	for _, g := range rows {
		if _, err := st.Pool().Exec(context.Background(), `
			INSERT INTO samples (id, name, source, conversion, bytes, cells, genes, summary, preview, artifact_generation,
			                     parent_sample_id, preprocessing, created_at)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $8::jsonb->'preview', $1 || '-gen', $9, $10, $11)`,
			g.Row.ID, g.Row.Name, g.Row.Source, g.Row.Conversion, g.Row.Bytes, g.Row.Cells, g.Row.Genes, g.Row.Summary,
			g.Row.Parent, g.Row.Preprocessing, g.Row.CreatedAt); err != nil {
			t.Fatal(err)
		}
		if _, err := st.Pool().Exec(context.Background(), `
			INSERT INTO runs (sample_id, model, task, arguments, input, state)
			SELECT $1, 'm', 'embedding', '{}', '{}', 'done' FROM generate_series(1, 2)`, g.Row.ID); err != nil {
			t.Fatal(err)
		}
	}
	return rows
}

func get(h http.Handler, path string) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "http://singlomers.com"+path, nil))
	return rec
}

// T2: the names of a sample column give the bytes of sample_column(). The older names keep their answers.
func TestSampleColumns(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	putGoldens(t, fake)
	putSampleRows(t, st)
	column := func(name string) *httptest.ResponseRecorder {
		name, query, _ := strings.Cut(name, "?")
		return get(h, "/api/samples/odd/columns/"+url.PathEscape(name)+"?"+query)
	}

	var want map[string][]byte
	if err := json.Unmarshal(golden(t, "sample_columns.json"), &want); err != nil {
		t.Fatal(err)
	}
	for name, raw := range want {
		if rec := column(name); rec.Code != 200 || !bytes.Equal(rec.Body.Bytes(), raw) {
			t.Errorf("%s: %d %x, want %x", name, rec.Code, rec.Body.Bytes(), raw)
		}
	}
	if len(want) != 15 || bytes.Equal(want["x"], want["obs:x"]) {
		t.Errorf("%d golden columns", len(want))
	}
	if rec := get(h, "/api/samples/odd/columns/gene:g/4"); !bytes.Equal(rec.Body.Bytes(), want["gene:g/4"]) {
		t.Errorf("a name with a slash that is not escaped gives %d", rec.Code)
	}
	for _, name := range []string{"z", "obs:other", "gene:other", "gene:", "99", "x?coordinates_key=other"} {
		if rec := column(name); rec.Code != 404 {
			t.Errorf("%s: %d", name, rec.Code)
		}
	}

	// The older names: the stored bytes of an obs column, with int32 codes, and the values of a gene position as JSON.
	if rec := column("layer"); rec.Code != 200 || rec.Body.Len() != 6*4 {
		t.Errorf("layer: %d with %d bytes", rec.Code, rec.Body.Len())
	}
	if rec := column("a score"); !bytes.Equal(rec.Body.Bytes(), want["obs:a score"]) {
		t.Errorf("a score: %d", rec.Code)
	}
	var values []float32
	if rec := column("1"); json.Unmarshal(rec.Body.Bytes(), &values) != nil || !reflect.DeepEqual(values, []float32{1.5, 0, 0, 2, 0, 0}) {
		t.Errorf("gene position 1: %d %s", rec.Code, rec.Body.String())
	}
}

// T2: the Sample object is the one of format_sample(), in the list and for 1 sample.
func TestSampleObject(t *testing.T) {
	srv, st, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	rows := putSampleRows(t, st)
	check := func(where string, got map[string]any, g goldenRow, preview bool) {
		t.Helper()
		if got["run_count"] != 2.0 || got["artifact_generation"] != g.Row.ID+"-gen" || got["storage_bytes"] != 0.0 {
			t.Errorf("%s: the fields of the Go server are %v", where, got)
		}
		want := map[string]any{}
		for key, value := range g.Sample {
			want[key] = value
			if key == "created_at" {
				want[key] = got[key] // the format of the time is not the same
			}
		}
		if !preview {
			summary := map[string]any{}
			for key, value := range g.Sample["summary"].(map[string]any) {
				if key != "preview" {
					summary[key] = value
				}
			}
			want["summary"] = summary
		}
		for key, value := range want {
			if !reflect.DeepEqual(got[key], value) {
				t.Errorf("%s: %s = %v, want %v", where, key, got[key], value)
			}
		}
	}
	for _, query := range []string{"", "?compact=1"} {
		var list []map[string]any
		if code := call(t, h, "GET", "/api/samples"+query, nil, &list); code != 200 || len(list) != len(rows) {
			t.Fatalf("list%s: %d with %d samples", query, code, len(list))
		}
		byID := map[string]map[string]any{}
		for _, item := range list {
			byID[item["id"].(string)] = item
		}
		for _, g := range rows {
			check("list"+query+" "+g.Row.ID, byID[g.Row.ID], g, query == "")
			var one map[string]any
			if code := call(t, h, "GET", "/api/samples/"+g.Row.ID+query, nil, &one); code != 200 {
				t.Fatalf("%s: %d", g.Row.ID, code)
			}
			check("get"+query+" "+g.Row.ID, one, g, query == "")
		}
	}
}
