package httpapi_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func send(h http.Handler, method, path, contentType string, body io.Reader) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, "http://singlomers.com"+path, body)
	req.Header.Set("Content-Type", contentType)
	req.Header.Set("X-Singlomers-Web", "1")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func preprocess(h http.Handler, id, body string) *httptest.ResponseRecorder {
	return send(h, "POST", "/api/samples/"+id+"/preprocess", "application/json", strings.NewReader(body))
}

func jobID(t *testing.T, rec *httptest.ResponseRecorder) string {
	t.Helper()
	var out struct {
		JobID string `json:"job_id"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil || rec.Code != 202 || out.JobID == "" {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	return out.JobID
}

func putPreprocessRows(t *testing.T, st *store.Store) {
	t.Helper()
	for _, sql := range []string{
		`INSERT INTO samples (id, name, source, bytes, cells, genes, summary, preview, storage_bytes) VALUES
			('raw','raw','h5ad',10,3,2,'{"raw_layers":["counts"],"nnz":240000000}','[[1,2]]',100),
			('old','old','upload',10,3,2,'{}',NULL,0), ('xen','xen','xenium',10,3,2,'{"nnz":5}',NULL,0),
			('big','big','h5ad',10,3,2,'{"raw_layers":["counts"],"nnz":240000001}',NULL,0),
			('derived','derived','preprocessed',10,3,2,'{"nnz":5}',NULL,0)`,
		`INSERT INTO training_jobs (id, name, recipe, base_model, base_image, sample_ids, hyperparams, state, s3_prefix, model_uri, deployed_model) VALUES
			(1,'a','finetune','m','i','[]','{}','done','p','s3://singlomers-gke/training/1/model','ft-a'),
			(2,'b','finetune','m','i','[]','{}','running','p',NULL,'ft-b')`,
	} {
		if _, err := st.Pool().Exec(context.Background(), sql); err != nil {
			t.Fatal(err)
		}
	}
}

// T4: the checks of a Preprocess & QC request.
func TestPreprocessAdmission(t *testing.T) {
	ctx := context.Background()
	srv, st, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	putPreprocessRows(t, st)
	for _, c := range []struct {
		id, body string
		code     int
	}{
		{"none", `{}`, 404}, {"derived", `{}`, 400}, {"derived", `{"dry_run":true}`, 400},
		{"raw", `{"staging_key":"runs/1/output.npy"}`, 400}, {"raw", `{"sample_id":"big"}`, 400}, {"raw", `[]`, 400},
		{"raw", `{} {}`, 400}, {"raw", `{"qc":3}`, 400}, {"raw", `{"qc":{"layer":4}}`, 400},
		{"raw", `{"qc":{"layer":"nope"}}`, 400}, {"raw", `{"target_model":"ft-b"}`, 400},
		{"big", `{}`, 413}, {"big", `{"qc":{"layer":null},"dry_run":true}`, 413}, {"big", `{"qc":{"layer":"counts"}}`, 202},
		{"raw", `{"qc":{"layer":null}}`, 202}, {"old", `{}`, 202}, {"xen", `{}`, 202},
	} {
		if rec := preprocess(h, c.id, c.body); rec.Code != c.code {
			t.Errorf("%s %s: %d %s, want %d", c.id, c.body, rec.Code, rec.Body, c.code)
		}
	}

	id := jobID(t, preprocess(h, "raw", `{"name":"n","preset":"visium","target_model":"ft-a","qc":{"min_genes":1,"layer":"counts"}}`))
	var kind, lane string
	var raw []byte
	if err := st.Pool().QueryRow(ctx, `SELECT kind, lane, spec FROM cpu_jobs WHERE id = $1`, id).Scan(&kind, &lane, &raw); err != nil {
		t.Fatal(err)
	}
	var spec struct {
		store.JobSpecEnvelope
		Parent        map[string]any `json:"parent"`
		Payload       map[string]any `json:"payload"`
		VocabularyKey string         `json:"vocabulary_key"`
		MaxNnz        int64          `json:"max_nnz"`
	}
	if err := json.Unmarshal(raw, &spec); err != nil {
		t.Fatal(err)
	}
	if kind != "preprocess" || lane != "bulk" || spec.MaxNnz != 240_000_000 || spec.VocabularyKey != "training/1/model/config.json" ||
		len(spec.AllowedReads) != 2 || spec.Parent["name"] != "raw" || spec.Parent["preview"] != nil ||
		fmt.Sprint(spec.Payload) != "map[name:n preset:visium qc:map[layer:counts min_genes:1] target_model:ft-a]" {
		t.Errorf("%s %s %s", kind, lane, raw)
	}

	// Equal fields in another order share the job. Another preset, and a dry run, are other jobs.
	if got := jobID(t, preprocess(h, "raw", `{"qc":{"layer":"counts","min_genes":1},"dry_run":false,"target_model":"ft-a","gene_key":null,"preset":"visium","name":"n","normalization":{}}`)); got != id {
		t.Error("an equal request made a new job")
	}
	other := jobID(t, preprocess(h, "raw", `{"name":"n","preset":"xenium"}`))
	dry := jobID(t, preprocess(h, "raw", `{"name":"n","preset":"xenium","dry_run":true}`))
	if other == id || dry == other {
		t.Error("different requests share a job")
	}
	if err := st.Pool().QueryRow(ctx, `SELECT lane FROM cpu_jobs WHERE id = $1 AND kind = 'preprocess_dry_run'`, dry).Scan(&lane); err != nil || lane != "interactive" {
		t.Errorf("dry run: %s %v", lane, err)
	}

	small, _, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	var config map[string]any
	if err := json.Unmarshal(get(small.Routes(), "/api/config").Body.Bytes(), &config); err != nil || config["max_preprocess_nnz"] != 240e6 {
		t.Errorf("config %v %v", config["max_preprocess_nnz"], err)
	}
}

// T4: at the storage budget, a run gives 507 after the errors of the sample, and a dry run continues.
func TestPreprocessStorageBudget(t *testing.T) {
	srv, st, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}, MaxDataBytes: 100})
	h := srv.Routes()
	putPreprocessRows(t, st)
	for body, code := range map[string]int{`{}`: 507, `{"dry_run":true}`: 202, `{"qc":{"layer":"nope"}}`: 400} {
		if rec := preprocess(h, "raw", body); rec.Code != code {
			t.Errorf("%s: %d %s", body, rec.Code, rec.Body)
		}
	}
}

// T4: 2 equal requests at the same time share a job, and a delete and a request at the same time never both succeed.
func TestPreprocessConcurrency(t *testing.T) {
	ctx := context.Background()
	srv, st, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	together := func(calls ...func() *httptest.ResponseRecorder) []*httptest.ResponseRecorder {
		out := make([]*httptest.ResponseRecorder, len(calls))
		start := make(chan struct{})
		var wg sync.WaitGroup
		for i, call := range calls {
			wg.Go(func() { <-start; out[i] = call() })
		}
		close(start)
		wg.Wait()
		return out
	}
	for i := range 25 {
		id := fmt.Sprintf("s%d", i)
		if _, err := st.Pool().Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ($1,$1,'h5ad',1,1,1,'{}')`, id); err != nil {
			t.Fatal(err)
		}
		body := `{"dry_run":` + fmt.Sprint(i%2 == 0) + `}`
		request := func() *httptest.ResponseRecorder { return preprocess(h, id, body) }
		pair := together(request, request)
		if jobID(t, pair[0]) != jobID(t, pair[1]) {
			t.Fatalf("%s: 2 jobs", id)
		}
		if _, err := st.Pool().Exec(ctx, `UPDATE cpu_jobs SET state = 'done'`); err != nil {
			t.Fatal(err)
		}
		race := together(request, func() *httptest.ResponseRecorder { return send(h, "DELETE", "/api/samples/"+id, "", nil) })
		got := [2]int{race[0].Code, race[1].Code}
		if got != [2]int{202, 409} && got != [2]int{404, 200} {
			t.Fatalf("%s: request and delete gave %v", id, got)
		}
	}
}

// T4: the checks of an upload.
func TestUploadAdmission(t *testing.T) {
	ctx := context.Background()
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}, MaxUploadBytes: 8})
	h := srv.Routes()
	upload := func(query, contentType string, body io.Reader) *httptest.ResponseRecorder {
		return send(h, "PUT", "/api/samples?name=a"+query, contentType, body)
	}
	id := jobID(t, upload("", "Application/ZIP; charset=binary", strings.NewReader("12345678")))
	var raw []byte
	if err := st.Pool().QueryRow(ctx, `SELECT spec FROM cpu_jobs WHERE id = $1`, id).Scan(&raw); err != nil {
		t.Fatal(err)
	}
	var spec struct {
		ContentType string `json:"content_type"`
		MinCounts   any    `json:"min_counts"`
		StagingKey  string `json:"staging_key"`
	}
	if err := json.Unmarshal(raw, &spec); err != nil || spec.ContentType != "application/zip" || spec.MinCounts != 20.0 || !fake.Has("singlomers-gke", spec.StagingKey) {
		t.Errorf("%s %v", raw, err)
	}
	for _, c := range []struct {
		query, contentType string
		body               io.Reader
		code               int
	}{
		{"", "", strings.NewReader("x"), 415}, {"", "application/octet-stream", strings.NewReader("x"), 415},
		{"&min_counts=-1", "application/zip", strings.NewReader("x"), 400}, {"&min_counts=1.5", "application/zip", strings.NewReader("x"), 400},
		{"&min_counts=1000001", "application/zip", strings.NewReader("x"), 400},
		{"", "application/x-hdf5", strings.NewReader("123456789"), 413},                 // refused before the stream
		{"", "application/x-hdf5", io.MultiReader(strings.NewReader("123456789")), 413}, // no length: refused in the stream
		{"&min_counts=0", "application/gzip", strings.NewReader("x"), 202}, {"&min_counts=", "application/x-tar", strings.NewReader("x"), 202},
	} {
		if rec := upload(c.query, c.contentType, c.body); rec.Code != c.code {
			t.Errorf("%q %q: %d %s, want %d", c.query, c.contentType, rec.Code, rec.Body, c.code)
		}
	}
	var jobs int
	if err := st.Pool().QueryRow(ctx, `SELECT count(*) FROM cpu_jobs`).Scan(&jobs); err != nil || jobs != 3 {
		t.Errorf("%d jobs, want 3: %v", jobs, err)
	}
}
