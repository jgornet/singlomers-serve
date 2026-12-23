package tools

import (
	"context"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webtest"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// T6: singlomers_preprocess_sample and singlomers_get_job give the derived sample with no preview.
func TestPreprocessResultHasNoPreview(t *testing.T) {
	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	st.UseBuckets(store.Buckets{GCS: "hot", Wasabi: "cold"})
	ctx, cancel := context.WithCancel(webclient.WithUser(context.Background(), 7))
	defer cancel()
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	for _, sql := range []string{
		`INSERT INTO users (id, provider, subject, login, name) VALUES (7, 'github', '7', 'alice', 'Alice')`,
		`INSERT INTO samples (id, name, source, bytes, cells, genes, summary, preview) VALUES
			('raw','raw','h5ad',1,1,1,'{}','[[1,2]]'), ('d1','derived','preprocessed',1,1,1,'{"checks":[]}','[[1,2]]')`,
	} {
		if _, err := pool.Exec(ctx, sql); err != nil {
			t.Fatal(err)
		}
	}
	web := httptest.NewServer(httpapi.New(httpapi.Config{AllowedHosts: []string{"singlomers.com"}, MCPKey: webtest.Key, AuthRequired: true}, st, nil, nil).Routes())
	defer web.Close()
	go func() { // the worker
		for ctx.Err() == nil {
			_, _ = pool.Exec(ctx, `UPDATE cpu_jobs SET state = 'done', result = '{"sample_id":"d1"}' WHERE state = 'queued'`)
			time.Sleep(20 * time.Millisecond)
		}
	}()

	d := depsOf(web.URL)
	out, err := preprocessSample(ctx, d, PreprocessIn{SampleID: "raw", Preset: "visium", QC: map[string]any{"min_genes": 1}})
	if err != nil {
		t.Fatal(err)
	}
	var id string
	if err := pool.QueryRow(ctx, `SELECT id::text FROM cpu_jobs`).Scan(&id); err != nil {
		t.Fatal(err)
	}
	job, err := getJob(ctx, d, GetJobIn{JobID: id})
	if err != nil {
		t.Fatal(err)
	}
	for name, result := range map[string]map[string]any{"preprocess": out, "get_job": job.Job["result"].(map[string]any)} {
		sample, _ := result["sample"].(map[string]any)
		for where, object := range map[string]map[string]any{"top level": result, "sample": sample} {
			summary, ok := object["summary"].(map[string]any)
			if _, preview := summary["preview"]; !ok || preview || object["name"] != "derived" {
				t.Errorf("%s, %s: %v", name, where, object)
			}
		}
	}
}
