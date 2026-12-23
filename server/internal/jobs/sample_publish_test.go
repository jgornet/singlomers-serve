package jobs_test

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"

	"github.com/google/uuid"

	"github.com/jgornet/singlomers-serve/server/internal/jobs"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// T6: the row of a completed upload and of Preprocess & QC.
func TestSamplePublication(t *testing.T) {
	ctx := context.Background()
	st, obj, fake, k8s := setupJobsEnv(t)
	disp := jobs.NewKubeJobDispatcher(k8s, jobs.KubeConfig{Namespace: "singlomers-web"})
	newController := func() *jobs.JobController {
		return jobs.NewController(jobs.ControllerConfig{SignBaseURL: "http://sign", LaneCaps: store.LaneCaps{Interactive: 9, Run: 9, Bulk: 9}}, st, obj, disp)
	}
	ctrl := newController()
	reconcile := func(c *jobs.JobController) {
		if err := c.Reconcile(ctx); err != nil {
			t.Error(err)
		}
	}
	// complete launches 1 job for each result, writes the results of `attempt`, and stops the Kubernetes jobs.
	complete := func(kind, refID string, attempt int, results ...string) []uuid.UUID {
		t.Helper()
		var ids []uuid.UUID
		for i := range results {
			key := fmt.Sprintf("%s-%d-%s", refID, i, uuid.NewString())
			j, _, err := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{
				Kind: kind, Lane: "bulk", RefType: "sample", RefID: refID, DedupeKey: &key, Spec: json.RawMessage(`{"name":"old spec.h5ad"}`)})
			if err != nil {
				t.Fatal(err)
			}
			ids = append(ids, j.ID)
		}
		reconcile(ctrl)
		for i, id := range ids {
			raw, _ := json.Marshal(store.JobResultFile{JobID: id.String(), Attempt: attempt, Status: "ok", HTTPCode: 200, Result: json.RawMessage(results[i])})
			fake.Put("singlomers-gke-hot", fmt.Sprintf("cpu-jobs/%s/a%d/result.json", id, attempt), raw)
			var name string
			_ = st.Pool().QueryRow(ctx, `SELECT k8s_job_name FROM cpu_jobs WHERE id = $1`, id).Scan(&name)
			_ = disp.Cancel(ctx, name)
		}
		return ids
	}
	want := func(id, row string) {
		t.Helper()
		var got string
		if err := st.Pool().QueryRow(ctx, `
			SELECT concat_ws('|', name, source, COALESCE(conversion, '-'), COALESCE(parent_sample_id, '-'),
			                 COALESCE(preprocessing::text, '-'), artifact_generation, bytes) FROM samples WHERE id = $1`, id).Scan(&got); err != nil || got != row {
			t.Errorf("%s: %q %v\nwant %q", id, got, err, row)
		}
	}
	result := func(id, name, source, gen, more string) string {
		return fmt.Sprintf(`{"sample_id":%q,"name":%q,"source":%q,"artifact_generation":%q,"cells":2,"genes":3,"bytes":4,"summary":{"checks":[]}%s}`,
			id, name, source, gen, more)
	}

	complete("ingest", "u1", 1, result("raw", "a.zip", "xenium", "g1", `,"conversion":{"min_counts":20},"preprocessing":null`))
	reconcile(ctrl)
	want("raw", `a.zip|xenium|{"min_counts":20}|-|-|g1|4`)
	complete("ingest", "u2", 1, `{"sample_id":"legacy","artifact_generation":"g","cells":1,"genes":1,"bytes":4}`)
	reconcile(ctrl)
	want("legacy", `old spec.h5ad|h5ad|-|-|-|g|4`)

	// 2 jobs that ask for 1 name at the same time, in 2 controllers.
	provenance := `,"conversion":null,"preprocessing":{"preset":"visium"}`
	complete("preprocess", "raw", 1, result("d1", "a (visium)", "preprocessed", "g2", provenance), result("d2", "a (visium)", "preprocessed", "g3", provenance))
	var wg sync.WaitGroup
	for range 2 {
		c := newController()
		wg.Go(func() { reconcile(c) })
	}
	wg.Wait()
	var names string
	if err := st.Pool().QueryRow(ctx, `
		SELECT string_agg(name, '|' ORDER BY name) FROM samples
		WHERE parent_sample_id = 'raw' AND source = 'preprocessed' AND preprocessing = '{"preset":"visium"}'`).Scan(&names); err != nil || names != "a (visium)|a (visium) (#2)" {
		t.Errorf("names %q %v", names, err)
	}

	// Equal content keeps the name, the source, the conversion and the lineage, and gets the new generation.
	complete("preprocess", "legacy", 1, result("raw", "other", "preprocessed", "g4", provenance))
	reconcile(ctrl)
	want("raw", `a.zip|xenium|{"min_counts":20}|-|-|g4|4`)

	// The result of another attempt writes nothing.
	complete("ingest", "u3", 7, result("stale", "s", "h5ad", "g5", ""))
	reconcile(ctrl)
	var n int
	if err := st.Pool().QueryRow(ctx, `SELECT count(*) FROM samples WHERE id = 'stale'`).Scan(&n); err != nil || n != 0 {
		t.Errorf("a stale attempt wrote a row: %v", err)
	}
}
