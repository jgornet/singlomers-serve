package jobs_test

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/jobs"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// T11: the last derive_run job of a batch enqueues 1 derive_batch job, also when 2 members end at the same time.
func TestT11DeriveRunResultsAdvanceTheBatch(t *testing.T) {
	ctx := context.Background()
	st, obj, _, k8s := setupJobsEnv(t)
	disp := jobs.NewKubeJobDispatcher(k8s, jobs.KubeConfig{Namespace: "singlomers-web"})
	cfg := jobs.ControllerConfig{SignBaseURL: "http://sign", LaneCaps: store.LaneCaps{Interactive: 4, Run: 4, Bulk: 4}}
	exec := func(sql string, args ...any) {
		t.Helper()
		if _, err := st.Pool().Exec(ctx, sql, args...); err != nil {
			t.Fatal(err)
		}
	}
	exec(`INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('s1','s1','upload',10,3,2,'{}')`)
	for round, statuses := range [][]string{{"ok", "ok"}, {"ok", "error"}, {"error", "error"}} {
		batch := int64(round + 1)
		exec(`INSERT INTO batches (id, name, model, task, arguments, input_policy, state, total_runs, turn) VALUES ($1,'b','m','embedding','{}','{}','running',2,0)`, batch)
		var ids []store.CPUJob
		for i := range statuses {
			run := batch*10 + int64(i)
			exec(`INSERT INTO runs (id, sample_id, batch_id, batch_order, model, task, arguments, input, state, output_key) VALUES ($1,'s1',$2,$3,'m','embedding','{}','{}','deriving','o')`, run, batch, i)
			j, _, err := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "derive_run", Lane: "run", RefType: "run", RefID: fmt.Sprint(run), Spec: json.RawMessage(`{}`)})
			if err != nil {
				t.Fatal(err)
			}
			ids = append(ids, j)
		}
		ctrl := jobs.NewController(cfg, st, obj, disp)
		if err := ctrl.Reconcile(ctx); err != nil {
			t.Fatal(err)
		}
		// Each job has a result, and its Kubernetes job is gone. 2 controllers read the results at the same time.
		for i, j := range ids {
			res, _ := json.Marshal(store.JobResultFile{
				JobID: j.ID.String(), Attempt: 1, Status: statuses[i], HTTPCode: 200,
				Result: json.RawMessage(fmt.Sprintf(`{"artifact_generation":"j%s-a1","storage_bytes":5,"derive_seconds":1.5}`, j.ID)),
			})
			_ = obj.PutBytes(ctx, obj.GCSBucket(), fmt.Sprintf("cpu-jobs/%s/a1/result.json", j.ID), res, "application/json")
			var name string
			_ = st.Pool().QueryRow(ctx, `SELECT k8s_job_name FROM cpu_jobs WHERE id = $1`, j.ID).Scan(&name)
			_ = disp.Cancel(ctx, name)
		}
		var wg sync.WaitGroup
		for range 2 {
			wg.Add(1)
			go func() { defer wg.Done(); _ = jobs.NewController(cfg, st, obj, disp).Reconcile(ctx) }()
		}
		wg.Wait()
		var state string
		var n, done int
		_ = st.Pool().QueryRow(ctx, `SELECT state FROM batches WHERE id = $1`, batch).Scan(&state)
		_ = st.Pool().QueryRow(ctx, `SELECT count(*) FROM cpu_jobs WHERE kind = 'derive_batch' AND ref_id = $1`, fmt.Sprint(batch)).Scan(&n)
		_ = st.Pool().QueryRow(ctx, `SELECT count(*) FROM runs WHERE batch_id = $1 AND state = 'done' AND derive_seconds = 1.5`, batch).Scan(&done)
		want, wantJobs, wantDone := "deriving", 1, 2-round
		if round == 2 {
			want, wantJobs = "failed", 0
		}
		if state != want || n != wantJobs || done != wantDone {
			t.Fatalf("round %d: batch %s, %d derive_batch jobs, %d done runs", round, state, n, done)
		}
	}
}
