package training_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/training"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

func TestT3TrainingBuildRequestAndScavengerRecovery(t *testing.T) {
	ctx := context.Background()
	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	st.UseBuckets(store.Buckets{GCS: "singlomers-gke-hot", Wasabi: "singlomers-gke"})
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}

	var created atomic.Int32
	var phase atomic.Value
	phase.Store("Preempted")
	spoke := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/v1/scavengers" {
			n := created.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"name":"scav-` + string(rune('0'+n)) + `"}`))
			return
		}
		if r.Method == http.MethodGet {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"phase":"` + phase.Load().(string) + `"}`))
			return
		}
	}))
	defer spoke.Close()

	up := upstream.New(upstream.Config{SpokeURL: spoke.URL, HTTPClient: spoke.Client()})
	mgr := training.New(training.Config{}, st, up)

	// 1. Queued GPU training job with sample_ids enqueues build_request Job first (does NOT launch scavenger yet).
	if _, err := pool.Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('s1','one','h5ad',1,1,1,'{}')`); err != nil {
		t.Fatal(err)
	}
	var jobID int64
	if err := pool.QueryRow(ctx, `
		INSERT INTO training_jobs (name, recipe, base_model, base_image, sample_ids, hyperparams, state, s3_prefix)
		VALUES ('t1', 'lora', 'cifm', 'img:1', '["s1"]', '{}', 'queued', 'training/1') RETURNING id`).Scan(&jobID); err != nil {
		t.Fatal(err)
	}
	if err := mgr.PollOnce(ctx); err != nil {
		t.Fatal(err)
	}
	var buildJobs int
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM cpu_jobs WHERE kind = 'build_request' AND ref_id = '1'`).Scan(&buildJobs)
	if buildJobs != 1 || created.Load() != 0 {
		t.Fatalf("expected 1 build_request job and 0 scavengers, got jobs=%d scavs=%d", buildJobs, created.Load())
	}

	// 2. Once build_request sets inputs_prepared_at, TrainingManager dispatches scavenger, recovers preemption, and completes.
	_, _ = pool.Exec(ctx, `UPDATE training_jobs SET inputs_prepared_at = $1 WHERE id = $2`, time.Now().UTC(), jobID)
	_ = mgr.PollOnce(ctx)
	if created.Load() != 1 {
		t.Fatalf("expected scavenger launch after inputs_prepared_at, got %d", created.Load())
	}
	// Preempted triggers recovery (scavenger #2).
	_ = mgr.PollOnce(ctx)
	if created.Load() != 2 {
		t.Fatalf("expected recovery scavenger #2 after preemption, got %d", created.Load())
	}
	// Succeeded marks training job done.
	phase.Store("Succeeded")
	_ = mgr.PollOnce(ctx)
	var state string
	var recovs int
	_ = pool.QueryRow(ctx, `SELECT state, recoveries FROM training_jobs WHERE id = $1`, jobID).Scan(&state, &recovs)
	if state != "done" || recovs != 1 {
		t.Fatalf("expected state=done recoveries=1, got state=%s recoveries=%d", state, recovs)
	}
}
