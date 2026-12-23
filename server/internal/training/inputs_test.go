package training_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/training"
)

// T10: the admission of the inputs of a GPU training job.
func TestTrainingInputs(t *testing.T) {
	ctx := context.Background()
	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	st.UseBuckets(store.Buckets{GCS: "hot", Wasabi: "cold"})
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	exec := func(sql string, args ...any) {
		t.Helper()
		if _, err := pool.Exec(ctx, sql, args...); err != nil {
			t.Fatal(err)
		}
	}
	addSample := func(id string) {
		exec(`INSERT INTO samples (id, name, source, bytes, cells, genes, summary, preview) VALUES ($1,$1,'h5ad',1,1,1,'{"gene_key":"symbol"}','[[1,2]]')`, id)
	}
	addJob := func(id int, samples string) {
		exec(`INSERT INTO training_jobs (id, name, recipe, base_model, base_image, sample_ids, hyperparams, state, s3_prefix)
			VALUES ($1, 't', 'lora', 'cifm', '', $2, '{"epochs":1}', 'queued', 'training/x')`, id, samples)
	}
	state := func(id int) (state, message string) {
		t.Helper()
		if err := pool.QueryRow(ctx, `SELECT state, COALESCE(error, '') FROM training_jobs WHERE id = $1`, id).Scan(&state, &message); err != nil {
			t.Fatal(err)
		}
		return state, message
	}
	mgr := training.New(training.Config{}, st, nil)
	addSample("s1")
	addSample("s2")
	addJob(1, `["s2","s1","s2"]`)
	addJob(2, `["s1","gone"]`)
	for range 2 { // the second poll finds the active job
		if err := mgr.PollOnce(ctx); err != nil {
			t.Fatal(err)
		}
	}

	var raw []byte
	if err := pool.QueryRow(ctx, `SELECT spec FROM cpu_jobs WHERE kind = 'build_request' AND ref_id = '1'`).Scan(&raw); err != nil {
		t.Fatal(err)
	}
	var spec struct {
		store.JobSpecEnvelope
		SampleIDs []string          `json:"sample_ids"`
		Samples   []store.JobSample `json:"samples"`
		Training  store.JobTraining `json:"training"`
	}
	if err := json.Unmarshal(raw, &spec); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(spec.SampleIDs) != "[s2 s1]" || len(spec.Samples) != 2 || spec.Samples[0].ID != "s2" || len(spec.AllowedReads) != 2 ||
		string(spec.Training.Hyperparams) != `{"epochs": 1}` && string(spec.Training.Hyperparams) != `{"epochs":1}` || strings.Contains(string(raw), "preview") {
		t.Errorf("spec %s", raw)
	}
	if s, _ := state(1); s != "queued" {
		t.Errorf("job 1 is %s", s)
	}
	if s, message := state(2); s != "failed" || !strings.Contains(message, "sample gone") {
		t.Errorf("job 2 is %s: %q", s, message)
	}
	for _, id := range []string{"s1", "s2"} {
		if _, err := st.DeleteSampleTx(ctx, id); !errors.Is(err, store.ErrConflict) {
			t.Errorf("delete of %s: %v", id, err)
		}
	}

	// A delete and the admission at the same time: the delete gets a conflict, or the training job fails.
	for i := range 25 {
		id, job := fmt.Sprintf("r%d", i), 100+i
		addSample(id)
		addJob(job, `["`+id+`"]`)
		var wg sync.WaitGroup
		var deleted error
		wg.Go(func() { _ = mgr.PollOnce(ctx) })
		wg.Go(func() { _, deleted = st.DeleteSampleTx(ctx, id) })
		wg.Wait()
		s, message := state(job)
		var jobs int
		if err := pool.QueryRow(ctx, `SELECT count(*) FROM cpu_jobs WHERE ref_type = 'training_job' AND ref_id = $1`, fmt.Sprint(job)).Scan(&jobs); err != nil {
			t.Fatal(err)
		}
		kept := errors.Is(deleted, store.ErrConflict) && s == "queued" && jobs == 1
		failed := deleted == nil && s == "failed" && jobs == 0
		if !kept && !failed {
			t.Fatalf("round %d: delete %v, training job %s %q, %d jobs", i, deleted, s, message, jobs)
		}
	}
}
