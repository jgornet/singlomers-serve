package store_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

type batchEnv struct {
	t  *testing.T
	st *store.Store
}

func newBatchEnv(t *testing.T) batchEnv {
	t.Helper()
	e := batchEnv{t, setupStore(t, "")}
	e.exec(`INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('s1','one','upload',10,3,2,'{}')`)
	return e
}

func (e batchEnv) exec(sql string, args ...any) {
	e.t.Helper()
	if _, err := e.st.Pool().Exec(context.Background(), sql, args...); err != nil {
		e.t.Fatal(err)
	}
}

// batch inserts a running batch with 1 member for each state, and returns its ID and the run IDs.
func (e batchEnv) batch(states ...string) (int64, []int64) {
	e.t.Helper()
	ctx := context.Background()
	var id int64
	if err := e.st.Pool().QueryRow(ctx, `
		INSERT INTO batches (name, model, task, arguments, input_policy, state, total_runs, turn)
		VALUES ('b','m','embedding','{}','{}','running',$1,0) RETURNING id`, len(states)).Scan(&id); err != nil {
		e.t.Fatal(err)
	}
	var runs []int64
	for i, state := range states {
		var run int64
		if err := e.st.Pool().QueryRow(ctx, `
			INSERT INTO runs (sample_id, batch_id, batch_order, model, task, arguments, input, state, dispatch_epoch, attempts, artifact_generation)
			VALUES ('s1',$1,$2,'m','embedding','{}','{}',$3,1,1,CASE WHEN $3 = 'done' THEN 'g' ELSE '' END) RETURNING id`,
			id, i, state).Scan(&run); err != nil {
			e.t.Fatal(err)
		}
		runs = append(runs, run)
	}
	return id, runs
}

func (e batchEnv) want(id int64, state string, jobs int) {
	e.t.Helper()
	ctx := context.Background()
	var got string
	var n int
	var finished *time.Time
	if err := e.st.Pool().QueryRow(ctx, `SELECT state, finished_at FROM batches WHERE id = $1`, id).Scan(&got, &finished); err != nil {
		e.t.Fatal(err)
	}
	_ = e.st.Pool().QueryRow(ctx, `SELECT count(*) FROM cpu_jobs WHERE kind = 'derive_batch' AND ref_id = $1`, strconv.FormatInt(id, 10)).Scan(&n)
	if got != state || n != jobs {
		e.t.Fatalf("batch %d is %s with %d derive_batch jobs, want %s with %d", id, got, n, state, jobs)
	}
	if ended := state == "failed" || state == "cancelled"; ended != (finished != nil) {
		e.t.Fatalf("batch %d is %s with finished_at %v", id, state, finished)
	}
}

func TestT11LastMemberAdvancesTheBatch(t *testing.T) {
	ctx := context.Background()
	e := newBatchEnv(t)

	// A retryable fault keeps the batch. A terminal fault of the last member derives the done members.
	id, runs := e.batch("done", "running")
	if ok, err := e.st.FailOrRetryRunCAS(ctx, runs[1], 1, 502, "x", true, 2, 0); !ok || err != nil {
		t.Fatal(ok, err)
	}
	e.want(id, "running", 0)
	e.exec(`UPDATE runs SET state = 'running' WHERE id = $1`, runs[1])
	if ok, err := e.st.FailOrRetryRunCAS(ctx, runs[1], 1, 503, "x", false, 2, 0); !ok || err != nil {
		t.Fatal(ok, err)
	}
	e.want(id, "deriving", 1)
	var raw json.RawMessage
	_ = e.st.Pool().QueryRow(ctx, `SELECT spec FROM cpu_jobs WHERE ref_id = $1`, strconv.FormatInt(id, 10)).Scan(&raw)
	if v := readSpec(t, raw, nil); len(v.Members) != 1 || v.Members[0].Run.ID != runs[0] {
		t.Fatalf("members %+v", v.Members)
	}

	// No done member: failed, or cancelled when each member was cancelled.
	id, runs = e.batch("failed", "running")
	_, _ = e.st.FailOrRetryRunCAS(ctx, runs[1], 1, 400, "x", false, 2, 0)
	e.want(id, "failed", 0)
	id, runs = e.batch("queued", "deriving", "waiting")
	for _, run := range runs {
		if _, err := e.st.CancelRunTx(ctx, run); err != nil {
			t.Fatal(err)
		}
	}
	e.want(id, "running", 0) // the leader still holds the waiting member
	if ok, err := e.st.MarkRunCancelledCAS(ctx, runs[2], 1); !ok || err != nil {
		t.Fatal(ok, err)
	}
	e.want(id, "cancelled", 0)

	// A cancel of the last active member still derives the done ones. A cancelled batch publishes no cohort.
	id, runs = e.batch("done", "queued")
	_, _ = e.st.CancelRunTx(ctx, runs[1])
	e.want(id, "deriving", 1)
	id, runs = e.batch("done", "running")
	if _, err := e.st.CancelBatchTx(ctx, id); err != nil {
		t.Fatal(err)
	}
	_, _ = e.st.MarkRunCancelledCAS(ctx, runs[1], 1)
	e.want(id, "cancelled", 0)
	if _, err := e.st.CancelBatchTx(ctx, id); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("second cancel: %v", err)
	}
}

func TestT11ConcurrentCompletionsAndCancels(t *testing.T) {
	ctx := context.Background()
	e := newBatchEnv(t)
	for round := range 12 {
		id, runs := e.batch("running", "running", "running", "running", "running", "done")
		var wg sync.WaitGroup
		errs := make(chan error, 16)
		start := make(chan struct{})
		launch := func(f func() error) {
			wg.Add(1)
			go func() { defer wg.Done(); <-start; errs <- f() }()
		}
		for _, run := range runs[:5] {
			launch(func() error { _, err := e.st.FailOrRetryRunCAS(ctx, run, 1, 500, "x", false, 2, 0); return err })
		}
		cancel := round%2 == 1
		if cancel {
			launch(func() error {
				if _, err := e.st.CancelBatchTx(ctx, id); err != nil && !errors.Is(err, store.ErrConflict) {
					return err
				}
				return nil
			})
		}
		launch(func() error { _, err := e.st.FinishReadyBatches(ctx, 50, nil); return err })
		close(start)
		wg.Wait()
		close(errs)
		for err := range errs {
			if err != nil {
				t.Fatal(err)
			}
		}
		if !cancel {
			e.want(id, "deriving", 1)
			continue
		}
		var state string
		_ = e.st.Pool().QueryRow(ctx, `SELECT state FROM batches WHERE id = $1`, id).Scan(&state)
		if state != "cancelled" {
			t.Fatalf("a cancelled batch is %s", state)
		}
		var live int
		_ = e.st.Pool().QueryRow(ctx, `SELECT count(*) FROM cpu_jobs WHERE ref_id = $1 AND state = 'queued'`, fmt.Sprint(id)).Scan(&live)
		if live != 0 {
			t.Fatalf("a cancelled batch has %d queued jobs", live)
		}
	}
}

func TestT11RetryBatch(t *testing.T) {
	ctx := context.Background()
	e := newBatchEnv(t)
	id, runs := e.batch("done", "failed", "running")
	e.exec(`UPDATE batches SET state = 'cancelled' WHERE id = $1`, id)
	if _, err := e.st.RetryBatchTx(ctx, id); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("a retry with an active member: %v", err)
	}
	e.exec(`UPDATE runs SET state = 'failed', status = 503, wait_seconds = 1800, lease_until = now() WHERE id = ANY($1)`, runs[1:])
	state, err := e.st.RetryBatchTx(ctx, id)
	if err != nil || state != "running" {
		t.Fatal(state, err)
	}
	var clean int
	_ = e.st.Pool().QueryRow(ctx, `
		SELECT count(*) FROM runs WHERE batch_id = $1 AND state = 'queued' AND attempts = 0 AND wait_seconds = 0
		  AND status IS NULL AND lease_until IS NULL AND NOT cancel_requested`, id).Scan(&clean)
	if clean != 2 {
		t.Fatalf("%d members are clean, want 2", clean)
	}
	// All members are done: the retry derives the cohort again.
	id, _ = e.batch("done", "done")
	e.exec(`UPDATE batches SET state = 'failed' WHERE id = $1`, id)
	if state, err := e.st.RetryBatchTx(ctx, id); err != nil || state != "deriving" {
		t.Fatal(state, err)
	}
	e.want(id, "deriving", 1)
	if _, err := e.st.RetryBatchTx(ctx, id); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("a retry of a deriving batch: %v", err)
	}
	if _, err := e.st.RetryBatchTx(ctx, 9999); !errors.Is(err, store.ErrNotFound) {
		t.Fatalf("an unknown batch: %v", err)
	}
}

func TestT11SweepRepairsBulkRecoveryAfterTheCutoff(t *testing.T) {
	ctx := context.Background()
	e := newBatchEnv(t)
	old, _ := e.batch("done")
	e.exec(`UPDATE batches SET created_at = now() - interval '1 day' WHERE id = $1`, old)
	id, runs := e.batch("done", "running")
	busy, _ := e.batch("done", "waiting")
	e.exec(`UPDATE runs SET lease_until = now() - interval '1 minute', attempts = 2 WHERE id = $1`, runs[1])
	if n, err := e.st.RecoverExpiredRunLeases(ctx, 2, nil); n != 1 || err != nil {
		t.Fatal(n, err)
	}
	e.want(id, "running", 0)
	cutoff := time.Now().Add(-time.Hour)
	if n, err := e.st.FinishReadyBatches(ctx, 50, &cutoff); n != 1 || err != nil {
		t.Fatal(n, err)
	}
	e.want(id, "deriving", 1)
	e.want(old, "running", 0) // a batch from before the canary stays
	e.want(busy, "running", 0)
	if n, err := e.st.FinishReadyBatches(ctx, 50, nil); n != 1 || err != nil {
		t.Fatal(n, err)
	}
	e.want(old, "deriving", 1)
}
