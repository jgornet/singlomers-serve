package store_test

import (
	"context"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

type runRow struct {
	State    string
	Attempts int
	Epoch    int64
	Wait     float64
	Lease    *time.Time
}

func readRun(t *testing.T, s *store.Store, id int64) runRow {
	t.Helper()
	var r runRow
	if err := s.Pool().QueryRow(context.Background(), `
		SELECT state, attempts, dispatch_epoch, wait_seconds, lease_until FROM runs WHERE id = $1`, id).
		Scan(&r.State, &r.Attempts, &r.Epoch, &r.Wait, &r.Lease); err != nil {
		t.Fatal(err)
	}
	return r
}

// T8, the store part: renewal, planned handover and lease recovery of a run in the state waiting.
func TestWaitingRuns(t *testing.T) {
	ctx := context.Background()
	s := setupStore(t, "")
	if _, err := s.Pool().Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('s1','s1','h5ad',1,3,3,'{}')`); err != nil {
		t.Fatal(err)
	}
	claim := func() *store.Run {
		t.Helper()
		if _, err := s.Pool().Exec(ctx, `INSERT INTO runs (sample_id, model, task, arguments, input, state) VALUES ('s1','m','embedding','{}','{}','queued')`); err != nil {
			t.Fatal(err)
		}
		run, err := s.ClaimNextRun(ctx, "m", time.Minute, nil)
		if err != nil || run == nil {
			t.Fatalf("claim: %v %v", run, err)
		}
		return run
	}
	must := func(ok bool, err error) {
		t.Helper()
		if err != nil || !ok {
			t.Fatalf("CAS: %v %v", ok, err)
		}
	}
	mustNot := func(ok bool, err error) {
		t.Helper()
		if err != nil || ok {
			t.Fatalf("CAS on an old epoch or another state: %v %v", ok, err)
		}
	}

	run := claim()
	mustNot(s.SetRunWaitingCAS(ctx, run.ID, run.DispatchEpoch+1, 5))
	mustNot(s.ResumeRunCAS(ctx, run.ID, run.DispatchEpoch, 5))
	must(s.SetRunWaitingCAS(ctx, run.ID, run.DispatchEpoch, 720))
	if r := readRun(t, s, run.ID); r.State != "waiting" || r.Wait != 720 || r.Lease == nil || r.Epoch != run.DispatchEpoch {
		t.Fatalf("waiting: %+v", r)
	}
	before := *readRun(t, s, run.ID).Lease
	must(s.RenewRunLease(ctx, run.ID, run.DispatchEpoch, time.Hour))
	if after := readRun(t, s, run.ID).Lease; !after.After(before) {
		t.Fatal("the lease of a waiting run did not renew")
	}
	must(s.ResumeRunCAS(ctx, run.ID, run.DispatchEpoch, 15))
	if r := readRun(t, s, run.ID); r.State != "running" || r.Wait != 735 || r.Attempts != 1 {
		t.Fatalf("resumed: %+v", r)
	}

	// A planned handover keeps the wake time and gives the attempt back.
	must(s.SetRunWaitingCAS(ctx, run.ID, run.DispatchEpoch, 10))
	must(s.RequeueRunPlannedCAS(ctx, run.ID, run.DispatchEpoch, 5))
	if r := readRun(t, s, run.ID); r.State != "queued" || r.Wait != 750 || r.Attempts != 0 || r.Lease != nil {
		t.Fatalf("handover: %+v", r)
	}
	again, err := s.ClaimNextRun(ctx, "m", time.Minute, nil)
	if err != nil || again == nil || again.ID != run.ID || again.WaitSeconds != 750 {
		t.Fatalf("the next claim: %+v %v", again, err)
	}

	// An expired lease of a waiting run requeues it, and fails it after the last attempt.
	must(s.SetRunWaitingCAS(ctx, again.ID, again.DispatchEpoch, 1))
	if _, err := s.Pool().Exec(ctx, `UPDATE runs SET lease_until = now() - interval '1 s' WHERE id = $1`, run.ID); err != nil {
		t.Fatal(err)
	}
	if n, err := s.RecoverExpiredRunLeases(ctx, 2, nil); err != nil || n != 1 {
		t.Fatalf("recover: %d %v", n, err)
	}
	if r := readRun(t, s, run.ID); r.State != "queued" || r.Wait != 751 || r.Attempts != 1 || r.Epoch != again.DispatchEpoch+1 {
		t.Fatalf("recovered: %+v", r)
	}
	if _, err := s.Pool().Exec(ctx, `UPDATE runs SET state = 'waiting', attempts = 2, lease_until = now() - interval '1 s' WHERE id = $1`, run.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := s.RecoverExpiredRunLeases(ctx, 2, nil); err != nil {
		t.Fatal(err)
	}
	if r := readRun(t, s, run.ID); r.State != "failed" {
		t.Fatalf("the last attempt: %+v", r)
	}

	// A cancelled run does not start or stop to wait.
	other := claim()
	if _, err := s.CancelRunTx(ctx, other.ID); err != nil {
		t.Fatal(err)
	}
	mustNot(s.SetRunWaitingCAS(ctx, other.ID, other.DispatchEpoch, 1))
}
