package store_test

import (
	"context"
	"encoding/json"
	"errors"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"

	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func setupStore(t *testing.T, revokedCSV string) *store.Store {
	t.Helper()
	pool, _ := pgtest.StartPool(t)
	s := store.New(pool, revokedCSV)
	s.UseBuckets(store.Buckets{GCS: "hot", Wasabi: "cold"})
	if err := s.Migrate(context.Background()); err != nil {
		t.Fatalf("Migrate: %v", err)
	}
	return s
}

func TestT1MigrationsCASAndClaims(t *testing.T) {
	ctx := context.Background()
	s := setupStore(t, "banned@example.com")

	// Concurrent idempotent Migrate under advisory lock.
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := s.Migrate(ctx); err != nil {
				t.Errorf("concurrent Migrate failed: %v", err)
			}
		}()
	}
	wg.Wait()

	// Seed users + sample + queued runs for 2-level round-robin ClaimNextRun.
	var u1, u2 int64
	if err := s.Pool().QueryRow(ctx, `INSERT INTO users (provider, subject, login, email, name) VALUES ('github','1','alice','alice@example.com','Alice') RETURNING id`).Scan(&u1); err != nil {
		t.Fatal(err)
	}
	if err := s.Pool().QueryRow(ctx, `INSERT INTO users (provider, subject, login, email, name) VALUES ('github','2','bob','banned@example.com','Bob') RETURNING id`).Scan(&u2); err != nil {
		t.Fatal(err)
	}
	if _, err := s.ResolveActiveUser(ctx, u1, ""); err != nil {
		t.Fatalf("active user rejected: %v", err)
	}
	if _, err := s.ResolveActiveUser(ctx, u2, ""); !errors.Is(err, store.ErrUserRevoked) {
		t.Fatalf("env-revoked user got %v, want ErrUserRevoked", err)
	}

	if _, err := s.Pool().Exec(ctx, `
		INSERT INTO samples (id, name, source, bytes, cells, genes, summary, storage_bytes)
		VALUES ('s1', 'sample1', 'upload', 100, 10, 5, '{}', 1000)`); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if _, err := s.Pool().Exec(ctx, `
			INSERT INTO runs (sample_id, model, task, arguments, input, state, created_by_user_id)
			VALUES ('s1', 'm1', 'embedding', '{"gene_key":"index"}', '{"gene_key":"ensembl","coordinates_key":"X_spatial"}', 'queued', $1)`, u1); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.Pool().Exec(ctx, `
		INSERT INTO runs (sample_id, model, task, arguments, input, state, created_by_user_id)
		VALUES ('s1', 'm1', 'embedding', '{}', '{}', 'queued', $1)`, u2); err != nil {
		t.Fatal(err)
	}

	// ClaimNextRun round-robins u1 -> u2 -> u1 and increments dispatch_epoch.
	r1, err := s.ClaimNextRun(ctx, "m1", 15*time.Second, nil)
	if err != nil || r1 == nil || *r1.CreatedByUserID != u1 || r1.DispatchEpoch != 1 {
		t.Fatalf("first claim unexpected: %+v err=%v", r1, err)
	}
	r2, err := s.ClaimNextRun(ctx, "m1", 15*time.Second, nil)
	if err != nil || r2 == nil || *r2.CreatedByUserID != u2 {
		t.Fatalf("second claim should alternate to u2: %+v err=%v", r2, err)
	}
	r3, err := s.ClaimNextRun(ctx, "m1", 15*time.Second, nil)
	if err != nil || r3 == nil || *r3.CreatedByUserID != u1 {
		t.Fatalf("third claim should alternate back to u1: %+v err=%v", r3, err)
	}

	// EnqueueCPUJob + ClaimCPUJobs + ApplyJobResultCAS fencing on launching/running + attempt + 422 http_code.
	j, created, err := s.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{
		Kind: "recluster", Lane: "interactive", RefType: "run", RefID: strconv.FormatInt(r1.ID, 10),
		Spec: json.RawMessage(`{"allowed_reads":[]}`),
	})
	if err != nil || !created {
		t.Fatalf("EnqueueCPUJob: %v created=%v", err, created)
	}
	claimed, err := s.ClaimCPUJobs(ctx, store.LaneCaps{Interactive: 2, Run: 2, Bulk: 2}, nil)
	if err != nil || len(claimed) != 1 || claimed[0].Job.State != "launching" || claimed[0].Job.Attempt != 1 {
		t.Fatalf("ClaimCPUJobs: %+v err=%v", claimed, err)
	}
	// Verify active signer token auth.
	if _, err := s.AuthenticateActiveJobToken(ctx, j.ID, claimed[0].SignToken); err != nil {
		t.Fatalf("AuthenticateActiveJobToken failed: %v", err)
	}
	if _, err := s.AuthenticateActiveJobToken(ctx, j.ID, "wrong-token"); !errors.Is(err, store.ErrInvalidAuth) {
		t.Fatalf("wrong token got %v, want ErrInvalidAuth", err)
	}
	// Fast job completes while still in 'launching' with 422 typed error.
	applied, err := s.ApplyJobResultCAS(ctx, j.ID, 1, store.JobResultFile{
		JobID: j.ID.String(), Attempt: 1, Status: "error", HTTPCode: 422, Retryable: false, Error: "bad resolution",
	}, nil)
	if err != nil || !applied {
		t.Fatalf("ApplyJobResultCAS in launching with 422 failed: applied=%v err=%v", applied, err)
	}
	// Stale second CAS must fail cleanly.
	applied2, err := s.ApplyJobResultCAS(ctx, j.ID, 1, store.JobResultFile{
		JobID: j.ID.String(), Attempt: 1, Status: "ok", HTTPCode: 200,
	}, func(tx pgx.Tx) error {
		t.Fatal("domain callback must not run on stale CAS")
		return nil
	})
	if err != nil || applied2 {
		t.Fatalf("stale CAS should return false: applied=%v err=%v", applied2, err)
	}
}

func TestT2ConflictMatrixAndReaderLeases(t *testing.T) {
	ctx := context.Background()
	s := setupStore(t, "")

	if _, err := s.Pool().Exec(ctx, `
		INSERT INTO samples (id, name, source, bytes, cells, genes, summary, artifact_generation, storage_bytes)
		VALUES ('s1', 'sample1', 'upload', 100, 10, 5, '{}', 'g1', 500)`); err != nil {
		t.Fatal(err)
	}
	var runID int64
	if err := s.Pool().QueryRow(ctx, `
		INSERT INTO runs (sample_id, model, task, arguments, input, state, output_key, artifact_generation, storage_bytes)
		VALUES ('s1', 'm1', 'embedding', '{}', '{}', 'done', 'runs/1/e1/output.h5ad', 'g2', 700) RETURNING id`).Scan(&runID); err != nil {
		t.Fatal(err)
	}

	// Active reader lease blocks DELETE /api/runs/{id} and DELETE /api/samples/{id} with ErrConflict.
	lease, err := s.AcquireReaderLease(ctx, "run", strconv.FormatInt(runID, 10), "g2", 120*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.DeleteRunTx(ctx, runID); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("DeleteRunTx with active reader lease got %v, want ErrConflict", err)
	}
	if _, err := s.DeleteSampleTx(ctx, "s1"); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("DeleteSampleTx with active reader lease got %v, want ErrConflict", err)
	}

	// Simulate replica crash: lease expires without ReleaseReaderLease.
	time.Sleep(150 * time.Millisecond)

	// Active recluster Job on a done run is transactionally cancelled by DeleteRunTx.
	j, _, err := s.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{
		Kind: "recluster", Lane: "interactive", RefType: "run", RefID: strconv.FormatInt(runID, 10),
		Spec: json.RawMessage(`{}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	claimed, err := s.ClaimCPUJobs(ctx, store.LaneCaps{Interactive: 2, Run: 2, Bulk: 2}, nil)
	if err != nil || len(claimed) != 1 {
		t.Fatalf("ClaimCPUJobs: %v", err)
	}

	k8sNames, err := s.DeleteRunTx(ctx, runID)
	if err != nil {
		t.Fatalf("DeleteRunTx after lease expiry failed: %v", err)
	}
	if len(k8sNames) != 1 || k8sNames[0] != claimed[0].Job.K8sJobName {
		t.Fatalf("expected cancelled k8s job %q, got %v", claimed[0].Job.K8sJobName, k8sNames)
	}
	// Late write from killed recluster pod is rejected by CAS because cancel_requested=true.
	applied, err := s.ApplyJobResultCAS(ctx, j.ID, 1, store.JobResultFile{
		JobID: j.ID.String(), Attempt: 1, Status: "ok", HTTPCode: 200,
	}, nil)
	if err != nil || applied {
		t.Fatalf("late pod CAS after delete should be rejected: applied=%v err=%v", applied, err)
	}

	// Active preprocess Job blocks DeleteSampleTx with 409.
	prep, _, err := s.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{
		Kind: "preprocess", Lane: "bulk", RefType: "sample", RefID: "s1", Spec: json.RawMessage(`{}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.DeleteSampleTx(ctx, "s1"); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("DeleteSampleTx during active preprocess got %v, want ErrConflict", err)
	}
	if _, err := s.Pool().Exec(ctx, `UPDATE cpu_jobs SET state='done' WHERE id=$1`, prep.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := s.DeleteSampleTx(ctx, "s1"); err != nil {
		t.Fatalf("DeleteSampleTx after preprocess done failed: %v", err)
	}
	_ = s.ReleaseReaderLease(ctx, lease.ID)
}

// A delete of a batch removes its runs, and cancels the jobs of the batch and of its runs.
func TestDeleteBatchCancelsTheJobsOfItsRuns(t *testing.T) {
	ctx := context.Background()
	s := setupStore(t, "")
	var batchID, runID, otherID int64
	if err := s.Pool().QueryRow(ctx, `
		WITH one AS (INSERT INTO samples (id, name, source, bytes, cells, genes, summary, artifact_generation, storage_bytes)
			VALUES ('s1', 'sample1', 'upload', 100, 10, 5, '{}', 'g1', 500) RETURNING id)
		INSERT INTO batches (name, model, task, arguments, input_policy, state, total_runs, turn)
		SELECT 'b', 'm1', 'embedding', '{}', '{}', 'done', 1, 0 FROM one RETURNING id`).Scan(&batchID); err != nil {
		t.Fatal(err)
	}
	for id, batch := range map[*int64]*int64{&runID: &batchID, &otherID: nil} {
		if err := s.Pool().QueryRow(ctx, `
			INSERT INTO runs (sample_id, batch_id, model, task, arguments, input, state)
			VALUES ('s1', $1, 'm1', 'embedding', '{}', '{}', 'done') RETURNING id`, batch).Scan(id); err != nil {
			t.Fatal(err)
		}
	}
	jobs := map[string]string{}
	for name, ref := range map[string][2]string{
		"batch": {"batch", strconv.FormatInt(batchID, 10)}, "run": {"run", strconv.FormatInt(runID, 10)},
		"other": {"run", strconv.FormatInt(otherID, 10)},
	} {
		j, _, err := s.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{
			Kind: "recluster", Lane: "interactive", RefType: ref[0], RefID: ref[1], Spec: json.RawMessage(`{}`),
		})
		if err != nil {
			t.Fatal(err)
		}
		jobs[name] = j.ID.String()
	}
	if _, err := s.DeleteBatchTx(ctx, batchID); err != nil {
		t.Fatalf("DeleteBatchTx: %v", err)
	}
	for name, want := range map[string]string{"batch": "cancelled", "run": "cancelled", "other": "queued"} {
		var state string
		if err := s.Pool().QueryRow(ctx, `SELECT state FROM cpu_jobs WHERE id = $1`, jobs[name]).Scan(&state); err != nil || state != want {
			t.Errorf("job of the %s: state %q, want %q (%v)", name, state, want, err)
		}
	}
	var runs int
	if err := s.Pool().QueryRow(ctx, `SELECT count(*) FROM runs`).Scan(&runs); err != nil || runs != 1 {
		t.Errorf("%d runs stay, want 1 (%v)", runs, err)
	}
	if _, err := s.DeleteBatchTx(ctx, batchID); !errors.Is(err, store.ErrNotFound) {
		t.Errorf("second delete: %v, want ErrNotFound", err)
	}
}
