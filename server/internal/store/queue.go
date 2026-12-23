package store

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
)

func nextTurnTx(ctx context.Context, tx pgx.Tx) (int64, error) {
	var turn int64
	err := tx.QueryRow(ctx, `UPDATE counters SET value = value + 1 WHERE name = 'turn' RETURNING value`).Scan(&turn)
	return turn, err
}

func joinRingTx(ctx context.Context, tx pgx.Tx, userKey int64, model string) error {
	turn, err := nextTurnTx(ctx, tx)
	if err != nil {
		return err
	}
	_, err = tx.Exec(ctx, `
		INSERT INTO queue_users (user_key, model, turn) VALUES ($1, $2, $3)
		ON CONFLICT (user_key, model) DO NOTHING`, userKey, model, turn)
	return err
}

// ClaimNextRun atomically selects the next queued run for `model` using 2-level
// user/batch round-robin fairness, increments dispatch_epoch, sets lease_until,
// advances user & batch ring turns, and transitions the run (and queued batch) to 'running'.
func (s *Store) ClaimNextRun(ctx context.Context, model string, leaseTTL time.Duration, minCreatedAt *time.Time) (*Run, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback(ctx)

	var runID int64
	var userKey int64
	var batchID *int64
	var curAttempts int
	err = tx.QueryRow(ctx, `
		SELECT r.id, COALESCE(r.created_by_user_id, 0) AS user_key, r.batch_id, r.attempts
		FROM runs r
		LEFT JOIN batches b ON b.id = r.batch_id
		LEFT JOIN queue_users q ON q.user_key = COALESCE(r.created_by_user_id, 0) AND q.model = r.model
		WHERE r.model = $1 AND r.state = 'queued' AND r.cancel_requested = FALSE
		  AND (r.lease_until IS NULL OR r.lease_until <= now())
		  AND ($2::timestamptz IS NULL OR r.created_at >= $2)
		ORDER BY COALESCE(q.turn, 0), COALESCE(r.created_by_user_id, 0),
		         COALESCE(b.turn, r.turn, r.id), COALESCE(r.batch_order, 0), r.id
		LIMIT 1
		FOR UPDATE OF r SKIP LOCKED`, model, minCreatedAt).Scan(&runID, &userKey, &batchID, &curAttempts)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}

	userTurn, err := nextTurnTx(ctx, tx)
	if err != nil {
		return nil, err
	}
	if _, err := tx.Exec(ctx, `
		INSERT INTO queue_users (user_key, model, turn) VALUES ($1, $2, $3)
		ON CONFLICT (user_key, model) DO UPDATE SET turn = EXCLUDED.turn`, userKey, model, userTurn); err != nil {
		return nil, err
	}
	if batchID != nil {
		batchTurn, err := nextTurnTx(ctx, tx)
		if err != nil {
			return nil, err
		}
		if _, err := tx.Exec(ctx, `
			UPDATE batches SET turn = $1, state = CASE WHEN state = 'queued' THEN 'running' ELSE state END
			WHERE id = $2`, batchTurn, *batchID); err != nil {
			return nil, err
		}
	}

	leaseUntil := time.Now().UTC().Add(leaseTTL)
	var r Run
	var argsRaw, inputRaw []byte
	var errStr, objPrefix, outKey *string
	err = tx.QueryRow(ctx, `
		UPDATE runs
		SET state = 'running', attempts = $1, dispatch_epoch = dispatch_epoch + 1, lease_until = $2
		WHERE id = $3 AND state = 'queued' AND cancel_requested = FALSE
		RETURNING id, sample_id, batch_id, batch_order, turn, model, task, arguments, input, form,
		          state, attempts, derive_attempts, dispatch_epoch, lease_until, cancel_requested,
		          artifact_generation, storage_bytes, status, error, cells, request_bytes, output_bytes,
		          object_prefix, output_key, classifier_id, sanity_report, created_by_user_id,
		          wait_seconds, request_seconds, derive_seconds, created_at, finished_at`,
		curAttempts+1, leaseUntil, runID,
	).Scan(
		&r.ID, &r.SampleID, &r.BatchID, &r.BatchOrder, &r.Turn, &r.Model, &r.Task, &argsRaw, &inputRaw, &r.Form,
		&r.State, &r.Attempts, &r.DeriveAttempts, &r.DispatchEpoch, &r.LeaseUntil, &r.CancelRequested,
		&r.ArtifactGeneration, &r.StorageBytes, &r.Status, &errStr, &r.Cells, &r.RequestBytes, &r.OutputBytes,
		&objPrefix, &outKey, &r.ClassifierID, &r.SanityReport, &r.CreatedByUserID,
		&r.WaitSeconds, &r.RequestSeconds, &r.DeriveSeconds, &r.CreatedAt, &r.FinishedAt,
	)
	if err != nil {
		return nil, err
	}
	if errStr != nil {
		r.Error = *errStr
	}
	if objPrefix != nil {
		r.ObjectPrefix = *objPrefix
	}
	if outKey != nil {
		r.OutputKey = *outKey
	}
	_ = json.Unmarshal(argsRaw, &r.Arguments)
	_ = json.Unmarshal(inputRaw, &r.Input)
	if err := tx.Commit(ctx); err != nil {
		return nil, err
	}
	return &r, nil
}

// RenewRunLease extends the lease of a run that the leader holds, during a GPU call or during a wake wait.
func (s *Store) RenewRunLease(ctx context.Context, runID, epoch int64, ttl time.Duration) (bool, error) {
	tag, err := s.pool.Exec(ctx, `
		UPDATE runs SET lease_until = $1
		WHERE id = $2 AND state IN ('running', 'waiting') AND dispatch_epoch = $3`,
		time.Now().UTC().Add(ttl), runID, epoch)
	return tag.RowsAffected() == 1, err
}

// SetRunWaitingCAS moves a run from running to waiting for a model that has no capacity yet. The epoch and the lease
// stay. wait_seconds counts the whole wake: postSeconds is the time that Switchyard held the refused call.
func (s *Store) SetRunWaitingCAS(ctx context.Context, runID, epoch int64, postSeconds float64) (bool, error) {
	tag, err := s.pool.Exec(ctx, `
		UPDATE runs SET state = 'waiting', wait_seconds = wait_seconds + $3
		WHERE id = $1 AND state = 'running' AND dispatch_epoch = $2 AND cancel_requested = FALSE`,
		runID, epoch, postSeconds)
	return tag.RowsAffected() == 1, err
}

// ResumeRunCAS moves a run from waiting back to running after a delay of delaySeconds.
func (s *Store) ResumeRunCAS(ctx context.Context, runID, epoch int64, delaySeconds float64) (bool, error) {
	tag, err := s.pool.Exec(ctx, `
		UPDATE runs SET state = 'running', wait_seconds = wait_seconds + $3
		WHERE id = $1 AND state = 'waiting' AND dispatch_epoch = $2 AND cancel_requested = FALSE`,
		runID, epoch, delaySeconds)
	return tag.RowsAffected() == 1, err
}

// RequeueRunPlannedCAS returns a GPU run to 'queued' on planned leader SIGTERM without burning an attempt. It adds
// unsavedWaitSeconds, the part of the wake that no other call wrote, so the next leader keeps the same wake budget.
func (s *Store) RequeueRunPlannedCAS(ctx context.Context, runID, epoch int64, unsavedWaitSeconds float64) (bool, error) {
	tag, err := s.pool.Exec(ctx, `
		UPDATE runs
		SET state = 'queued', attempts = GREATEST(attempts - 1, 0), lease_until = NULL, wait_seconds = wait_seconds + $3
		WHERE id = $1 AND state IN ('running', 'waiting') AND dispatch_epoch = $2 AND cancel_requested = FALSE`,
		runID, epoch, unsavedWaitSeconds)
	return tag.RowsAffected() == 1, err
}

// RecoverExpiredRunLeases bumps dispatch_epoch and requeues crashed running and waiting runs whose lease expired.
func (s *Store) RecoverExpiredRunLeases(ctx context.Context, maxAttempts int, minCreatedAt *time.Time) (int64, error) {
	tag, err := s.pool.Exec(ctx, `
		UPDATE runs
		SET state = CASE WHEN attempts >= $1 THEN 'failed' ELSE 'queued' END,
		    error = CASE WHEN attempts >= $1 THEN 'leader lease expired after max attempts' ELSE error END,
		    finished_at = CASE WHEN attempts >= $1 THEN now() ELSE finished_at END,
		    dispatch_epoch = dispatch_epoch + 1,
		    lease_until = NULL
		WHERE state IN ('running', 'waiting') AND lease_until IS NOT NULL AND lease_until < now()
		  AND ($2::timestamptz IS NULL OR created_at >= $2)`,
		maxAttempts, minCreatedAt)
	return tag.RowsAffected(), err
}

// FailOrRetryRunCAS queues a run again after a retryable fault, or fails it. A queued run has the time of its next
// attempt in lease_until: ClaimNextRun does not take it before retryDelay is over, and the other runs of the model
// continue. The last member that fails ends its batch.
func (s *Store) FailOrRetryRunCAS(
	ctx context.Context, runID, epoch int64, status int, errMsg string, retryable bool, maxAttempts int, retryDelay time.Duration,
) (bool, error) {
	var changed bool
	err := s.settleRun(ctx, runID, func(tx pgx.Tx) (bool, error) {
		var state string
		err := tx.QueryRow(ctx, `
			UPDATE runs
			SET state = CASE WHEN $4 AND attempts < $5 THEN 'queued' ELSE 'failed' END,
			    status = $3,
			    error = $6,
			    lease_until = CASE WHEN $4 AND attempts < $5 THEN now() + make_interval(secs => $7) END,
			    finished_at = CASE WHEN $4 AND attempts < $5 THEN NULL ELSE now() END
			WHERE id = $1 AND state = 'running' AND dispatch_epoch = $2
			RETURNING state`,
			runID, epoch, status, retryable, maxAttempts, truncate500(errMsg), retryDelay.Seconds()).Scan(&state)
		if errors.Is(err, pgx.ErrNoRows) {
			return false, nil
		}
		changed = err == nil
		return state == "failed", err
	})
	return changed && err == nil, err
}

// SetRunRequestCAS records the form ("body" or "uri") and the size of the request of a run before its GPU call.
func (s *Store) SetRunRequestCAS(ctx context.Context, runID, epoch int64, form string, requestBytes int64) (bool, error) {
	formJSON, _ := json.Marshal(form)
	tag, err := s.pool.Exec(ctx, `
		UPDATE runs SET form = $3, request_bytes = $4
		WHERE id = $1 AND state = 'running' AND dispatch_epoch = $2`, runID, epoch, formJSON, requestBytes)
	return tag.RowsAffected() == 1, err
}

// MarkRunCancelledCAS ends a run whose GPU call or wake wait stopped after a cancel request.
func (s *Store) MarkRunCancelledCAS(ctx context.Context, runID, epoch int64) (bool, error) {
	var changed bool
	err := s.settleRun(ctx, runID, func(tx pgx.Tx) (bool, error) {
		tag, err := tx.Exec(ctx, `
			UPDATE runs SET state = 'cancelled', lease_until = NULL, finished_at = now()
			WHERE id = $1 AND state IN ('running', 'waiting') AND dispatch_epoch = $2`, runID, epoch)
		changed = err == nil && tag.RowsAffected() == 1
		return changed, err
	})
	return changed && err == nil, err
}

// CompleteGPURunAndEnqueueDeriveCAS moves a run to deriving and enqueues its derive_run job in 1 transaction.
func (s *Store) CompleteGPURunAndEnqueueDeriveCAS(
	ctx context.Context, runID, epoch int64, outputKey string, outputBytes int64, cells *int, reqSeconds float64,
) (uuid.UUID, bool, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return uuid.Nil, false, err
	}
	defer tx.Rollback(ctx)

	tag, err := tx.Exec(ctx, `
		UPDATE runs
		SET state = 'deriving', output_key = $3, output_bytes = $4, cells = $5,
		    request_seconds = $6, lease_until = NULL
		WHERE id = $1 AND state = 'running' AND dispatch_epoch = $2 AND cancel_requested = FALSE`,
		runID, epoch, outputKey, outputBytes, cells, reqSeconds)
	if err != nil || tag.RowsAffected() == 0 {
		return uuid.Nil, false, err
	}
	deriveSpec, err := s.deriveRunSpec(ctx, tx, runID)
	if err != nil {
		return uuid.Nil, false, err
	}
	jobID := uuid.New()
	if _, err := tx.Exec(ctx, `
		INSERT INTO cpu_jobs (id, kind, lane, ref_type, ref_id, state, spec)
		VALUES ($1, 'derive_run', 'run', 'run', $2, 'queued', $3)`,
		jobID, strconv.FormatInt(runID, 10), deriveSpec); err != nil {
		return uuid.Nil, false, err
	}
	return jobID, true, tx.Commit(ctx)
}

type EnqueueCPUJobParams struct {
	Kind      string
	Lane      string
	RefType   string
	RefID     string
	DedupeKey *string
	Spec      json.RawMessage
}

const cpuJobColumns = `id, kind, lane, ref_type, ref_id, dedupe_key, state, cancel_requested,
	COALESCE(k8s_job_name, ''), COALESCE(sign_token_hash, ''), attempt, stockout_requeues,
	spec, result, http_code, COALESCE(error, ''), peak_rss_bytes,
	created_at, launched_at, container_started_at, finished_at`

func scanCPUJob(row pgx.Row) (CPUJob, error) {
	var j CPUJob
	err := row.Scan(
		&j.ID, &j.Kind, &j.Lane, &j.RefType, &j.RefID, &j.DedupeKey,
		&j.State, &j.CancelRequested, &j.K8sJobName, &j.SignTokenHash,
		&j.Attempt, &j.StockoutRequeues, &j.Spec, &j.Result, &j.HTTPCode,
		&j.Error, &j.PeakRSSBytes, &j.CreatedAt, &j.LaunchedAt,
		&j.ContainerStartedAt, &j.FinishedAt,
	)
	return j, err
}

// EnqueueCPUJob is EnqueueCPUJobTx in its own transaction.
func (s *Store) EnqueueCPUJob(ctx context.Context, p EnqueueCPUJobParams) (CPUJob, bool, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return CPUJob{}, false, err
	}
	defer tx.Rollback(ctx)
	job, created, err := s.EnqueueCPUJobTx(ctx, tx, p)
	if err != nil {
		return CPUJob{}, false, err
	}
	return job, created, tx.Commit(ctx)
}

// EnqueueCPUJobTx inserts a job. With a dedupe key, an equal active job is the answer, and created is false. With no
// key, an active job of the same kind and target gives ErrConflict. The insert never fails on the 2 unique indexes,
// because an error would stop the transaction of the caller.
func (s *Store) EnqueueCPUJobTx(ctx context.Context, tx pgx.Tx, p EnqueueCPUJobParams) (job CPUJob, created bool, err error) {
	for range 3 { // the active job can finish between the insert and the read
		job, err = scanCPUJob(tx.QueryRow(ctx, `
			INSERT INTO cpu_jobs (id, kind, lane, ref_type, ref_id, dedupe_key, state, spec)
			VALUES ($1, $2, $3, $4, $5, $6, 'queued', $7)
			ON CONFLICT DO NOTHING
			RETURNING `+cpuJobColumns, uuid.New(), p.Kind, p.Lane, p.RefType, p.RefID, p.DedupeKey, p.Spec))
		if !errors.Is(err, pgx.ErrNoRows) {
			return job, err == nil, err
		}
		if p.DedupeKey == nil {
			break
		}
		job, err = scanCPUJob(tx.QueryRow(ctx, `
			SELECT `+cpuJobColumns+` FROM cpu_jobs
			WHERE kind = $1 AND dedupe_key = $2 AND state IN ('queued', 'launching', 'running')`, p.Kind, *p.DedupeKey))
		if !errors.Is(err, pgx.ErrNoRows) {
			return job, false, err
		}
	}
	return CPUJob{}, false, fmt.Errorf("%w: a %s job of %s %s is active", ErrConflict, p.Kind, p.RefType, p.RefID)
}

type LaneCaps struct {
	Interactive int
	Run         int
	Bulk        int
}

type ClaimedJob struct {
	Job       CPUJob
	SignToken string
}

// ClaimCPUJobs claims queued jobs respecting interactive > run > bulk priority,
// per-lane active concurrency caps, cancel_requested=false, and optional smoke cutoff.
func (s *Store) ClaimCPUJobs(ctx context.Context, caps LaneCaps, minCreatedAt *time.Time) ([]ClaimedJob, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback(ctx)

	active := map[string]int{"interactive": 0, "run": 0, "bulk": 0}
	rows, err := tx.Query(ctx, `
		SELECT lane, COUNT(*) FROM cpu_jobs
		WHERE state IN ('launching', 'running')
		GROUP BY lane`)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var lane string
		var cnt int
		if err := rows.Scan(&lane, &cnt); err != nil {
			rows.Close()
			return nil, err
		}
		active[lane] = cnt
	}
	rows.Close()

	laneLimit := map[string]int{
		"interactive": caps.Interactive,
		"run":         caps.Run,
		"bulk":        caps.Bulk,
	}

	var claimed []ClaimedJob
	for _, lane := range []string{"interactive", "run", "bulk"} {
		slots := laneLimit[lane] - active[lane]
		if slots <= 0 {
			continue
		}
		qRows, err := tx.Query(ctx, `
			SELECT id, attempt FROM cpu_jobs
			WHERE state = 'queued' AND lane = $1 AND cancel_requested = FALSE
			  AND ($2::timestamptz IS NULL OR created_at >= $2)
			ORDER BY created_at ASC
			LIMIT $3
			FOR UPDATE SKIP LOCKED`, lane, minCreatedAt, slots)
		if err != nil {
			return nil, err
		}
		type cand struct {
			id      uuid.UUID
			attempt int
		}
		var cands []cand
		for qRows.Next() {
			var c cand
			if err := qRows.Scan(&c.id, &c.attempt); err != nil {
				qRows.Close()
				return nil, err
			}
			cands = append(cands, c)
		}
		qRows.Close()

		for _, c := range cands {
			rawTok := make([]byte, 32)
			if _, err := rand.Read(rawTok); err != nil {
				return nil, err
			}
			token := hex.EncodeToString(rawTok)
			tokHash := HashJobToken(token)
			nextAttempt := c.attempt + 1
			k8sName := fmt.Sprintf("sw-job-%s-a%d", c.id.String()[:8], nextAttempt)

			var j CPUJob
			err := tx.QueryRow(ctx, `
				UPDATE cpu_jobs
				SET state = 'launching', attempt = $2, k8s_job_name = $3,
				    sign_token_hash = $4, launched_at = now(), container_started_at = NULL
				WHERE id = $1 AND state = 'queued' AND cancel_requested = FALSE
				RETURNING id, kind, lane, ref_type, ref_id, dedupe_key, state, cancel_requested,
				          COALESCE(k8s_job_name, ''), COALESCE(sign_token_hash, ''), attempt, stockout_requeues,
				          spec, result, http_code, COALESCE(error, ''), peak_rss_bytes,
				          created_at, launched_at, container_started_at, finished_at`,
				c.id, nextAttempt, k8sName, tokHash,
			).Scan(
				&j.ID, &j.Kind, &j.Lane, &j.RefType, &j.RefID, &j.DedupeKey,
				&j.State, &j.CancelRequested, &j.K8sJobName, &j.SignTokenHash,
				&j.Attempt, &j.StockoutRequeues, &j.Spec, &j.Result, &j.HTTPCode,
				&j.Error, &j.PeakRSSBytes, &j.CreatedAt, &j.LaunchedAt,
				&j.ContainerStartedAt, &j.FinishedAt,
			)
			if err != nil {
				return nil, err
			}
			claimed = append(claimed, ClaimedJob{Job: j, SignToken: token})
		}
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, err
	}
	return claimed, nil
}

// RetryRunTx starts a cancelled or failed run again. A run with a GPU output only derives its views again: the state
// becomes 'deriving' and a fresh derive_run job starts. A run with no output goes to the queue with fresh counters, and
// the returned bool is true. The run of a batch is ErrConflict, because only a retry of the batch derives the cohort.
func (s *Store) RetryRunTx(ctx context.Context, runID int64) (CPUJob, bool, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return CPUJob{}, false, err
	}
	defer tx.Rollback(ctx)

	var state, outputKey string
	var batchID *int64
	err = tx.QueryRow(ctx, `
		SELECT state, COALESCE(output_key, ''), batch_id FROM runs WHERE id = $1 FOR UPDATE`, runID).
		Scan(&state, &outputKey, &batchID)
	if errors.Is(err, pgx.ErrNoRows) {
		return CPUJob{}, false, ErrNotFound
	}
	if err != nil {
		return CPUJob{}, false, err
	}
	if batchID != nil {
		return CPUJob{}, false, fmt.Errorf("%w: run %d is in batch %d; use POST /api/batches/%d/retry", ErrConflict, runID, *batchID, *batchID)
	}
	if state != "cancelled" && state != "failed" {
		return CPUJob{}, false, fmt.Errorf("%w: run %d is %s, not cancelled or failed", ErrConflict, runID, state)
	}
	if outputKey == "" {
		_, err := tx.Exec(ctx, `
			UPDATE runs
			SET state = 'queued', cancel_requested = FALSE, attempts = 0, wait_seconds = 0, status = NULL, error = NULL,
			    finished_at = NULL, lease_until = NULL
			WHERE id = $1`, runID)
		if err != nil {
			return CPUJob{}, false, err
		}
		return CPUJob{}, true, tx.Commit(ctx)
	}
	if _, err := tx.Exec(ctx, `
		UPDATE runs
		SET state = 'deriving', cancel_requested = FALSE, derive_attempts = 0, error = NULL, finished_at = NULL
		WHERE id = $1`, runID); err != nil {
		return CPUJob{}, false, err
	}
	deriveSpec, err := s.deriveRunSpec(ctx, tx, runID)
	if err != nil {
		return CPUJob{}, false, err
	}
	jobID := uuid.New()
	var j CPUJob
	err = tx.QueryRow(ctx, `
		INSERT INTO cpu_jobs (id, kind, lane, ref_type, ref_id, state, spec)
		VALUES ($1, 'derive_run', 'run', 'run', $2, 'queued', $3)
		RETURNING id, kind, lane, ref_type, ref_id, dedupe_key, state, cancel_requested,
		          COALESCE(k8s_job_name, ''), COALESCE(sign_token_hash, ''), attempt, stockout_requeues,
		          spec, result, http_code, COALESCE(error, ''), peak_rss_bytes,
		          created_at, launched_at, container_started_at, finished_at`,
		jobID, strconv.FormatInt(runID, 10), deriveSpec,
	).Scan(
		&j.ID, &j.Kind, &j.Lane, &j.RefType, &j.RefID, &j.DedupeKey,
		&j.State, &j.CancelRequested, &j.K8sJobName, &j.SignTokenHash,
		&j.Attempt, &j.StockoutRequeues, &j.Spec, &j.Result, &j.HTTPCode,
		&j.Error, &j.PeakRSSBytes, &j.CreatedAt, &j.LaunchedAt,
		&j.ContainerStartedAt, &j.FinishedAt,
	)
	if err != nil {
		return CPUJob{}, false, err
	}
	return j, false, tx.Commit(ctx)
}

// CancelRunTx cancels a queued, running, waiting, or deriving run and marks any active cpu_jobs cancelled. A running or
// waiting run ends in the leader. The cancel of the last active member ends its batch.
func (s *Store) CancelRunTx(ctx context.Context, runID int64) ([]string, error) {
	var names []string
	err := s.settleRun(ctx, runID, func(tx pgx.Tx) (bool, error) {
		var state string
		err := tx.QueryRow(ctx, `SELECT state FROM runs WHERE id = $1 FOR UPDATE`, runID).Scan(&state)
		if errors.Is(err, pgx.ErrNoRows) {
			return false, ErrNotFound
		}
		if err != nil {
			return false, err
		}
		if state == "done" || state == "failed" || state == "cancelled" {
			return false, fmt.Errorf("%w: run %d is already %s", ErrConflict, runID, state)
		}
		if _, err := tx.Exec(ctx, `
			UPDATE runs
			SET cancel_requested = TRUE,
			    state = CASE WHEN state IN ('queued', 'deriving') THEN 'cancelled' ELSE state END,
			    finished_at = CASE WHEN state IN ('queued', 'deriving') THEN now() ELSE finished_at END
			WHERE id = $1`, runID); err != nil {
			return false, err
		}
		rows, err := tx.Query(ctx, `
			UPDATE cpu_jobs
			SET cancel_requested = TRUE,
			    state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END,
			    finished_at = CASE WHEN state = 'queued' THEN now() ELSE finished_at END
			WHERE state IN ('queued', 'launching', 'running') AND ref_type = 'run' AND ref_id = $1
			RETURNING COALESCE(k8s_job_name, '')`, strconv.FormatInt(runID, 10))
		if err != nil {
			return false, err
		}
		names, err = collectNonEmpty(rows)
		return state == "queued" || state == "deriving", err
	})
	return names, err
}
