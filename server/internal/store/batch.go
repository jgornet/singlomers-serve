package store

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

// Lock order of the transactions that end a member run: batches, then runs, then cpu_jobs. ClaimNextRun locks a queued
// run before its batch, so a deadlock with a cancel stays possible, and inTx repeats a transaction that lost one.

const deadlockAttempts = 4

// inTx runs change in a transaction and commits it. It repeats a transaction that PostgreSQL stopped for a deadlock.
func (s *Store) inTx(ctx context.Context, change func(tx pgx.Tx) error) error {
	var err error
	for range deadlockAttempts {
		err = pgx.BeginFunc(ctx, s.pool, change)
		var pgErr *pgconn.PgError
		if !errors.As(err, &pgErr) || pgErr.Code != "40P01" {
			return err
		}
	}
	return err
}

// lockBatchOfRunTx locks the batch of a run, before the caller changes the run. It returns 0 for a standalone run.
func lockBatchOfRunTx(ctx context.Context, tx pgx.Tx, runID int64) (int64, error) {
	var batchID *int64
	err := tx.QueryRow(ctx, `SELECT batch_id FROM runs WHERE id = $1`, runID).Scan(&batchID)
	if errors.Is(err, pgx.ErrNoRows) || (err == nil && batchID == nil) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	_, err = tx.Exec(ctx, `SELECT 1 FROM batches WHERE id = $1 FOR UPDATE`, *batchID)
	return *batchID, err
}

// settleRun changes a run in a transaction that holds the lock of its batch. change tells if the run reached a terminal
// state: then the same transaction advances the batch.
func (s *Store) settleRun(ctx context.Context, runID int64, change func(tx pgx.Tx) (settled bool, err error)) error {
	return s.inTx(ctx, func(tx pgx.Tx) error {
		batchID, err := lockBatchOfRunTx(ctx, tx, runID)
		if err != nil {
			return err
		}
		settled, err := change(tx)
		if err != nil || !settled || batchID == 0 {
			return err
		}
		return s.AdvanceBatchIfSettledTx(ctx, tx, batchID)
	})
}

// AdvanceBatchOfRunTx advances the batch of a run that the caller ended in this transaction.
func (s *Store) AdvanceBatchOfRunTx(ctx context.Context, tx pgx.Tx, runID int64) error {
	batchID, err := lockBatchOfRunTx(ctx, tx, runID)
	if err != nil || batchID == 0 {
		return err
	}
	return s.AdvanceBatchIfSettledTx(ctx, tx, batchID)
}

// AdvanceBatchIfSettledTx ends the member phase of a batch when no member is active. 1 done member or more gives the
// state deriving and 1 derive_batch job. No done member gives failed, or cancelled when each member was cancelled.
func (s *Store) AdvanceBatchIfSettledTx(ctx context.Context, tx pgx.Tx, batchID int64) error {
	var state string
	var cancelRequested bool
	err := tx.QueryRow(ctx, `SELECT state, cancel_requested FROM batches WHERE id = $1 FOR UPDATE`, batchID).Scan(&state, &cancelRequested)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil
	}
	if err != nil {
		return err
	}
	switch state {
	case "deriving", "done", "failed", "cancelled":
		return nil
	}
	var active, done, cancelled, total int
	if err := tx.QueryRow(ctx, `
		SELECT count(*) FILTER (WHERE state IN ('queued', 'running', 'waiting', 'deriving')),
		       count(*) FILTER (WHERE state = 'done'), count(*) FILTER (WHERE state = 'cancelled'), count(*)
		FROM runs WHERE batch_id = $1`, batchID).Scan(&active, &done, &cancelled, &total); err != nil {
		return err
	}
	if active > 0 {
		return nil
	}
	if done == 0 || cancelRequested {
		next, message := "failed", "no run of the batch is done"
		if cancelRequested || (total > 0 && cancelled == total) {
			next, message = "cancelled", ""
		}
		_, err := tx.Exec(ctx, `
			UPDATE batches SET state = $2, error = NULLIF($3, ''), finished_at = now() WHERE id = $1`, batchID, next, message)
		return err
	}
	if _, err := tx.Exec(ctx, `
		UPDATE batches SET state = 'deriving', error = NULL, finished_at = NULL WHERE id = $1`, batchID); err != nil {
		return err
	}
	spec, err := s.DeriveBatchSpec(ctx, tx, batchID)
	if err != nil {
		return err
	}
	_, err = tx.Exec(ctx, `
		INSERT INTO cpu_jobs (id, kind, lane, ref_type, ref_id, dedupe_key, state, spec)
		VALUES ($1, 'derive_batch', 'bulk', 'batch', $2, $3, 'queued', $4)
		ON CONFLICT DO NOTHING`,
		uuid.New(), strconv.FormatInt(batchID, 10), fmt.Sprintf("derive_batch:%d", batchID), spec)
	return err
}

// FinishReadyBatches advances the batches that have no active member and did not move: a bulk lease recovery failed the
// last member, or a server from before this release ended it. It returns the number of batches that it looked at.
func (s *Store) FinishReadyBatches(ctx context.Context, limit int, minCreatedAt *time.Time) (int, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT id FROM batches b
		WHERE state IN ('queued', 'running') AND ($2::timestamptz IS NULL OR created_at >= $2)
		  AND NOT EXISTS (SELECT 1 FROM runs r WHERE r.batch_id = b.id
		                  AND r.state IN ('queued', 'running', 'waiting', 'deriving'))
		ORDER BY id LIMIT $1`, limit, minCreatedAt)
	if err != nil {
		return 0, err
	}
	ids, err := pgx.CollectRows(rows, pgx.RowTo[int64])
	if err != nil {
		return 0, err
	}
	var failures []error
	for _, id := range ids {
		if err := s.inTx(ctx, func(tx pgx.Tx) error { return s.AdvanceBatchIfSettledTx(ctx, tx, id) }); err != nil {
			failures = append(failures, fmt.Errorf("batch %d: %w", id, err)) // the other batches still advance
		}
	}
	return len(ids), errors.Join(failures...)
}

// CancelBatchTx cancels an active batch, its active members and their CPU jobs. It returns the Kubernetes job names.
func (s *Store) CancelBatchTx(ctx context.Context, batchID int64) ([]string, error) {
	var names []string
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `
			UPDATE batches SET cancel_requested = TRUE, state = 'cancelled', finished_at = now()
			WHERE id = $1 AND state IN ('queued', 'running', 'deriving')`, batchID)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			var state string
			err := tx.QueryRow(ctx, `SELECT state FROM batches WHERE id = $1`, batchID).Scan(&state)
			if errors.Is(err, pgx.ErrNoRows) {
				return fmt.Errorf("%w: batch %d", ErrNotFound, batchID)
			}
			if err != nil {
				return err
			}
			return fmt.Errorf("%w: batch %d is already %s", ErrConflict, batchID, state)
		}
		// A running or waiting member stops in the leader, which reads cancel_requested.
		if _, err := tx.Exec(ctx, `
			UPDATE runs SET cancel_requested = TRUE,
			    finished_at = CASE WHEN state IN ('queued', 'deriving') THEN now() ELSE finished_at END,
			    state = CASE WHEN state IN ('queued', 'deriving') THEN 'cancelled' ELSE state END
			WHERE batch_id = $1 AND state IN ('queued', 'running', 'waiting', 'deriving')`, batchID); err != nil {
			return err
		}
		rows, err := tx.Query(ctx, `
			UPDATE cpu_jobs SET cancel_requested = TRUE,
			    finished_at = CASE WHEN state = 'queued' THEN now() ELSE finished_at END,
			    state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END
			WHERE state IN ('queued', 'launching', 'running')
			  AND ((ref_type = 'batch' AND ref_id = $1::text)
			    OR (ref_type = 'run' AND kind = 'derive_run'
			        AND ref_id IN (SELECT id::text FROM runs WHERE batch_id = $1::bigint)))
			RETURNING COALESCE(k8s_job_name, '')`, strconv.FormatInt(batchID, 10))
		if err != nil {
			return err
		}
		names, err = collectNonEmpty(rows)
		return err
	})
	return names, err
}

// RetryBatchTx queues the failed and cancelled members of a settled batch again with a full wake budget. A batch whose
// members are all done derives its cohort again. It returns the new state of the batch.
func (s *Store) RetryBatchTx(ctx context.Context, batchID int64) (string, error) {
	var next string
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		var state string
		err := tx.QueryRow(ctx, `SELECT state FROM batches WHERE id = $1 FOR UPDATE`, batchID).Scan(&state)
		if errors.Is(err, pgx.ErrNoRows) {
			return fmt.Errorf("%w: batch %d", ErrNotFound, batchID)
		}
		if err != nil {
			return err
		}
		if state != "cancelled" && state != "failed" && state != "done" {
			return fmt.Errorf("%w: batch %d is %s", ErrConflict, batchID, state)
		}
		var active int
		if err := tx.QueryRow(ctx, `
			SELECT count(*) FROM runs WHERE batch_id = $1 AND state IN ('queued', 'running', 'waiting', 'deriving')`,
			batchID).Scan(&active); err != nil {
			return err
		}
		if active > 0 { // the leader still stops the members of a batch that was cancelled a moment ago
			return fmt.Errorf("%w: %d runs of batch %d are active", ErrConflict, active, batchID)
		}
		tag, err := tx.Exec(ctx, `
			UPDATE runs SET state = 'queued', cancel_requested = FALSE, attempts = 0, derive_attempts = 0, wait_seconds = 0,
			    status = NULL, error = NULL, finished_at = NULL, lease_until = NULL
			WHERE batch_id = $1 AND state IN ('failed', 'cancelled')`, batchID)
		if err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `
			UPDATE batches SET state = 'running', cancel_requested = FALSE, derive_attempts = 0, error = NULL, finished_at = NULL
			WHERE id = $1`, batchID); err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			if err := s.AdvanceBatchIfSettledTx(ctx, tx, batchID); err != nil {
				return err
			}
		}
		return tx.QueryRow(ctx, `SELECT state FROM batches WHERE id = $1`, batchID).Scan(&next)
	})
	return next, err
}
