package store

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
)

type ReaderLease struct {
	ID                 uuid.UUID
	RefType            string
	RefID              string
	ArtifactGeneration string
	ExpiresAt          time.Time
}

func (s *Store) AcquireReaderLease(ctx context.Context, refType, refID, artifactGen string, ttl time.Duration) (ReaderLease, error) {
	if ttl <= 0 {
		ttl = 60 * time.Second
	}
	lease := ReaderLease{
		ID:                 uuid.New(),
		RefType:            refType,
		RefID:              refID,
		ArtifactGeneration: artifactGen,
		ExpiresAt:          time.Now().UTC().Add(ttl),
	}
	_, err := s.pool.Exec(ctx, `
		INSERT INTO artifact_readers (id, ref_type, ref_id, artifact_generation, expires_at)
		VALUES ($1, $2, $3, $4, $5)`,
		lease.ID, lease.RefType, lease.RefID, lease.ArtifactGeneration, lease.ExpiresAt)
	return lease, err
}

// ErrLeaseLost is the error of a renewal that finds no lease: a sweep removed it, so the generation can go also.
var ErrLeaseLost = errors.New("the reader lease is gone")

func (s *Store) RenewReaderLease(ctx context.Context, leaseID uuid.UUID, ttl time.Duration) error {
	tag, err := s.pool.Exec(ctx, `UPDATE artifact_readers SET expires_at = $1 WHERE id = $2`,
		time.Now().UTC().Add(ttl), leaseID)
	if err == nil && tag.RowsAffected() == 0 {
		return ErrLeaseLost
	}
	return err
}

func (s *Store) ReleaseReaderLease(ctx context.Context, leaseID uuid.UUID) error {
	_, err := s.pool.Exec(ctx, `DELETE FROM artifact_readers WHERE id = $1`, leaseID)
	return err
}

func (s *Store) PruneExpiredReaderLeases(ctx context.Context) (int64, error) {
	tag, err := s.pool.Exec(ctx, `DELETE FROM artifact_readers WHERE expires_at <= now()`)
	return tag.RowsAffected(), err
}

func collectNonEmpty(rows pgx.Rows) ([]string, error) {
	defer rows.Close()
	var out []string
	for rows.Next() {
		var name string
		if err := rows.Scan(&name); err != nil {
			return nil, err
		}
		if name != "" {
			out = append(out, name)
		}
	}
	return out, rows.Err()
}

func checkSampleDeleteConflicts(ctx context.Context, tx pgx.Tx, sampleID string) error {
	// The lock makes a Preprocess & QC request at the same time wait, and this delete then sees its job.
	err := tx.QueryRow(ctx, `SELECT id FROM samples WHERE id = $1 FOR UPDATE`, sampleID).Scan(&sampleID)
	if errors.Is(err, pgx.ErrNoRows) {
		return ErrNotFound
	}
	if err != nil {
		return err
	}
	var inBatch bool
	if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM runs WHERE sample_id = $1 AND batch_id IS NOT NULL)`, sampleID).Scan(&inBatch); err != nil {
		return err
	}
	if inBatch {
		return fmt.Errorf("%w: sample %s belongs to a batch", ErrConflict, sampleID)
	}
	var activeGPU bool
	if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM runs WHERE sample_id = $1 AND state IN ('queued', 'running', 'waiting'))`, sampleID).Scan(&activeGPU); err != nil {
		return err
	}
	if activeGPU {
		return fmt.Errorf("%w: sample %s has an active GPU run", ErrConflict, sampleID)
	}
	var activeBlockingJob bool
	if err := tx.QueryRow(ctx, `
		SELECT EXISTS(
			SELECT 1 FROM cpu_jobs
			WHERE state IN ('queued', 'launching', 'running')
			  AND kind IN ('preprocess', 'preprocess_dry_run', 'build_request', 'cpu_fit')
			  AND ((ref_type = 'sample' AND ref_id = $1)
			       OR (spec->'sample_ids' ? $1))
		)`, sampleID).Scan(&activeBlockingJob); err != nil {
		return err
	}
	if activeBlockingJob {
		return fmt.Errorf("%w: sample %s has an active preprocess or training job", ErrConflict, sampleID)
	}
	var hasReader bool
	if err := tx.QueryRow(ctx, `
		SELECT EXISTS(
			SELECT 1 FROM artifact_readers
			WHERE expires_at > now()
			  AND ((ref_type = 'sample' AND ref_id = $1)
			       OR (ref_type = 'run' AND ref_id IN (SELECT id::text FROM runs WHERE sample_id = $1)))
		)`, sampleID).Scan(&hasReader); err != nil {
		return err
	}
	if hasReader {
		return fmt.Errorf("%w: sample %s has an active export reader", ErrConflict, sampleID)
	}
	return nil
}

func (s *Store) DeleteSampleTx(ctx context.Context, sampleID string) ([]string, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback(ctx)
	if err := checkSampleDeleteConflicts(ctx, tx, sampleID); err != nil {
		return nil, err
	}
	rows, err := tx.Query(ctx, `
		UPDATE cpu_jobs
		SET cancel_requested = TRUE,
		    state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END,
		    finished_at = CASE WHEN state = 'queued' THEN now() ELSE finished_at END
		WHERE state IN ('queued', 'launching', 'running')
		  AND ((ref_type = 'sample' AND ref_id = $1)
		       OR (ref_type = 'run' AND ref_id IN (SELECT id::text FROM runs WHERE sample_id = $1)))
		RETURNING COALESCE(k8s_job_name, '')`, sampleID)
	if err != nil {
		return nil, err
	}
	k8sNames, err := collectNonEmpty(rows)
	if err != nil {
		return nil, err
	}
	if _, err := tx.Exec(ctx, `UPDATE samples SET parent_sample_id = NULL WHERE parent_sample_id = $1`, sampleID); err != nil {
		return nil, err
	}
	if _, err := tx.Exec(ctx, `DELETE FROM samples WHERE id = $1`, sampleID); err != nil {
		return nil, err
	}
	return k8sNames, tx.Commit(ctx)
}

func checkRunDeleteConflicts(ctx context.Context, tx pgx.Tx, runID int64) error {
	var state string
	var batchID *int64
	err := tx.QueryRow(ctx, `SELECT state, batch_id FROM runs WHERE id = $1 FOR UPDATE`, runID).Scan(&state, &batchID)
	if errors.Is(err, pgx.ErrNoRows) {
		return ErrNotFound
	}
	if err != nil {
		return err
	}
	if batchID != nil {
		return fmt.Errorf("%w: run %d belongs to batch %d", ErrConflict, runID, *batchID)
	}
	if state != "done" && state != "failed" && state != "cancelled" {
		return fmt.Errorf("%w: run %d is %s; cancel before deleting", ErrConflict, runID, state)
	}
	var hasReader bool
	if err := tx.QueryRow(ctx, `
		SELECT EXISTS(SELECT 1 FROM artifact_readers WHERE ref_type = 'run' AND ref_id = $1 AND expires_at > now())`,
		strconv.FormatInt(runID, 10)).Scan(&hasReader); err != nil {
		return err
	}
	if hasReader {
		return fmt.Errorf("%w: run %d has an active export reader", ErrConflict, runID)
	}
	return nil
}

func (s *Store) DeleteRunTx(ctx context.Context, runID int64) ([]string, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback(ctx)
	if err := checkRunDeleteConflicts(ctx, tx, runID); err != nil {
		return nil, err
	}
	rows, err := tx.Query(ctx, `
		UPDATE cpu_jobs
		SET cancel_requested = TRUE,
		    state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END,
		    finished_at = CASE WHEN state = 'queued' THEN now() ELSE finished_at END
		WHERE state IN ('queued', 'launching', 'running') AND ref_type = 'run' AND ref_id = $1
		RETURNING COALESCE(k8s_job_name, '')`, strconv.FormatInt(runID, 10))
	if err != nil {
		return nil, err
	}
	k8sNames, err := collectNonEmpty(rows)
	if err != nil {
		return nil, err
	}
	if _, err := tx.Exec(ctx, `DELETE FROM runs WHERE id = $1`, runID); err != nil {
		return nil, err
	}
	return k8sNames, tx.Commit(ctx)
}

func (s *Store) DeleteBatchTx(ctx context.Context, batchID int64) ([]string, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback(ctx)

	var exists bool
	if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM batches WHERE id = $1)`, batchID).Scan(&exists); err != nil {
		return nil, err
	}
	if !exists {
		return nil, ErrNotFound
	}
	var activeMember bool
	if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM runs WHERE batch_id = $1 AND state IN ('queued', 'running', 'waiting'))`, batchID).Scan(&activeMember); err != nil {
		return nil, err
	}
	if activeMember {
		return nil, fmt.Errorf("%w: batch %d has an active GPU member run", ErrConflict, batchID)
	}
	var hasReader bool
	if err := tx.QueryRow(ctx, `
		SELECT EXISTS(SELECT 1 FROM artifact_readers WHERE ref_type = 'batch' AND ref_id = $1 AND expires_at > now())`,
		strconv.FormatInt(batchID, 10)).Scan(&hasReader); err != nil {
		return nil, err
	}
	if hasReader {
		return nil, fmt.Errorf("%w: batch %d has an active export reader", ErrConflict, batchID)
	}
	rows, err := tx.Query(ctx, `
		UPDATE cpu_jobs
		SET cancel_requested = TRUE,
		    state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END,
		    finished_at = CASE WHEN state = 'queued' THEN now() ELSE finished_at END
		WHERE state IN ('queued', 'launching', 'running')
		  AND ((ref_type = 'batch' AND ref_id = $1)
		       OR (ref_type = 'run' AND ref_id IN (SELECT id::text FROM runs WHERE batch_id = $2)))
		RETURNING COALESCE(k8s_job_name, '')`, strconv.FormatInt(batchID, 10), batchID)
	if err != nil {
		return nil, err
	}
	k8sNames, err := collectNonEmpty(rows)
	if err != nil {
		return nil, err
	}
	if _, err := tx.Exec(ctx, `DELETE FROM batches WHERE id = $1`, batchID); err != nil {
		return nil, err
	}
	return k8sNames, tx.Commit(ctx)
}

func (s *Store) CheckBatchReclusterAllowed(ctx context.Context, batchID int64) error {
	var hasConflict bool
	err := s.pool.QueryRow(ctx, `
		SELECT EXISTS(
			SELECT 1 FROM cpu_jobs
			WHERE state IN ('queued', 'launching', 'running')
			  AND ref_type = 'batch' AND ref_id = $1
			  AND kind IN ('derive_batch', 'batch_recluster')
		) OR EXISTS(
			SELECT 1 FROM artifact_readers
			WHERE ref_type = 'batch' AND ref_id = $1 AND expires_at > now()
		)`, strconv.FormatInt(batchID, 10)).Scan(&hasConflict)
	if err != nil {
		return err
	}
	if hasConflict {
		return fmt.Errorf("%w: batch %d has an active derive/recluster or export reader", ErrConflict, batchID)
	}
	return nil
}
