package training

import (
	"context"
	"encoding/json"
	"errors"
	"strconv"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

type Config struct {
	PollInterval time.Duration
	SmokeCutoff  *time.Time
}

type Manager struct {
	cfg      Config
	store    *store.Store
	upstream *upstream.Client
}

func New(cfg Config, st *store.Store, up *upstream.Client) *Manager {
	if cfg.PollInterval <= 0 {
		cfg.PollInterval = time.Second
	}
	return &Manager{cfg: cfg, store: st, upstream: up}
}

func (m *Manager) Run(ctx context.Context) {
	t := time.NewTicker(m.cfg.PollInterval)
	defer t.Stop()
	for {
		_ = m.PollOnce(ctx)
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

func (m *Manager) PollOnce(ctx context.Context) error {
	rows, err := m.store.Pool().Query(ctx, `
		SELECT id, name, recipe, base_model, base_image, dataset_id, sample_ids, hyperparams,
		       state, COALESCE(scavenger_name,''), s3_prefix, inputs_prepared_at, created_at
		FROM training_jobs
		WHERE state IN ('queued', 'running', 'preempted')
		  AND ($1::timestamptz IS NULL OR created_at >= $1)
		ORDER BY id ASC`, m.cfg.SmokeCutoff)
	if err != nil {
		return err
	}
	var jobs []store.TrainingJob
	for rows.Next() {
		var j store.TrainingJob
		var sidsRaw []byte
		if err := rows.Scan(&j.ID, &j.Name, &j.Recipe, &j.BaseModel, &j.BaseImage, &j.DatasetID,
			&sidsRaw, &j.Hyperparams, &j.State, &j.ScavengerName, &j.S3Prefix, &j.InputsPreparedAt, &j.CreatedAt); err != nil {
			rows.Close()
			return err
		}
		_ = json.Unmarshal(sidsRaw, &j.SampleIDs)
		jobs = append(jobs, j)
	}
	rows.Close()

	for _, j := range jobs {
		if err := m.SubmitOrAdvance(ctx, j); err != nil {
			continue
		}
	}
	return nil
}

// failQueued ends a queued training job with the message of an error that a later poll cannot correct.
func (m *Manager) failQueued(ctx context.Context, id int64, cause error) error {
	_, err := m.store.Pool().Exec(ctx, `
		UPDATE training_jobs SET state = 'failed', error = $2, finished_at = now() WHERE id = $1 AND state = 'queued'`,
		id, cause.Error())
	return err
}

func (m *Manager) SubmitOrAdvance(ctx context.Context, j store.TrainingJob) error {
	if m.cfg.SmokeCutoff != nil && j.CreatedAt.Before(*m.cfg.SmokeCutoff) {
		return nil
	}
	refID := strconv.FormatInt(j.ID, 10)

	// A classifier fit on the embeddings of a done run or batch is a CPU job. Without a source it is a GPU recipe.
	if j.Recipe == "classifier-fit" && store.EmbeddingSourceOf(j.Hyperparams) != (store.EmbeddingSource{}) {
		if j.State == "queued" {
			specBytes, err := m.store.CPUFitSpec(ctx, j.ID)
			if errors.Is(err, store.ErrConflict) || errors.Is(err, store.ErrNotFound) {
				return m.failQueued(ctx, j.ID, err)
			}
			if err != nil {
				return err
			}
			_, _, err = m.store.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{
				Kind: "cpu_fit", Lane: "bulk", RefType: "training_job", RefID: refID, Spec: specBytes,
			})
			if err != nil {
				return err
			}
			_, err = m.store.Pool().Exec(ctx, `UPDATE training_jobs SET state = 'running', started_at = COALESCE(started_at, now()) WHERE id = $1`, j.ID)
			return err
		}
		return nil
	}

	// GPU training recipes first run a build_request CPU Job to stage training/<job>/inputs/<sid>.h5ad.
	if j.State == "queued" && j.InputsPreparedAt == nil && len(j.SampleIDs) > 0 {
		err := m.store.EnqueueTrainingInputs(ctx, j.ID, j.SampleIDs)
		if errors.Is(err, store.ErrNotFound) {
			return m.failQueued(ctx, j.ID, err)
		}
		if errors.Is(err, store.ErrConflict) { // the job of an earlier poll is active
			return nil
		}
		return err
	}

	if m.upstream == nil {
		return nil
	}

	// Inputs prepared (or LMDB dataset): dispatch Scavenger on spoke.
	if j.ScavengerName == "" {
		name, err := m.upstream.CreateScavenger(ctx, map[string]any{
			"training_job_id": j.ID,
			"name":            j.Name,
			"recipe":          j.Recipe,
			"base_model":      j.BaseModel,
			"base_image":      j.BaseImage,
		})
		if err != nil {
			return err
		}
		_, err = m.store.Pool().Exec(ctx, `
			UPDATE training_jobs SET state = 'running', scavenger_name = $2, started_at = COALESCE(started_at, now())
			WHERE id = $1`, j.ID, name)
		return err
	}

	// Poll existing Scavenger and recover if missing/preempted.
	phase, err := m.upstream.GetScavengerStatus(ctx, j.ScavengerName)
	if err != nil {
		return err
	}
	switch phase {
	case "Succeeded":
		_, err = m.store.Pool().Exec(ctx, `UPDATE training_jobs SET state = 'done', finished_at = now() WHERE id = $1`, j.ID)
		return err
	case "Failed":
		_, err = m.store.Pool().Exec(ctx, `UPDATE training_jobs SET state = 'failed', error = 'scavenger failed', finished_at = now() WHERE id = $1`, j.ID)
		return err
	case "Preempted", "missing":
		newName, err := m.upstream.CreateScavenger(ctx, map[string]any{
			"training_job_id": j.ID,
			"name":            j.Name,
			"recipe":          j.Recipe,
			"base_model":      j.BaseModel,
			"base_image":      j.BaseImage,
			"resume":          true,
		})
		if err != nil {
			return err
		}
		_, err = m.store.Pool().Exec(ctx, `
			UPDATE training_jobs
			SET state = 'running', scavenger_name = $2, preemptions = preemptions + 1, recoveries = recoveries + 1
			WHERE id = $1`, j.ID, newName)
		return err
	}
	return nil
}
