package jobs

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

const (
	MaxStockoutRequeues = 6
	batchSweepInterval  = 15 * time.Second
	batchSweepLimit     = 50
)

type ControllerConfig struct {
	LaneCaps     store.LaneCaps
	PollInterval time.Duration
	SignBaseURL  string
	SmokeCutoff  *time.Time
	NowFunc      func() time.Time
}

type JobController struct {
	cfg    ControllerConfig
	store  *store.Store
	obj    *storage.ObjectStore
	disp   JobDispatcher
	wakeCh chan struct{}
}

func NewController(cfg ControllerConfig, st *store.Store, obj *storage.ObjectStore, disp JobDispatcher) *JobController {
	if cfg.LaneCaps.Interactive <= 0 {
		cfg.LaneCaps.Interactive = 2
	}
	if cfg.LaneCaps.Run <= 0 {
		cfg.LaneCaps.Run = 2
	}
	if cfg.LaneCaps.Bulk <= 0 {
		cfg.LaneCaps.Bulk = 2
	}
	if cfg.PollInterval <= 0 {
		cfg.PollInterval = time.Second
	}
	if cfg.NowFunc == nil {
		cfg.NowFunc = func() time.Time { return time.Now().UTC() }
	}
	return &JobController{
		cfg:    cfg,
		store:  st,
		obj:    obj,
		disp:   disp,
		wakeCh: make(chan struct{}, 1),
	}
}

func (c *JobController) Wake() {
	select {
	case c.wakeCh <- struct{}{}:
	default:
	}
}

func (c *JobController) Run(ctx context.Context) error {
	go func() {
		_ = c.disp.Watch(ctx, func(ev JobEvent) {
			c.Wake()
		})
	}()
	ticker := time.NewTicker(c.cfg.PollInterval)
	defer ticker.Stop()
	var swept time.Time
	for {
		if time.Since(swept) >= batchSweepInterval {
			swept = time.Now()
			if _, err := c.store.FinishReadyBatches(ctx, batchSweepLimit, c.cfg.SmokeCutoff); err != nil && ctx.Err() == nil {
				slog.Error("batch sweep failed", "err", err)
			}
		}
		_ = c.Reconcile(ctx)
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-c.wakeCh:
		case <-ticker.C:
		}
	}
}

func (c *JobController) Reconcile(ctx context.Context) error {
	if err := c.reconcileActive(ctx); err != nil {
		return err
	}
	return c.claimAndLaunch(ctx)
}

func (c *JobController) claimAndLaunch(ctx context.Context) error {
	claimed, err := c.store.ClaimCPUJobs(ctx, c.cfg.LaneCaps, c.cfg.SmokeCutoff)
	if err != nil {
		return err
	}
	for _, cl := range claimed {
		j := cl.Job
		specKey := fmt.Sprintf("cpu-jobs/%s/a%d/spec.json", j.ID.String(), j.Attempt)
		resultKey := fmt.Sprintf("cpu-jobs/%s/a%d/result.json", j.ID.String(), j.Attempt)

		j, err := c.allowInheritedKeys(ctx, j)
		if err != nil {
			slog.Error("cpu_job read authorization failed", "job_id", j.ID, "attempt", j.Attempt, "err", err)
			_ = c.handleCrashOrOOM(ctx, j, "read the pinned generations: "+err.Error())
			continue
		}
		specMap := map[string]any{}
		_ = json.Unmarshal(j.Spec, &specMap)
		specMap["job_id"] = j.ID.String()
		specMap["attempt"] = j.Attempt
		specMap["kind"] = j.Kind
		specMap["gcs_bucket"] = c.obj.GCSBucket()
		specMap["wasabi_bucket"] = c.obj.WasabiBucket()
		specMap["result_bucket"] = c.obj.GCSBucket()
		specMap["result_key"] = resultKey
		rawSpec, _ := json.Marshal(specMap)

		if err := c.obj.PutBytes(ctx, c.obj.GCSBucket(), specKey, rawSpec, "application/json"); err != nil {
			slog.Error("cpu_job spec upload failed", "job_id", j.ID, "attempt", j.Attempt, "err", err)
			_ = c.handleCrashOrOOM(ctx, j, "spec upload failed: "+err.Error())
			continue
		}
		signedSpec, err := c.obj.SignJobKey(ctx, j, c.obj.GCSBucket(), "GET", specKey, 0, "")
		if err != nil {
			slog.Error("cpu_job spec sign failed", "job_id", j.ID, "attempt", j.Attempt, "err", err)
			_ = c.handleCrashOrOOM(ctx, j, "spec sign failed: "+err.Error())
			continue
		}
		if _, err := c.disp.Launch(ctx, j, signedSpec.URL, c.cfg.SignBaseURL, cl.SignToken); err != nil {
			slog.Error("cpu_job launch failed", "job_id", j.ID, "attempt", j.Attempt, "err", err)
			_ = c.handleCrashOrOOM(ctx, j, "launch failed: "+err.Error())
		}
	}
	return nil
}

// allowInheritedKeys adds to the allowed reads of a job the keys that its pinned generations inherit from older ones: a
// recluster keeps umap_1.bin and graph.npz below the prefix of the first derivation. Only keys below gen/ are added, so
// a manifest cannot open a sample or an output. The signer reads the spec of the database, so the row changes too.
func (c *JobController) allowInheritedKeys(ctx context.Context, j store.CPUJob) (store.CPUJob, error) {
	var env store.JobSpecEnvelope
	_ = json.Unmarshal(j.Spec, &env)
	reads := env.AllowedReads
	for _, gen := range env.PinnedGenerations {
		keys, err := c.obj.ReadAnyManifestReferencedKeys(ctx, gen)
		if err != nil {
			return j, err
		}
		for _, key := range keys {
			if strings.HasPrefix(key, "gen/") && !strings.HasPrefix(key, "gen/"+gen+"/") {
				reads = append(reads, store.AllowedRead{Bucket: c.obj.GCSBucket(), Key: key})
			}
		}
	}
	if len(reads) == len(env.AllowedReads) {
		return j, nil
	}
	spec := map[string]json.RawMessage{}
	if err := json.Unmarshal(j.Spec, &spec); err != nil {
		return j, err
	}
	slices.SortFunc(reads, func(a, b store.AllowedRead) int {
		return cmp.Or(cmp.Compare(a.Bucket, b.Bucket), cmp.Compare(a.Key, b.Key))
	})
	spec["allowed_reads"], _ = json.Marshal(slices.Compact(reads)) // a second attempt adds the same keys again
	raw, err := json.Marshal(spec)
	if err != nil {
		return j, err
	}
	j.Spec = raw
	return j, c.store.SetJobSpec(ctx, j, raw)
}

func (c *JobController) listActiveJobs(ctx context.Context) ([]store.CPUJob, error) {
	rows, err := c.store.Pool().Query(ctx, `
		SELECT id, kind, lane, ref_type, ref_id, dedupe_key, state, cancel_requested,
		       COALESCE(k8s_job_name, ''), COALESCE(sign_token_hash, ''), attempt, stockout_requeues,
		       spec, result, http_code, COALESCE(error, ''), peak_rss_bytes,
		       created_at, launched_at, container_started_at, finished_at
		FROM cpu_jobs
		WHERE state IN ('launching', 'running')
		  AND ($1::timestamptz IS NULL OR created_at >= $1)`, c.cfg.SmokeCutoff)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []store.CPUJob
	for rows.Next() {
		var j store.CPUJob
		if err := rows.Scan(
			&j.ID, &j.Kind, &j.Lane, &j.RefType, &j.RefID, &j.DedupeKey, &j.State, &j.CancelRequested,
			&j.K8sJobName, &j.SignTokenHash, &j.Attempt, &j.StockoutRequeues,
			&j.Spec, &j.Result, &j.HTTPCode, &j.Error, &j.PeakRSSBytes,
			&j.CreatedAt, &j.LaunchedAt, &j.ContainerStartedAt, &j.FinishedAt,
		); err != nil {
			return nil, err
		}
		out = append(out, j)
	}
	return out, rows.Err()
}

func (c *JobController) reconcileActive(ctx context.Context) error {
	now := c.cfg.NowFunc()
	active, err := c.listActiveJobs(ctx)
	if err != nil {
		return err
	}
	for _, j := range active {
		if j.CancelRequested {
			_ = c.disp.Cancel(ctx, j.K8sJobName)
			_, _ = c.store.Pool().Exec(ctx, `
				UPDATE cpu_jobs SET state = 'cancelled', finished_at = now()
				WHERE id = $1 AND state IN ('launching', 'running') AND attempt = $2`, j.ID, j.Attempt)
			continue
		}

		// Container-start deadline enforcement (0 retries).
		if j.ContainerStartedAt != nil && now.Sub(*j.ContainerStartedAt) > PolicyFor(j.Kind).Deadline {
			_ = c.disp.Cancel(ctx, j.K8sJobName)
			_ = c.failNoRetry(ctx, j, "job exceeded runtime deadline")
			continue
		}

		launchedAt := j.CreatedAt
		if j.LaunchedAt != nil {
			launchedAt = *j.LaunchedAt
		}
		insp, err := c.disp.Inspect(ctx, j.K8sJobName, launchedAt, now)
		if err != nil {
			continue
		}

		if !insp.Exists {
			// TTL-deleted Job recovery: check GCS for a<n>/result.json before treating as orphaned crash.
			resKey := fmt.Sprintf("cpu-jobs/%s/a%d/result.json", j.ID.String(), j.Attempt)
			res, found, err := c.obj.ReadJobResultIfExists(ctx, resKey)
			if err == nil && found {
				_ = c.applyResult(ctx, j, res)
				continue
			}
			_ = c.handleCrashOrOOM(ctx, j, "kubernetes job disappeared without result.json")
			continue
		}

		if insp.Succeeded {
			_ = c.handleCompletion(ctx, j)
			continue
		}
		if insp.Failed {
			_ = c.handleCrashOrOOM(ctx, j, insp.FailReason)
			continue
		}
		if insp.ContainerStarted != nil && j.State == "launching" {
			_, _ = c.store.Pool().Exec(ctx, `
				UPDATE cpu_jobs SET state = 'running', container_started_at = $3
				WHERE id = $1 AND state = 'launching' AND attempt = $2`, j.ID, j.Attempt, *insp.ContainerStarted)
			continue
		}
		if j.State == "launching" && insp.ContainerStarted == nil {
			switch insp.PendingAction {
			case PendingFailPermanent:
				_ = c.disp.Cancel(ctx, j.K8sJobName)
				_ = c.failNoRetry(ctx, j, insp.PendingReason)
			case PendingStockoutRequeue:
				_ = c.disp.Cancel(ctx, j.K8sJobName)
				if j.StockoutRequeues >= MaxStockoutRequeues {
					_ = c.failNoRetry(ctx, j, "cluster capacity exhausted after max stockout requeues")
				} else {
					// Return to queued WITHOUT incrementing attempt (decrementing the claimed attempt back).
					_, _ = c.store.Pool().Exec(ctx, `
						UPDATE cpu_jobs
						SET state = 'queued', attempt = GREATEST(attempt - 1, 0),
						    stockout_requeues = stockout_requeues + 1, k8s_job_name = NULL, launched_at = NULL
						WHERE id = $1 AND state = 'launching' AND attempt = $2`, j.ID, j.Attempt)
				}
			}
		}
	}
	return nil
}

func (c *JobController) handleCompletion(ctx context.Context, j store.CPUJob) error {
	resKey := fmt.Sprintf("cpu-jobs/%s/a%d/result.json", j.ID.String(), j.Attempt)
	res, found, err := c.obj.ReadJobResultIfExists(ctx, resKey)
	if err != nil {
		return err
	}
	if !found {
		return c.handleCrashOrOOM(ctx, j, "worker exited 0 without writing result.json")
	}
	return c.applyResult(ctx, j, res)
}

func (c *JobController) applyResult(ctx context.Context, j store.CPUJob, res store.JobResultFile) error {
	if res.Status == "ok" {
		for _, p := range res.Promotions {
			if err := c.obj.PromoteObject(ctx, p.Bucket, p.StagingKey, p.TargetKey, p.Bytes); err != nil {
				return err
			}
		}
	}
	stored := res
	if j.Kind == "ingest" || j.Kind == "preprocess" { // the samples row has the summary with its 20,000 points
		var payload map[string]json.RawMessage
		if json.Unmarshal(res.Result, &payload) == nil {
			delete(payload, "summary")
			stored.Result, _ = json.Marshal(payload)
		}
	}
	_, err := c.store.ApplyJobResultCAS(ctx, j.ID, j.Attempt, stored, c.domainUpdater(ctx, j, res))
	return err
}

func (c *JobController) handleCrashOrOOM(ctx context.Context, j store.CPUJob, reason string) error {
	pol := PolicyFor(j.Kind)
	if j.Attempt < pol.MaxCrashAttempt {
		_, err := c.store.Pool().Exec(ctx, `
			UPDATE cpu_jobs
			SET state = 'queued', k8s_job_name = NULL, launched_at = NULL, container_started_at = NULL, error = $3
			WHERE id = $1 AND state IN ('launching', 'running') AND attempt = $2 AND cancel_requested = FALSE`,
			j.ID, j.Attempt, reason)
		return err
	}
	return c.failNoRetry(ctx, j, reason)
}

func (c *JobController) failNoRetry(ctx context.Context, j store.CPUJob, reason string) error {
	res := store.JobResultFile{
		JobID: j.ID.String(), Attempt: j.Attempt, Status: "error", HTTPCode: 500, Retryable: false, Error: reason,
	}
	// Do not pass 500 into http_code CHECK constraint (only 200,400,413,422,507); leave http_code 0 (NULL).
	res.HTTPCode = 0
	_, err := c.store.ApplyJobResultCAS(ctx, j.ID, j.Attempt, res, c.domainUpdater(ctx, j, res))
	return err
}

func (c *JobController) domainUpdater(ctx context.Context, j store.CPUJob, res store.JobResultFile) func(tx pgx.Tx) error {
	pol := PolicyFor(j.Kind)
	return func(tx pgx.Tx) error {
		if res.Status != "ok" {
			if !pol.OwnsDomainState {
				// recluster, annotated, etc. never corrupt a 'done' run/batch!
				return nil
			}
			switch j.Kind {
			case "derive_run":
				id, _ := strconv.ParseInt(j.RefID, 10, 64)
				if _, err := tx.Exec(ctx, `
					UPDATE runs SET state = 'failed', derive_attempts = $2, error = $3, finished_at = now()
					WHERE id = $1 AND state = 'deriving'`, id, j.Attempt, res.Error); err != nil {
					return err
				}
				return c.store.AdvanceBatchOfRunTx(ctx, tx, id)
			case "derive_batch":
				id, _ := strconv.ParseInt(j.RefID, 10, 64)
				_, err := tx.Exec(ctx, `UPDATE batches SET state = 'failed', derive_attempts = $2, error = $3, finished_at = now() WHERE id = $1 AND state = 'deriving'`, id, j.Attempt, res.Error)
				return err
			case "cpu_fit", "build_request":
				id, _ := strconv.ParseInt(j.RefID, 10, 64)
				_, err := tx.Exec(ctx, `UPDATE training_jobs SET state = 'failed', error = $2, finished_at = now() WHERE id = $1`, id, res.Error)
				return err
			}
			return nil
		}

		var payload map[string]any
		_ = json.Unmarshal(res.Result, &payload)
		gen, _ := payload["artifact_generation"].(string)
		var storageBytes int64
		if sb, ok := payload["storage_bytes"].(float64); ok {
			storageBytes = int64(sb)
		}
		var deriveSeconds *float64 // the worker measures it, so it has no Pod start in it
		if v, ok := payload["derive_seconds"].(float64); ok {
			deriveSeconds = &v
		}

		switch j.Kind {
		case "ingest", "preprocess":
			return publishSampleTx(ctx, tx, j, payload, gen, storageBytes)
		case "derive_run":
			id, _ := strconv.ParseInt(j.RefID, 10, 64)
			if _, err := tx.Exec(ctx, `
				UPDATE runs SET state = 'done', artifact_generation = $2, storage_bytes = $3, finished_at = now(), error = NULL,
				    derive_seconds = $4
				WHERE id = $1 AND state = 'deriving'`, id, gen, storageBytes, deriveSeconds); err != nil {
				return err
			}
			return c.store.AdvanceBatchOfRunTx(ctx, tx, id)
		case "recluster":
			id, _ := strconv.ParseInt(j.RefID, 10, 64)
			_, err := tx.Exec(ctx, `
				UPDATE runs SET artifact_generation = $2, storage_bytes = storage_bytes + $3
				WHERE id = $1 AND state = 'done'`, id, gen, storageBytes)
			return err
		case "derive_batch":
			id, _ := strconv.ParseInt(j.RefID, 10, 64)
			_, err := tx.Exec(ctx, `
				UPDATE batches SET state = 'done', artifact_generation = $2, storage_bytes = $3, finished_at = now(), error = NULL,
				    derive_seconds = $4
				WHERE id = $1 AND state = 'deriving'`, id, gen, storageBytes, deriveSeconds)
			return err
		case "batch_recluster":
			id, _ := strconv.ParseInt(j.RefID, 10, 64)
			_, err := tx.Exec(ctx, `
				UPDATE batches SET artifact_generation = $2, storage_bytes = storage_bytes + $3
				WHERE id = $1 AND state = 'done'`, id, gen, storageBytes)
			return err
		case "annotated", "batch_annotated":
			if j.DedupeKey != nil && *j.DedupeKey != "" {
				objKey, _ := payload["download_object_key"].(string)
				_, err := tx.Exec(ctx, `
					INSERT INTO annotated_exports (dedupe_key, ref_type, ref_id, artifact_generation, object_key, storage_bytes)
					VALUES ($1, $2, $3, $4, $5, $6)
					ON CONFLICT (dedupe_key) DO UPDATE SET object_key = EXCLUDED.object_key, artifact_generation = EXCLUDED.artifact_generation`,
					*j.DedupeKey, j.RefType, j.RefID, gen, objKey, storageBytes)
				return err
			}
		case "build_request":
			id, _ := strconv.ParseInt(j.RefID, 10, 64)
			_, err := tx.Exec(ctx, `UPDATE training_jobs SET inputs_prepared_at = now() WHERE id = $1`, id)
			return err
		case "cpu_fit":
			id, _ := strconv.ParseInt(j.RefID, 10, 64)
			return c.finishCPUFit(ctx, tx, id, payload)
		case "validate_skops":
			var spec struct {
				Name      string `json:"name"`
				BaseModel string `json:"base_model"`
			}
			_ = json.Unmarshal(j.Spec, &spec)
			id, _ := payload["classifier_id"].(string)
			return upsertClassifier(ctx, tx, payload, classifierRow{
				Name: cmp.Or(spec.Name, id), Source: "upload", BaseModel: spec.BaseModel,
				URI: fmt.Sprintf("s3://%s/classifiers/%s/classifier.skops", c.obj.WasabiBucket(), id),
			})
		}
		return nil
	}
}

// finishCPUFit registers the classifier of a fit, and stores its model and its metrics on the training job.
func (c *JobController) finishCPUFit(ctx context.Context, tx pgx.Tx, id int64, payload map[string]any) error {
	uri := fmt.Sprintf("s3://%s/training/%d/classifier/classifier.skops", c.obj.WasabiBucket(), id)
	metrics, _ := json.Marshal(payload["metrics"])
	row := classifierRow{Source: "job", JobID: &id, URI: uri}
	err := tx.QueryRow(ctx, `
		UPDATE training_jobs SET state = 'done', finished_at = now(), error = NULL, model_uri = $2, model_sha256 = $3, metrics = $4
		WHERE id = $1 AND state IN ('queued', 'running') RETURNING name, base_model`, id, uri, payload["sha256"], metrics).
		Scan(&row.Name, &row.BaseModel)
	if errors.Is(err, pgx.ErrNoRows) { // the user cancelled the training job
		return nil
	}
	if err != nil {
		return err
	}
	return upsertClassifier(ctx, tx, payload, row)
}

type classifierRow struct {
	Name, Source, BaseModel, URI string
	JobID                        *int64
}

// upsertClassifier writes the classifiers row of a verified .skops file, so that a classification run can use it.
func upsertClassifier(ctx context.Context, tx pgx.Tx, payload map[string]any, row classifierRow) error {
	classes, _ := json.Marshal(payload["classes"])
	_, err := tx.Exec(ctx, `
		INSERT INTO classifiers (id, name, source, job_id, base_model, hidden_size, classes, s3_uri, sha256)
		VALUES ($1, $2, $3, $4, NULLIF($5, ''), $6, $7, $8, $9)
		ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, source = EXCLUDED.source, job_id = EXCLUDED.job_id,
			base_model = EXCLUDED.base_model, hidden_size = EXCLUDED.hidden_size, classes = EXCLUDED.classes,
			s3_uri = EXCLUDED.s3_uri, sha256 = EXCLUDED.sha256`,
		payload["classifier_id"], row.Name, row.Source, row.JobID, row.BaseModel, int(numberField(payload, "hidden_size")),
		classes, row.URI, payload["sha256"])
	return err
}

func numberField(m map[string]any, key string) float64 {
	if v, ok := m[key].(float64); ok {
		return v
	}
	return 0
}

// publishSampleTx writes the row of a completed upload or of Preprocess & QC. A sample ID is the hash of the content, so
// a row that exists keeps its name, its source and its lineage. It gets the new generation of the same content.
func publishSampleTx(ctx context.Context, tx pgx.Tx, j store.CPUJob, payload map[string]any, gen string, storageBytes int64) error {
	sid, _ := payload["sample_id"].(string)
	if sid == "" {
		return nil
	}
	name, _ := payload["name"].(string)
	source, _ := payload["source"].(string)
	var parentID *string
	if name == "" { // a worker of an older release
		var spec struct {
			Name string `json:"name"`
		}
		_ = json.Unmarshal(j.Spec, &spec)
		name = cmp.Or(spec.Name, sid+".h5ad")
	}
	if j.Kind == "preprocess" {
		source, parentID = cmp.Or(source, "preprocessed"), &j.RefID
		var err error
		if name, err = freeSampleNameTx(ctx, tx, name, sid); err != nil {
			return err
		}
	}
	// The summary of samples.summarize(): obs, coordinates, checks. The preview has its own column.
	summary, ok := payload["summary"].(map[string]any)
	if !ok { // a worker of an older release
		summary = payload
	}
	preview := summary["preview"]
	delete(summary, "preview")
	bytes := int64(numberField(payload, "bytes"))
	_, err := tx.Exec(ctx, `
		INSERT INTO samples (id, name, source, conversion, bytes, cells, genes, summary, artifact_generation, storage_bytes,
		                     preview, parent_sample_id, preprocessing)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, (SELECT id FROM samples WHERE id = $12), $13)
		ON CONFLICT (id) DO UPDATE SET
			cells = EXCLUDED.cells,
			genes = EXCLUDED.genes,
			summary = EXCLUDED.summary,
			preview = EXCLUDED.preview,
			artifact_generation = EXCLUDED.artifact_generation,
			storage_bytes = EXCLUDED.storage_bytes`,
		sid, name, cmp.Or(source, "h5ad"), jsonText(payload["conversion"]), cmp.Or(bytes, storageBytes),
		int(numberField(payload, "cells")), int(numberField(payload, "genes")), jsonText(summary), gen, storageBytes,
		jsonText(preview), parentID, jsonText(payload["preprocessing"]))
	return err
}

// freeSampleNameTx gives name, or `name (#k)` with the smallest k >= 2 that no other sample uses, as
// unique_display_name() of samples.py. The lock stops 2 jobs from taking 1 name.
func freeSampleNameTx(ctx context.Context, tx pgx.Tx, name, sampleID string) (string, error) {
	if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtext('samples.name'))`); err != nil {
		return "", err
	}
	candidate := name
	for k := 2; ; k++ {
		var used bool
		if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM samples WHERE name = $1 AND id <> $2)`, candidate, sampleID).Scan(&used); err != nil {
			return "", err
		}
		if !used {
			return candidate, nil
		}
		candidate = fmt.Sprintf("%s (#%d)", name, k)
	}
}

// jsonText is the JSON text of a value, and NULL for nil.
func jsonText(v any) *string {
	if v == nil {
		return nil
	}
	raw, err := json.Marshal(v)
	if err != nil {
		return nil
	}
	text := string(raw)
	return &text
}
