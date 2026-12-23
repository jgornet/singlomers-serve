package queue

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"sync"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

type Config struct {
	PollInterval   time.Duration
	LeaseTTL       time.Duration
	CancelPoll     time.Duration
	MaxGPUAttempts int
	SmokeCutoff    *time.Time
}

type RunQueue struct {
	cfg      Config
	store    *store.Store
	obj      *storage.ObjectStore
	upstream *upstream.Client
	wakeCh   chan struct{}
	mu       sync.Mutex
	active   map[string]bool // model -> active GPU call
}

func New(cfg Config, st *store.Store, obj *storage.ObjectStore, up *upstream.Client) *RunQueue {
	if cfg.PollInterval <= 0 {
		cfg.PollInterval = 500 * time.Millisecond
	}
	if cfg.LeaseTTL <= 0 {
		cfg.LeaseTTL = 15 * time.Second
	}
	if cfg.CancelPoll <= 0 {
		cfg.CancelPoll = 500 * time.Millisecond
	}
	if cfg.MaxGPUAttempts <= 0 {
		cfg.MaxGPUAttempts = 2
	}
	return &RunQueue{
		cfg:      cfg,
		store:    st,
		obj:      obj,
		upstream: up,
		wakeCh:   make(chan struct{}, 1),
		active:   make(map[string]bool),
	}
}

func (q *RunQueue) Wake() {
	select {
	case q.wakeCh <- struct{}{}:
	default:
	}
}

// BuildQueryArgs builds Switchyard query parameters strictly from runs.input for
// gene_key, coordinates_key, and sample_key (ignoring legacy pre-cutover arguments.gene_key="index").
func BuildQueryArgs(run store.Run) url.Values {
	out := url.Values{}
	for k, v := range run.Arguments {
		if k == "gene_key" || k == "coordinates_key" || k == "sample_key" {
			continue
		}
		if v != nil {
			out.Set(k, fmt.Sprint(v))
		}
	}
	if gk := run.InputString("gene_key"); gk != "" {
		out.Set("gene_key", gk)
	}
	if ck := run.InputString("coordinates_key"); ck != "" {
		out.Set("coordinates_key", ck)
	}
	if sk := run.InputString("sample_key"); sk != "" {
		out.Set("sample_key", sk)
	}
	return out
}

func (q *RunQueue) Run(ctx context.Context) {
	var wg sync.WaitGroup
	defer wg.Wait()

	ticker := time.NewTicker(q.cfg.PollInterval)
	defer ticker.Stop()

	for {
		q.step(ctx, &wg)
		select {
		case <-ctx.Done():
			return
		case <-q.wakeCh:
		case <-ticker.C:
		}
	}
}

func (q *RunQueue) step(ctx context.Context, wg *sync.WaitGroup) {
	if ctx.Err() != nil {
		return
	}
	_, _ = q.store.RecoverExpiredRunLeases(ctx, q.cfg.MaxGPUAttempts, q.cfg.SmokeCutoff)

	rows, err := q.store.Pool().Query(ctx, `
		SELECT DISTINCT model FROM runs
		WHERE state = 'queued' AND cancel_requested = FALSE
		  AND ($1::timestamptz IS NULL OR created_at >= $1)`, q.cfg.SmokeCutoff)
	if err != nil {
		return
	}
	var models []string
	for rows.Next() {
		var m string
		if err := rows.Scan(&m); err == nil {
			models = append(models, m)
		}
	}
	rows.Close()

	for _, model := range models {
		q.mu.Lock()
		busy := q.active[model]
		if !busy {
			q.active[model] = true
		}
		q.mu.Unlock()
		if busy {
			continue
		}
		run, err := q.store.ClaimNextRun(ctx, model, q.cfg.LeaseTTL, q.cfg.SmokeCutoff)
		if err != nil || run == nil {
			q.mu.Lock()
			delete(q.active, model)
			q.mu.Unlock()
			continue
		}
		wg.Add(1)
		go func(r store.Run) {
			defer wg.Done()
			defer func() {
				q.mu.Lock()
				delete(q.active, r.Model)
				q.mu.Unlock()
				q.Wake()
			}()
			q.dispatchOne(ctx, r)
		}(*run)
	}
}

func (q *RunQueue) isCancelRequested(runID int64) bool {
	var cancelled bool
	_ = q.store.Pool().QueryRow(context.Background(), `SELECT cancel_requested FROM runs WHERE id = $1`, runID).Scan(&cancelled)
	return cancelled
}

func (q *RunQueue) dispatchOne(leaderCtx context.Context, run store.Run) {
	callCtx, cancelCall := context.WithCancel(leaderCtx)
	defer cancelCall()

	// Renew lease and poll cancel_requested concurrently while GPU POST is active.
	go func() {
		renew := time.NewTicker(q.cfg.LeaseTTL / 3)
		cancelCheck := time.NewTicker(q.cfg.CancelPoll)
		defer renew.Stop()
		defer cancelCheck.Stop()
		for {
			select {
			case <-callCtx.Done():
				return
			case <-renew.C:
				_, _ = q.store.RenewRunLease(callCtx, run.ID, run.DispatchEpoch, q.cfg.LeaseTTL)
			case <-cancelCheck.C:
				if q.isCancelRequested(run.ID) {
					cancelCall()
					return
				}
			}
		}
	}()

	var sampleGen string
	_ = q.store.Pool().QueryRow(callCtx, `SELECT artifact_generation FROM samples WHERE id = $1`, run.SampleID).Scan(&sampleGen)
	var body []byte
	if q.obj != nil && sampleGen != "" {
		if man, err := q.obj.ReadSampleManifest(callCtx, sampleGen); err == nil && man.RequestKey != "" {
			body, _ = q.obj.GetBytes(callCtx, q.obj.GCSBucket(), man.RequestKey)
		}
	}

	outKey := fmt.Sprintf("runs/%d/e%d/output.h5ad", run.ID, run.DispatchEpoch)
	var output bytes.Buffer
	res, err := q.upstream.CallGPU(callCtx, upstream.GPURequest{
		Model: run.Model, Task: run.Task, Query: BuildQueryArgs(run),
		Body: bytes.NewReader(body), ContentLength: int64(len(body)), ContentType: "application/x-hdf5",
	}, &output)
	if err != nil {
		if q.isCancelRequested(run.ID) {
			_, _ = q.store.Pool().Exec(context.Background(), `
				UPDATE runs SET state = 'cancelled', lease_until = NULL, finished_at = now()
				WHERE id = $1 AND dispatch_epoch = $2`, run.ID, run.DispatchEpoch)
			return
		}
		if leaderCtx.Err() != nil {
			// Planned leader SIGTERM handover: requeue via epoch CAS without burning an attempt.
			_, _ = q.store.RequeueRunPlannedCAS(context.Background(), run.ID, run.DispatchEpoch, 0)
			return
		}
		retryable := res.StatusCode == 0 || res.StatusCode >= 500 || res.StatusCode == 429
		_, _ = q.store.FailOrRetryRunCAS(context.Background(), run.ID, run.DispatchEpoch, res.StatusCode, err.Error(), retryable, q.cfg.MaxGPUAttempts)
		return
	}

	if q.obj != nil && output.Len() > 0 {
		if err := q.obj.PutBytes(callCtx, q.obj.WasabiBucket(), outKey, output.Bytes(), "application/x-hdf5"); err != nil {
			_, _ = q.store.FailOrRetryRunCAS(context.Background(), run.ID, run.DispatchEpoch, 502, "failed writing output to Wasabi: "+err.Error(), true, q.cfg.MaxGPUAttempts)
			return
		}
	}
	deriveSpec, _ := json.Marshal(map[string]any{
		"run_id":     run.ID,
		"sample_id":  run.SampleID,
		"output_key": outKey,
		"task":       run.Task,
		"model":      run.Model,
		"allowed_reads": []store.AllowedRead{
			{Bucket: q.wasabiBucket(), Key: outKey},
			{Bucket: q.wasabiBucket(), Key: "samples/" + run.SampleID + "/sample.h5ad"},
		},
	})
	_, _, _ = q.store.CompleteGPURunAndEnqueueDeriveCAS(
		context.Background(), run.ID, run.DispatchEpoch, outKey, res.OutputBytes, res.Cells, res.Elapsed.Seconds(), deriveSpec,
	)
}

func (q *RunQueue) wasabiBucket() string {
	if q.obj == nil {
		return "singlomers-gke"
	}
	return q.obj.WasabiBucket()
}
