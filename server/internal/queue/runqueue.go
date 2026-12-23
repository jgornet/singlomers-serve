package queue

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math/rand/v2"
	"net/http"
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
	GPUWakeBudget  time.Duration // the most wake time of a run: the capacity holds of Switchyard and the delays
	ComputeGrace   time.Duration // the time that a GPU call has after the rest of the wake budget
	SmokeCutoff    *time.Time
}

const (
	maxGPUCall       = time.Hour
	maxCapacityHold  = 720 * time.Second // the wakeTimeout of the Switchyard Policy
	minWakeDelay     = time.Second
	maxWakeDelay     = time.Minute
	defaultWakeDelay = 15 * time.Second
)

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
	if cfg.GPUWakeBudget <= 0 {
		cfg.GPUWakeBudget = 30 * time.Minute
	}
	if cfg.ComputeGrace <= 0 {
		cfg.ComputeGrace = 10 * time.Minute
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

// wakeDelay tells if an error is a wait for GPU capacity, and how long to wait before the next call.
func wakeDelay(err error) (time.Duration, bool) {
	var up *upstream.UpstreamError
	if !errors.As(err, &up) || (up.StatusCode != http.StatusServiceUnavailable && up.StatusCode != http.StatusTooManyRequests) {
		return 0, false
	}
	if up.RetryAfter > 0 {
		return min(max(up.RetryAfter, minWakeDelay), maxWakeDelay), true
	}
	if up.Code == "capacity_unavailable" {
		return defaultWakeDelay + rand.N(6*time.Second) - 3*time.Second, true // 12 s to 18 s
	}
	return 0, false
}

// failure is the status of an error in runs.status, and if a new attempt can repair it. A status of 0 is a fault with
// no answer, and 502 is an answer that breaks the contract.
func failure(res upstream.GPUCallResult, err error) (int, bool) {
	var up *upstream.UpstreamError
	if errors.As(err, &up) {
		return up.StatusCode, up.StatusCode >= 500 || up.StatusCode == http.StatusTooManyRequests
	}
	if res.StatusCode != 0 {
		return http.StatusBadGateway, true
	}
	return 0, true
}

// holdRun renews the lease and polls cancel_requested while a run is running or waiting. It cancels the call when the
// person cancels the run, or when the lease is gone.
func (q *RunQueue) holdRun(callCtx context.Context, cancelCall context.CancelFunc, run store.Run) {
	renew := time.NewTicker(q.cfg.LeaseTTL / 3)
	cancelCheck := time.NewTicker(q.cfg.CancelPoll)
	defer renew.Stop()
	defer cancelCheck.Stop()
	for {
		select {
		case <-callCtx.Done():
			return
		case <-renew.C:
			if held, err := q.store.RenewRunLease(callCtx, run.ID, run.DispatchEpoch, q.cfg.LeaseTTL); err == nil && !held {
				cancelCall()
				return
			}
		case <-cancelCheck.C:
			if q.isCancelRequested(run.ID) {
				cancelCall()
				return
			}
		}
	}
}

// stopRun ends the hold of a run whose call context is done: a cancel by a person, or a planned handover of the
// leader. unsaved is the wake time that no other call wrote.
func (q *RunQueue) stopRun(leaderCtx context.Context, run store.Run, unsaved time.Duration) {
	if q.isCancelRequested(run.ID) {
		_, _ = q.store.MarkRunCancelledCAS(context.Background(), run.ID, run.DispatchEpoch)
		return
	}
	if leaderCtx.Err() != nil {
		_, _ = q.store.RequeueRunPlannedCAS(context.Background(), run.ID, run.DispatchEpoch, unsaved.Seconds())
	}
	// Else the lease is gone: another dispatch epoch owns the run.
}

func (q *RunQueue) failRun(run store.Run, status int, message string, retryable bool) {
	_, _ = q.store.FailOrRetryRunCAS(context.Background(), run.ID, run.DispatchEpoch, status, message, retryable, q.cfg.MaxGPUAttempts)
}

func (q *RunQueue) dispatchOne(leaderCtx context.Context, run store.Run) {
	callCtx, cancelCall := context.WithCancel(leaderCtx)
	defer cancelCall()
	go q.holdRun(callCtx, cancelCall, run)

	outKey := fmt.Sprintf("runs/%d/e%d/output.h5ad", run.ID, run.DispatchEpoch)
	res, ok := q.callUntilAwake(leaderCtx, callCtx, run, func(ctx context.Context) (upstream.GPUCallResult, error) {
		return q.postRun(ctx, run, outKey)
	})
	if !ok {
		return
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

// callUntilAwake repeats post while the model has no GPU capacity, up to the wake budget of the run. The run keeps its
// model slot, its lease, its epoch and its attempt. It returns false when it already ended the run in the store.
func (q *RunQueue) callUntilAwake(
	leaderCtx, callCtx context.Context, run store.Run, post func(context.Context) (upstream.GPUCallResult, error),
) (upstream.GPUCallResult, bool) {
	waited := time.Duration(run.WaitSeconds * float64(time.Second)) // the wake time of the leaders before this one
	for {
		remaining := max(q.cfg.GPUWakeBudget-waited, 0)
		limit := min(maxGPUCall, remaining+q.cfg.ComputeGrace)
		postCtx, cancelPost := context.WithTimeout(callCtx, limit)
		start := time.Now()
		res, err := post(postCtx)
		held := time.Since(start)
		timedOut := errors.Is(postCtx.Err(), context.DeadlineExceeded)
		cancelPost()
		if err == nil {
			return res, true
		}
		if callCtx.Err() != nil {
			q.stopRun(leaderCtx, run, min(held, maxCapacityHold))
			return res, false
		}
		if timedOut && limit < maxGPUCall {
			q.failRun(run, http.StatusServiceUnavailable,
				fmt.Sprintf("the model gave no answer in the wake budget of %s and %s of compute", q.cfg.GPUWakeBudget, q.cfg.ComputeGrace), false)
			return res, false
		}
		delay, wait := wakeDelay(err)
		if !wait {
			status, retryable := failure(res, err)
			q.failRun(run, status, err.Error(), retryable)
			return res, false
		}
		if waited+held+delay > q.cfg.GPUWakeBudget {
			q.failRun(run, res.StatusCode, fmt.Sprintf("the model had no GPU capacity in the wake budget of %s: %s", q.cfg.GPUWakeBudget, err), false)
			return res, false
		}
		if ok, err := q.store.SetRunWaitingCAS(callCtx, run.ID, run.DispatchEpoch, held.Seconds()); err != nil || !ok {
			q.stopRun(leaderCtx, run, held)
			return res, false
		}
		slog.Info("run waits for GPU capacity", "run_id", run.ID, "model", run.Model, "held", held, "delay", delay)
		waited += held + delay
		slept := time.Now()
		timer := time.NewTimer(delay)
		select {
		case <-callCtx.Done():
			timer.Stop()
			q.stopRun(leaderCtx, run, time.Since(slept))
			return res, false
		case <-timer.C:
		}
		if ok, err := q.store.ResumeRunCAS(callCtx, run.ID, run.DispatchEpoch, delay.Seconds()); err != nil || !ok {
			q.stopRun(leaderCtx, run, delay)
			return res, false
		}
	}
}

// postRun is 1 GPU call of a run: it reads the request object, posts it, and writes the output to Wasabi.
func (q *RunQueue) postRun(ctx context.Context, run store.Run, outKey string) (upstream.GPUCallResult, error) {
	var sampleGen string
	_ = q.store.Pool().QueryRow(ctx, `SELECT artifact_generation FROM samples WHERE id = $1`, run.SampleID).Scan(&sampleGen)
	var body []byte
	if q.obj != nil && sampleGen != "" {
		if man, err := q.obj.ReadSampleManifest(ctx, sampleGen); err == nil && man.RequestKey != "" {
			body, _ = q.obj.GetBytes(ctx, q.obj.GCSBucket(), man.RequestKey)
		}
	}
	var output bytes.Buffer
	res, err := q.upstream.CallGPU(ctx, upstream.GPURequest{
		Model: run.Model, Task: run.Task, Query: BuildQueryArgs(run),
		Body: bytes.NewReader(body), ContentLength: int64(len(body)), ContentType: "application/x-hdf5",
	}, &output)
	if err == nil && q.obj != nil && output.Len() > 0 {
		if putErr := q.obj.PutBytes(ctx, q.obj.WasabiBucket(), outKey, output.Bytes(), "application/x-hdf5"); putErr != nil {
			err = fmt.Errorf("failed writing output to Wasabi: %w", putErr)
		}
	}
	return res, err
}

func (q *RunQueue) wasabiBucket() string {
	if q.obj == nil {
		return "singlomers-gke"
	}
	return q.obj.WasabiBucket()
}
