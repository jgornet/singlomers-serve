package queue

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand/v2"
	"net/http"
	"net/url"
	"os"
	"sync"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/sanity"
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
	RetryDelay     time.Duration // the least time before the next attempt after a fault of the model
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
	if cfg.RetryDelay <= 0 {
		cfg.RetryDelay = 15 * time.Second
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
	var plan *planError
	if errors.As(err, &plan) {
		return plan.status, plan.retryable()
	}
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
	delay := q.cfg.RetryDelay + rand.N(q.cfg.RetryDelay/5+1) // 15 s to 18 s: the runs of an outage do not all come back at once
	_, _ = q.store.FailOrRetryRunCAS(context.Background(), run.ID, run.DispatchEpoch, status, message, retryable, q.cfg.MaxGPUAttempts, delay)
}

func (q *RunQueue) dispatchOne(leaderCtx context.Context, run store.Run) {
	callCtx, cancelCall := context.WithCancel(leaderCtx)
	defer cancelCall()
	go q.holdRun(callCtx, cancelCall, run)

	plan, err := q.planRun(callCtx, run)
	if err != nil {
		if callCtx.Err() != nil {
			q.stopRun(leaderCtx, run, 0)
			return
		}
		status, retryable := failure(upstream.GPUCallResult{}, err)
		q.failRun(run, status, err.Error(), retryable)
		return
	}
	res, ok := q.callUntilAwake(leaderCtx, callCtx, run, func(ctx context.Context) (upstream.GPUCallResult, error) {
		return q.postRun(ctx, run, plan)
	})
	if !ok {
		return
	}
	_, moved, err := q.store.CompleteGPURunAndEnqueueDeriveCAS(
		context.Background(), run.ID, run.DispatchEpoch, plan.OutputKey, res.OutputBytes, res.Cells, res.Elapsed.Seconds(),
	)
	if err != nil {
		q.failRun(run, 0, fmt.Sprintf("enqueue the derivation: %v", err), true)
	} else if !moved { // a cancel request came after the answer of the GPU
		q.stopRun(leaderCtx, run, 0)
	}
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

// planRun reads the sample, its manifest, the size of the request object and the classifier, plans the dispatch and
// records it. An object that is missing or not readable is a fault with status 0, so no empty body goes to a GPU.
func (q *RunQueue) planRun(ctx context.Context, run store.Run) (DispatchPlan, error) {
	if q.obj == nil {
		return DispatchPlan{}, &planError{0, "no object store is configured"}
	}
	in := planInput{Run: run, WasabiBucket: q.obj.WasabiBucket()}
	var generation string
	if err := q.store.Pool().QueryRow(ctx, `SELECT cells, artifact_generation FROM samples WHERE id = $1`, run.SampleID).
		Scan(&in.SampleCells, &generation); err != nil {
		return DispatchPlan{}, &planError{0, fmt.Sprintf("read sample %s: %v", run.SampleID, err)}
	}
	if item := sanity.CheckCells(run.Task, in.SampleCells); item.Status == sanity.StatusFail {
		return DispatchPlan{}, &planError{http.StatusBadRequest, item.Message}
	}
	if generation == "" {
		return DispatchPlan{}, &planError{0, fmt.Sprintf("sample %s has no artifact generation", run.SampleID)}
	}
	man, err := q.obj.ReadSampleManifest(ctx, generation)
	if err != nil {
		return DispatchPlan{}, &planError{0, fmt.Sprintf("read the manifest of sample %s: %v", run.SampleID, err)}
	}
	if man.RequestKey == "" {
		return DispatchPlan{}, &planError{0, fmt.Sprintf("the manifest of sample %s has no request object", run.SampleID)}
	}
	request, err := q.obj.StatObject(ctx, q.obj.GCSBucket(), man.RequestKey)
	if err != nil {
		return DispatchPlan{}, &planError{0, fmt.Sprintf("read the request object of sample %s: %v", run.SampleID, err)}
	}
	in.RequestKey, in.RequestBytes = man.RequestKey, request.Size
	if sanity.RequestForm(run.Task, request.Size) == formURI {
		sample, err := q.obj.StatObject(ctx, q.obj.WasabiBucket(), store.SampleObjectKey(run.SampleID))
		if err != nil {
			return DispatchPlan{}, &planError{0, fmt.Sprintf("read the file of sample %s: %v", run.SampleID, err)}
		}
		in.SampleBytes = sample.Size
	}
	if run.ClassifierID != nil && *run.ClassifierID != "" {
		in.Classifier = &classifierFile{}
		if err := q.store.Pool().QueryRow(ctx, `SELECT s3_uri, sha256 FROM classifiers WHERE id = $1`, *run.ClassifierID).
			Scan(&in.Classifier.S3URI, &in.Classifier.SHA256); err != nil {
			return DispatchPlan{}, &planError{0, fmt.Sprintf("read classifier %s: %v", *run.ClassifierID, err)}
		}
	}
	plan, err := planDispatch(in)
	if err != nil {
		return DispatchPlan{}, err
	}
	if _, err := q.store.SetRunRequestCAS(ctx, run.ID, run.DispatchEpoch, plan.Form, plan.RequestBytes); err != nil {
		return DispatchPlan{}, &planError{0, fmt.Sprintf("record the request: %v", err)}
	}
	return plan, nil
}

// postRun is 1 GPU call of a run. It opens the request object again for each call, because a refused call can have
// read a part of the stream. It returns only after the output is a complete object on Wasabi.
func (q *RunQueue) postRun(ctx context.Context, run store.Run, plan DispatchPlan) (upstream.GPUCallResult, error) {
	request := upstream.GPURequest{
		Model: run.Model, Task: run.Task, Query: BuildQueryArgs(run), ContentType: plan.RequestContentType,
	}
	if plan.Form == formURI {
		request.Body, request.ContentLength = bytes.NewReader(plan.Payload), int64(len(plan.Payload))
		res, err := q.upstream.CallGPU(ctx, request, nil)
		if err != nil {
			return res, err
		}
		if err := plan.checkReceipt(res.OutputURI); err != nil {
			return res, err
		}
		output, err := q.obj.StatObject(ctx, q.obj.WasabiBucket(), plan.OutputKey)
		if err != nil {
			return res, fmt.Errorf("read the output that the model wrote: %w", err)
		}
		if output.Size <= 0 {
			return res, fmt.Errorf("the model wrote an empty output to %s", plan.OutputURI)
		}
		res.OutputBytes = output.Size
		return res, nil
	}
	body, err := q.obj.GetStream(ctx, q.obj.GCSBucket(), plan.RequestKey)
	if err != nil {
		return upstream.GPUCallResult{}, &planError{0, fmt.Sprintf("open the request object: %v", err)}
	}
	defer body.Close()
	request.Body, request.ContentLength = body, plan.RequestBytes
	return q.upstream.CallGPU(ctx, request, func(output io.Reader, size int64) (int64, error) {
		return q.storeOutput(ctx, plan, output, size)
	})
}

// storeOutput streams an output to Wasabi. An answer with no length goes through a temporary file first, because an S3
// PutObject call needs the length.
func (q *RunQueue) storeOutput(ctx context.Context, plan DispatchPlan, output io.Reader, size int64) (int64, error) {
	if size < 0 {
		spool, err := os.CreateTemp("", "singlomers-output-")
		if err != nil {
			return 0, err
		}
		defer os.Remove(spool.Name())
		defer spool.Close()
		if size, err = io.Copy(spool, output); err != nil {
			return 0, fmt.Errorf("read the output of the model: %w", err)
		}
		if _, err := spool.Seek(0, io.SeekStart); err != nil {
			return 0, err
		}
		output = spool
	}
	if size == 0 {
		return 0, fmt.Errorf("the model returned an empty output")
	}
	if err := q.obj.PutStream(ctx, q.obj.WasabiBucket(), plan.OutputKey, output, size, plan.OutputContentType); err != nil {
		return 0, fmt.Errorf("failed writing output to Wasabi: %w", err)
	}
	return size, nil
}
