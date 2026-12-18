package jobs

import (
	"context"
	"os"
	"os/exec"
	"sync"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

type execEntry struct {
	cmd       *exec.Cmd
	cancel    context.CancelFunc
	startedAt time.Time
	done      bool
	err       error
}

// ExecDispatcher runs local singlomers-worker subprocesses for development, CI, and Playwright E2E.
type ExecDispatcher struct {
	workerBin  string
	extraArgs  []string
	mu         sync.Mutex
	procs      map[string]*execEntry
	onEvent    func(JobEvent)
}

func NewExecDispatcher(workerBin string, extraArgs ...string) *ExecDispatcher {
	return &ExecDispatcher{
		workerBin: workerBin,
		extraArgs: extraArgs,
		procs:     make(map[string]*execEntry),
	}
}

func (e *ExecDispatcher) Launch(ctx context.Context, job store.CPUJob, specURL, signURL, signToken string) (string, error) {
	pCtx, cancel := context.WithCancel(context.Background())
	args := append([]string{}, e.extraArgs...)
	args = append(args, "run", "--spec-url", specURL, "--sign-url", signURL, "--job-id", job.ID.String())
	cmd := exec.CommandContext(pCtx, e.workerBin, args...)
	cmd.Env = append(os.Environ(), "JOB_SIGN_TOKEN="+signToken)
	if err := cmd.Start(); err != nil {
		cancel()
		return "", err
	}
	now := time.Now().UTC()
	ent := &execEntry{cmd: cmd, cancel: cancel, startedAt: now}
	e.mu.Lock()
	e.procs[job.K8sJobName] = ent
	cb := e.onEvent
	e.mu.Unlock()

	if cb != nil {
		cb(JobEvent{JobID: job.ID, Attempt: job.Attempt, K8sJobName: job.K8sJobName, Type: EventStarted, StartedAt: now})
	}
	go func() {
		err := cmd.Wait()
		e.mu.Lock()
		ent.done = true
		ent.err = err
		cb := e.onEvent
		e.mu.Unlock()
		if cb != nil {
			ev := JobEvent{JobID: job.ID, Attempt: job.Attempt, K8sJobName: job.K8sJobName}
			if err == nil {
				ev.Type = EventSucceeded
			} else {
				ev.Type = EventFailed
				ev.Reason = err.Error()
			}
			cb(ev)
		}
	}()
	return job.K8sJobName, nil
}

func (e *ExecDispatcher) Cancel(ctx context.Context, k8sName string) error {
	e.mu.Lock()
	ent := e.procs[k8sName]
	e.mu.Unlock()
	if ent != nil {
		ent.cancel()
	}
	return nil
}

func (e *ExecDispatcher) Inspect(ctx context.Context, k8sName string, launchedAt, now time.Time) (JobInspect, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	ent, ok := e.procs[k8sName]
	if !ok {
		return JobInspect{Exists: false}, nil
	}
	st := ent.startedAt
	if !ent.done {
		return JobInspect{Exists: true, ContainerStarted: &st}, nil
	}
	if ent.err == nil {
		return JobInspect{Exists: true, ContainerStarted: &st, Succeeded: true}, nil
	}
	return JobInspect{Exists: true, ContainerStarted: &st, Failed: true, FailReason: ent.err.Error()}, nil
}

func (e *ExecDispatcher) Watch(ctx context.Context, onEvent func(JobEvent)) error {
	e.mu.Lock()
	e.onEvent = onEvent
	e.mu.Unlock()
	<-ctx.Done()
	return ctx.Err()
}
