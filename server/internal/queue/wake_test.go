package queue_test

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/queue"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

const capacityBody = `{"error":{"message":"no capacity","type":"error","code":"capacity_unavailable"}}`

// queueEnv is a database, 2 fake buckets with the 3-cell sample s1, and a strict fake Switchyard.
type queueEnv struct {
	t       *testing.T
	pool    *pgxpool.Pool
	st      *store.Store
	obj     *storage.ObjectStore
	s3      *storage.FakeS3
	up      *upstream.Client
	mu      sync.Mutex
	calls   []string // the task of each call
	handler http.HandlerFunc
}

func newQueueEnv(t *testing.T, handler http.HandlerFunc) *queueEnv {
	t.Helper()
	pool, _ := pgtest.StartPool(t)
	e := &queueEnv{t: t, pool: pool, st: store.New(pool, ""), handler: handler}
	if err := e.st.Migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	e.st.UseBuckets(store.Buckets{GCS: "singlomers-gke-hot", Wasabi: "singlomers-gke"})
	e.s3 = storage.NewFakeS3("singlomers-gke-hot", "singlomers-gke")
	t.Cleanup(e.s3.Close)
	var err error
	e.obj, err = storage.New(storage.Config{
		GCSHot: storage.BucketConfig{Bucket: "singlomers-gke-hot", Endpoint: e.s3.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
		Wasabi: storage.BucketConfig{Bucket: "singlomers-gke", Endpoint: e.s3.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	swy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.URL.Path, "/v1/tissue/") {
			http.NotFound(w, r)
			return
		}
		e.mu.Lock()
		e.calls = append(e.calls, r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:])
		handler := e.handler
		e.mu.Unlock()
		handler(w, r)
	}))
	t.Cleanup(swy.Close)
	e.up = upstream.New(upstream.Config{SwitchyardURL: swy.URL, HTTPClient: swy.Client()})
	e.sample("s1", 3)
	return e
}

func (e *queueEnv) exec(sql string, args ...any) {
	e.t.Helper()
	if _, err := e.pool.Exec(context.Background(), sql, args...); err != nil {
		e.t.Fatal(err)
	}
}

func (e *queueEnv) sample(id string, cells int) {
	e.t.Helper()
	e.exec(`INSERT INTO samples (id, name, source, bytes, cells, genes, summary, artifact_generation) VALUES ($1, $1, 'h5ad', 10, $2, 3, '{}', $1 || '-gen')`, id, cells)
	e.s3.Put("singlomers-gke-hot", "gen/"+id+"-gen/columns/manifest.json",
		[]byte(fmt.Sprintf(`{"version":1,"cells":%d,"genes":3,"request_key":"gen/%s-gen/request.h5ad"}`, cells, id)))
	e.s3.Put("singlomers-gke-hot", "gen/"+id+"-gen/request.h5ad", []byte("REQUEST"))
}

func (e *queueEnv) run(sample, task string, waitSeconds float64) int64 {
	e.t.Helper()
	var id int64
	if err := e.pool.QueryRow(context.Background(), `
		INSERT INTO runs (sample_id, model, task, arguments, input, state, wait_seconds)
		VALUES ($1, 'm1', $2, '{}', '{"gene_key":"index","coordinates_key":"spatial"}', 'queued', $3) RETURNING id`,
		sample, task, waitSeconds).Scan(&id); err != nil {
		e.t.Fatal(err)
	}
	return id
}

// start runs a queue until the returned stop function, which waits for its goroutines.
func (e *queueEnv) start(cfg queue.Config) (stop func()) {
	cfg.PollInterval, cfg.CancelPoll = 20*time.Millisecond, 20*time.Millisecond
	if cfg.RetryDelay == 0 {
		cfg.RetryDelay = 10 * time.Millisecond // -1 is the default of the program
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { defer close(done); queue.New(cfg, e.st, e.obj, e.up).Run(ctx) }()
	stop = func() { cancel(); <-done }
	e.t.Cleanup(stop)
	return stop
}

type runState struct {
	State    string
	Attempts int
	Status   *int
	Wait     float64
	Error    string
}

func (e *queueEnv) state(id int64) runState {
	e.t.Helper()
	var r runState
	if err := e.pool.QueryRow(context.Background(), `
		SELECT state, attempts, status, wait_seconds, COALESCE(error, '') FROM runs WHERE id = $1`, id).
		Scan(&r.State, &r.Attempts, &r.Status, &r.Wait, &r.Error); err != nil {
		e.t.Fatal(err)
	}
	return r
}

// wait polls a run until it has 1 of the states, and returns each state that it saw on the way.
func (e *queueEnv) wait(id int64, states ...string) (runState, []string) {
	e.t.Helper()
	var seen []string
	for deadline := time.Now().Add(15 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		r := e.state(id)
		if len(seen) == 0 || seen[len(seen)-1] != r.State {
			seen = append(seen, r.State)
		}
		if slices.Contains(states, r.State) {
			return r, seen
		}
	}
	e.t.Fatalf("run %d did not reach %v: %+v after %v", id, states, e.state(id), seen)
	return runState{}, nil
}

func (e *queueEnv) callCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.calls)
}

func (e *queueEnv) deriveJobs() int {
	e.t.Helper()
	var n int
	if err := e.pool.QueryRow(context.Background(), `SELECT count(*) FROM cpu_jobs WHERE kind = 'derive_run'`).Scan(&n); err != nil {
		e.t.Fatal(err)
	}
	return n
}

func okOutput(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/x-npy")
	w.Header().Set("x-singlomers-cells", "3")
	_, _ = w.Write([]byte("OUTPUT"))
}

func refuseCapacity(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Retry-After", "1")
	w.WriteHeader(http.StatusServiceUnavailable)
	_, _ = w.Write([]byte(capacityBody))
}

// T5: 503, 503, 200 with 1 attempt. The run already waited 720 s, the full hold of a Switchyard call.
func TestWakeWaitKeepsTheAttempt(t *testing.T) {
	var e *queueEnv
	e = newQueueEnv(t, func(w http.ResponseWriter, r *http.Request) {
		if e.callCount() <= 2 {
			refuseCapacity(w, r)
			return
		}
		okOutput(w, r)
	})
	id := e.run("s1", "embedding", 720)
	e.start(queue.Config{LeaseTTL: 600 * time.Millisecond}) // shorter than a delay: the lease must renew while waiting
	got, seen := e.wait(id, "deriving", "failed")
	if got.State != "deriving" || got.Attempts != 1 || got.Wait < 722 || got.Wait > 730 {
		t.Fatalf("run = %+v after %v", got, seen)
	}
	if !slices.Contains(seen, "waiting") {
		t.Fatalf("no state waiting in %v", seen)
	}
	if n := e.callCount(); n != 3 {
		t.Fatalf("%d calls, want 3", n)
	}
}

// T5: the wake budget ends a run 1 time, with the status of the refusal.
func TestWakeBudget(t *testing.T) {
	e := newQueueEnv(t, refuseCapacity)
	id := e.run("s1", "embedding", 0)
	stop := e.start(queue.Config{GPUWakeBudget: 1500 * time.Millisecond})
	got, _ := e.wait(id, "failed", "deriving")
	if got.State != "failed" || got.Attempts != 1 || got.Status == nil || *got.Status != 503 || !strings.Contains(got.Error, "wake budget") {
		t.Fatalf("run = %+v", got)
	}
	if n := e.callCount(); n != 2 { // 1 delay of 1 s goes in the budget, and 2 do not
		t.Fatalf("%d calls, want 2", n)
	}
	stop()

	// The first call of a run that already used its budget has only the compute grace.
	e.mu.Lock()
	e.handler = func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body) // the server sees a closed connection only after it read the body
		<-r.Context().Done()
	}
	e.mu.Unlock()
	id = e.run("s1", "embedding", 1800)
	started := time.Now()
	e.start(queue.Config{ComputeGrace: 300 * time.Millisecond})
	got, _ = e.wait(id, "failed", "deriving")
	if got.State != "failed" || got.Attempts != 1 || got.Status == nil || *got.Status != 503 || time.Since(started) > 5*time.Second {
		t.Fatalf("run = %+v after %s", got, time.Since(started))
	}
}

// T6: a 4xx answer ends the run after 1 call, and a 5xx answer after MaxGPUAttempts calls.
func TestFailuresWithNoWait(t *testing.T) {
	for _, tc := range []struct{ status, calls int }{{404, 1}, {422, 1}, {500, 2}, {503, 2}} {
		t.Run(fmt.Sprint(tc.status), func(t *testing.T) {
			e := newQueueEnv(t, func(w http.ResponseWriter, _ *http.Request) { http.Error(w, "refused", tc.status) })
			id := e.run("s1", "embedding", 0)
			e.start(queue.Config{MaxGPUAttempts: 2})
			got, _ := e.wait(id, "failed", "deriving")
			if got.State != "failed" || got.Status == nil || *got.Status != tc.status || got.Attempts != tc.calls || e.callCount() != tc.calls {
				t.Fatalf("run = %+v after %d calls", got, e.callCount())
			}
		})
	}
}

// T8: a cancel and a planned handover of a run in the state waiting.
func TestWaitingCancelAndHandover(t *testing.T) {
	e := newQueueEnv(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Retry-After", "60")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(capacityBody))
	})
	id := e.run("s1", "embedding", 700)
	stop := e.start(queue.Config{})
	e.wait(id, "waiting")
	time.Sleep(300 * time.Millisecond)
	stop() // the planned handover of the leader
	got := e.state(id)
	if got.State != "queued" || got.Attempts != 0 || got.Wait < 700.25 || got.Wait > 705 {
		t.Fatalf("after the handover: %+v", got)
	}

	stop = e.start(queue.Config{})
	got, _ = e.wait(id, "waiting")
	if got.Attempts != 1 || got.Wait < 700.25 {
		t.Fatalf("the next leader: %+v", got)
	}
	calls := e.callCount()
	if _, err := e.st.CancelRunTx(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	e.wait(id, "cancelled")
	if n := e.callCount(); n != calls {
		t.Fatalf("a cancelled run made %d more calls", n-calls)
	}
	stop()
}
