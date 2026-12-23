package queue_test

import (
	"context"
	"net/http"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/queue"
)

// failFirst answers the first call with a 500 and the next calls with an output.
func failFirst(e **queueEnv) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if (*e).callCount() == 1 {
			http.Error(w, "the credentials file is missing", http.StatusInternalServerError)
			return
		}
		okOutput(w, r)
	}
}

func (e *queueEnv) secondsToRetry(id int64) (seconds float64) {
	e.t.Helper()
	if err := e.pool.QueryRow(context.Background(), `
		SELECT COALESCE(extract(epoch FROM lease_until - now()), 0) FROM runs WHERE id = $1`, id).Scan(&seconds); err != nil {
		e.t.Fatal(err)
	}
	return seconds
}

// waitRetry waits until the first attempt failed and the run is in the queue again.
func (e *queueEnv) waitRetry(id int64) {
	e.t.Helper()
	for deadline := time.Now().Add(10 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		if r := e.state(id); r.State == "queued" && r.Attempts == 1 && r.Status != nil && *r.Status == 500 {
			return
		}
	}
	e.t.Fatalf("run %d: %+v", id, e.state(id))
}

// T14: the second attempt comes after RetryDelay and is good. The other runs of the model do not wait.
func TestRetryWaitsForTheDelay(t *testing.T) {
	var e *queueEnv
	e = newQueueEnv(t, func(w http.ResponseWriter, r *http.Request) { failFirst(&e)(w, r) })
	const delay = 1500 * time.Millisecond
	id := e.run("s1", "embedding", 0)
	e.start(queue.Config{MaxGPUAttempts: 2, RetryDelay: delay})
	e.waitRetry(id)
	failed := time.Now()
	other := e.run("s1", "embedding", 0)
	e.wait(other, "deriving")
	if e.state(id).State != "queued" {
		t.Fatal("the run did not wait")
	}
	got, _ := e.wait(id, "deriving", "failed")
	if held := time.Since(failed); got.State != "deriving" || got.Attempts != 2 || held < delay-200*time.Millisecond || e.callCount() != 3 {
		t.Fatalf("run %+v after %s and %d calls", got, held, e.callCount())
	}
}

// T14: the delay is 15 s to 18 s by default. A restart in the delay uses no attempt and does not end the delay, and a
// cancel ends the run at once.
func TestRetryDelayDefaultRestartAndCancel(t *testing.T) {
	var e *queueEnv
	e = newQueueEnv(t, func(w http.ResponseWriter, r *http.Request) { failFirst(&e)(w, r) })
	id := e.run("s1", "embedding", 0)
	stop := e.start(queue.Config{MaxGPUAttempts: 2, RetryDelay: -1})
	e.waitRetry(id)
	if s := e.secondsToRetry(id); s < 14 || s > 18.1 {
		t.Fatalf("the delay is %.1f s", s)
	}
	stop()
	stop = e.start(queue.Config{MaxGPUAttempts: 2, RetryDelay: -1})
	time.Sleep(300 * time.Millisecond)
	if r := e.state(id); r.State != "queued" || r.Attempts != 1 || e.callCount() != 1 {
		t.Fatalf("after a restart: %+v and %d calls", r, e.callCount())
	}
	e.exec(`UPDATE runs SET lease_until = now()`) // the delay is over
	if got, _ := e.wait(id, "deriving", "failed"); got.State != "deriving" || got.Attempts != 2 {
		t.Fatalf("after the delay: %+v", got)
	}

	stop()
	id = e.run("s1", "embedding", 0)
	e.exec(`UPDATE runs SET lease_until = now() + interval '1 hour' WHERE id = $1`, id)
	if _, err := e.st.CancelRunTx(context.Background(), id); err != nil || e.state(id).State != "cancelled" {
		t.Fatalf("cancel: %v %+v", err, e.state(id))
	}
}
