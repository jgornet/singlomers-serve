package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/leader"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/queue"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

func TestT3LeaderWiringDispatchesEnqueuedRun(t *testing.T) {
	pool, _ := pgtest.StartPool(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	st := store.New(pool, "")
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	_, _ = pool.Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('s1', 's1', 'upload', 10, 2, 2, '{}')`)
	var runID int64
	_ = pool.QueryRow(ctx, `INSERT INTO runs (sample_id, model, task, arguments, input, state) VALUES ('s1', 'm1', 'embedding', '{}', '{}', 'queued') RETURNING id`).Scan(&runID)

	var dispatched atomic.Bool
	swy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		dispatched.Store(true)
		_, _ = w.Write([]byte("OK"))
	}))
	defer swy.Close()

	up := upstream.New(upstream.Config{SwitchyardURL: swy.URL, HTTPClient: swy.Client()})
	rq := queue.New(queue.Config{PollInterval: 30 * time.Millisecond}, st, nil, up)
	el := leader.NewElector(pool)
	go func() {
		_ = el.RunAsLeader(ctx, func(lCtx context.Context) { rq.Run(lCtx) })
	}()

	deadline := time.Now().Add(3 * time.Second)
	for !dispatched.Load() && time.Now().Before(deadline) {
		time.Sleep(25 * time.Millisecond)
	}
	if !dispatched.Load() {
		t.Fatal("wired leader RunQueue never dispatched queued GPU run")
	}
}
