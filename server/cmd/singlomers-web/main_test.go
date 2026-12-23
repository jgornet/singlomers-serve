package main

import (
	"context"
	"errors"
	"flag"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/leader"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/queue"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

func TestT3LeaderWiringDispatchesEnqueuedRun(t *testing.T) {
	pool, _ := pgtest.StartPool(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	st := store.New(pool, "")
	st.UseBuckets(store.Buckets{GCS: "hot", Wasabi: "cold"})
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	fake := storage.NewFakeS3("hot", "cold")
	defer fake.Close()
	obj, err := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{Bucket: "hot", Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
		Wasabi: storage.BucketConfig{Bucket: "cold", Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	fake.Put("hot", "gen/s1-gen/columns/manifest.json", []byte(`{"version":1,"cells":3,"genes":2,"request_key":"gen/s1-gen/request.h5ad"}`))
	fake.Put("hot", "gen/s1-gen/request.h5ad", []byte("REQUEST"))
	_, _ = pool.Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary, artifact_generation) VALUES ('s1', 's1', 'upload', 10, 3, 2, '{}', 's1-gen')`)
	var runID int64
	_ = pool.QueryRow(ctx, `INSERT INTO runs (sample_id, model, task, arguments, input, state) VALUES ('s1', 'm1', 'embedding', '{}', '{}', 'queued') RETURNING id`).Scan(&runID)

	var dispatched atomic.Bool
	swy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		dispatched.Store(true)
		_, _ = w.Write([]byte("OK"))
	}))
	defer swy.Close()

	up := upstream.New(upstream.Config{SwitchyardURL: swy.URL, HTTPClient: swy.Client()})
	rq := queue.New(queue.Config{PollInterval: 30 * time.Millisecond}, st, obj, up)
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

// T4: the program with no flag has the limit of Preprocess & QC of the FastAPI application.
func TestPreprocessLimitDefault(t *testing.T) {
	var out strings.Builder
	if err := runServe([]string{"-h"}, func(string) string { return "" }, &out); !errors.Is(err, flag.ErrHelp) {
		t.Fatalf("got %v", err)
	}
	if !regexp.MustCompile(`(?s)-max-preprocess-nnz int\n[^\n]*\(default 240000000\)`).MatchString(out.String()) {
		t.Fatalf("flags: %s", out.String())
	}
}
