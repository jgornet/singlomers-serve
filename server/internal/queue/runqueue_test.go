package queue_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/queue"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

func TestT3QueryDerivationFairnessHandoverAndSmokeHold(t *testing.T) {
	ctx := context.Background()
	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	st.UseBuckets(store.Buckets{GCS: "singlomers-gke-hot", Wasabi: "singlomers-gke"})
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	fakeS3 := storage.NewFakeS3("singlomers-gke-hot", "singlomers-gke")
	defer fakeS3.Close()
	obj, _ := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{Bucket: "singlomers-gke-hot", Endpoint: fakeS3.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
		Wasabi: storage.BucketConfig{Bucket: "singlomers-gke", Endpoint: fakeS3.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
	})

	// 1. BuildQueryArgs ignores legacy arguments.gene_key="index" and derives from runs.input.
	q := queue.BuildQueryArgs(store.Run{
		Arguments: map[string]any{"gene_key": "index", "radius": 20},
		Input:     map[string]any{"gene_key": "ensembl_id", "coordinates_key": "X_spatial", "sample_key": "section"},
	})
	if q.Get("gene_key") != "ensembl_id" || q.Get("coordinates_key") != "X_spatial" || q.Get("sample_key") != "section" || q.Get("radius") != "20" {
		t.Fatalf("unexpected query args: %v", q)
	}

	// 2. Seed sample + 1 pre-cutoff run (held by --smoke-admin-only) + 1 active run.
	_, _ = pool.Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary, artifact_generation) VALUES ('s1', 's1', 'upload', 10, 3, 2, '{}', 's1-gen')`)
	fakeS3.Put("singlomers-gke-hot", "gen/s1-gen/columns/manifest.json", []byte(`{"version":1,"cells":3,"genes":2,"request_key":"gen/s1-gen/request.h5ad"}`))
	fakeS3.Put("singlomers-gke-hot", "gen/s1-gen/request.h5ad", []byte("REQUEST"))
	oldTime := time.Now().UTC().Add(-10 * time.Minute)
	var oldRunID int64
	_ = pool.QueryRow(ctx, `
		INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at)
		VALUES ('s1', 'm1', 'embedding', '{}', '{}', 'queued', $1) RETURNING id`, oldTime).Scan(&oldRunID)

	var concurrent, maxConcurrent, calls atomic.Int32
	holdCh := make(chan struct{})
	firstStarted := make(chan struct{}, 1)
	swy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.URL.Path, "/v1/tissue/") { // the contract of singlomers-serve behind Switchyard
			http.NotFound(w, r)
			return
		}
		cur := concurrent.Add(1)
		for {
			prev := maxConcurrent.Load()
			if cur <= prev || maxConcurrent.CompareAndSwap(prev, cur) {
				break
			}
		}
		defer concurrent.Add(-1)
		n := calls.Add(1)
		if n == 1 {
			firstStarted <- struct{}{}
			select {
			case <-r.Context().Done():
				return
			case <-holdCh:
			}
		}
		w.Header().Set("Content-Type", "application/x-hdf5")
		_, _ = w.Write([]byte("OUT_H5AD"))
	}))
	defer swy.Close()

	up := upstream.New(upstream.Config{SwitchyardURL: swy.URL, HTTPClient: swy.Client()})

	// Smoke cutoff holds oldRunID untouched.
	cutoff := time.Now().UTC()
	var newRunID int64
	_ = pool.QueryRow(ctx, `
		INSERT INTO runs (sample_id, model, task, arguments, input, state, created_at)
		VALUES ('s1', 'm1', 'embedding', '{"gene_key":"index"}', '{"gene_key":"ensembl_id","coordinates_key":"X_spatial"}', 'queued', $1)
		RETURNING id`, cutoff.Add(time.Millisecond)).Scan(&newRunID)

	rq1 := queue.New(queue.Config{PollInterval: 30 * time.Millisecond, LeaseTTL: 3 * time.Second, SmokeCutoff: &cutoff}, st, obj, up)
	ctx1, cancel1 := context.WithCancel(ctx)
	done1 := make(chan struct{})
	go func() { defer close(done1); rq1.Run(ctx1) }()

	// Wait for first GPU call to start, then simulate planned leader SIGTERM handover.
	<-firstStarted
	cancel1()
	<-done1

	// Verify oldRunID is STILL queued (held by smoke cutoff) and newRunID was requeued with attempts=0 (no penalty!).
	var oldState, newState string
	var newAttempts int
	_ = pool.QueryRow(ctx, `SELECT state FROM runs WHERE id = $1`, oldRunID).Scan(&oldState)
	_ = pool.QueryRow(ctx, `SELECT state, attempts FROM runs WHERE id = $1`, newRunID).Scan(&newState, &newAttempts)
	if oldState != "queued" {
		t.Fatalf("pre-cutoff run was modified during smoke hold: %s", oldState)
	}
	if newState != "queued" || newAttempts != 0 {
		t.Fatalf("planned handover should requeue without penalty: state=%s attempts=%d", newState, newAttempts)
	}

	// Second leader completes newRunID and enqueues derive_run cpu_job with 0 overlapping upstream POSTs.
	close(holdCh)
	rq2 := queue.New(queue.Config{PollInterval: 30 * time.Millisecond, LeaseTTL: 3 * time.Second, SmokeCutoff: &cutoff}, st, obj, up)
	ctx2, cancel2 := context.WithCancel(ctx)
	defer cancel2()
	go rq2.Run(ctx2)

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		_ = pool.QueryRow(ctx, `SELECT state FROM runs WHERE id = $1`, newRunID).Scan(&newState)
		if newState == "deriving" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if newState != "deriving" {
		t.Fatalf("expected newRunID to reach deriving, got %s", newState)
	}
	if maxConcurrent.Load() != 1 {
		t.Fatalf("overlapping upstream GPU POSTs detected: maxConcurrent=%d", maxConcurrent.Load())
	}
}
