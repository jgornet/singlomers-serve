package migrate_test

import (
	"context"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	_ "modernc.org/sqlite"

	"github.com/jgornet/singlomers-serve/server/internal/migrate"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/queue"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

func TestT22SQLiteMigrationSequenceResetManifestParityAndFailedBatchRetry(t *testing.T) {
	ctx := context.Background()
	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}

	// Build fixture SQLite web.db and oauth.db mimicking production schema at c21b949.
	tmp := t.TempDir()
	webPath := filepath.Join(tmp, "web.db")
	oauthPath := filepath.Join(tmp, "oauth.db")

	wdb, err := sql.Open("sqlite", webPath)
	if err != nil {
		t.Fatal(err)
	}
	_, err = wdb.Exec(`
		CREATE TABLE users (id INTEGER PRIMARY KEY, provider TEXT, subject TEXT, login TEXT, email TEXT, name TEXT, avatar_url TEXT, is_admin INT, revoked INT, revoked_reason TEXT, revoked_at TEXT, created_at TEXT, last_seen_at TEXT);
		CREATE TABLE samples (id TEXT PRIMARY KEY, name TEXT, source TEXT, conversion TEXT, bytes INT, cells INT, genes INT, summary TEXT, created_at TEXT);
		CREATE TABLE batches (id INTEGER PRIMARY KEY, name TEXT, model TEXT, task TEXT, arguments TEXT, input_policy TEXT, state TEXT, total_runs INT, turn INT, error TEXT, created_at TEXT, finished_at TEXT);
		CREATE TABLE runs (id INTEGER PRIMARY KEY, sample_id TEXT, batch_id INT, batch_order INT, model TEXT, task TEXT, arguments TEXT, input TEXT, state TEXT, attempts INT, output_bytes INT, error TEXT, created_at TEXT, finished_at TEXT);
		INSERT INTO users VALUES (7, 'github', 'sub7', 'alice', 'a@x.com', 'Alice', '', 1, 0, NULL, NULL, '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z');
		INSERT INTO samples VALUES ('s1', 'Tissue', 'upload', NULL, 500, 10, 5, '{"ready_for_inference":true,"preview":[[1,2]]}', '2026-12-01T00:00:00Z');
		INSERT INTO batches VALUES (10, 'B10', 'm1', 'embedding', '{}', '{}', 'done', 1, 1, NULL, '2026-12-01T00:00:00Z', '2026-12-01T00:01:00Z');
		INSERT INTO batches VALUES (11, 'B11', 'm1', 'embedding', '{}', '{}', 'failed', 1, 2, 'boom', '2026-12-01T00:00:00Z', '2026-12-01T00:01:00Z');
		INSERT INTO runs VALUES (42, 's1', 10, 0, 'm1', 'embedding', '{"gene_key":"index"}', '{"gene_key":"ensembl","coordinates_key":"X_spatial"}', 'done', 1, 1000, NULL, '2026-12-01T00:00:00Z', '2026-12-01T00:01:00Z');
		INSERT INTO runs VALUES (43, 's1', 11, 0, 'm1', 'embedding', '{"gene_key":"index"}', '{"gene_key":"ensembl","coordinates_key":"X_spatial"}', 'failed', 1, 0, 'oom', '2026-12-01T00:00:00Z', '2026-12-01T00:01:00Z');
	`)
	if err != nil {
		t.Fatal(err)
	}
	wdb.Close()

	odb, err := sql.Open("sqlite", oauthPath)
	if err != nil {
		t.Fatal(err)
	}
	_, err = odb.Exec(`
		CREATE TABLE oauth_clients (client_id TEXT PRIMARY KEY, kind TEXT, name TEXT, redirect_uris TEXT, secret_hash BLOB, created_at INT, fetched_at INT);
		CREATE TABLE grants (id TEXT PRIMARY KEY, client_id TEXT, scope TEXT, user_id INT, user_label TEXT, created_at INT, last_used_at INT, revoked_at INT);
		INSERT INTO oauth_clients VALUES ('cli1', 'dcr', 'Claude', '["http://127.0.0.1/cb"]', NULL, 1700000000, 0);
		INSERT INTO grants VALUES ('g1', 'cli1', 'read write', 7, 'alice', 1700000000, 1700000000, NULL);
	`)
	if err != nil {
		t.Fatal(err)
	}
	odb.Close()

	// Seed backfilled GCS manifests for s1, done run 42, and done batch 10.
	fakeS3 := storage.NewFakeS3("singlomers-gke-hot", "singlomers-gke")
	defer fakeS3.Close()
	obj, _ := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{Bucket: "singlomers-gke-hot", Endpoint: fakeS3.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
		Wasabi: storage.BucketConfig{Bucket: "singlomers-gke", Endpoint: fakeS3.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
	})
	_ = obj.PutBytes(ctx, obj.GCSBucket(), "gen/backfill-sample-s1/columns/manifest.json", []byte(`{"version":1,"cells":10,"genes":5,"request_key":"gen/backfill-sample-s1/request.h5ad"}`), "application/json")
	_ = obj.PutBytes(ctx, obj.GCSBucket(), "gen/backfill-sample-s1/request.h5ad", []byte("REQUEST"), "application/x-hdf5")
	_ = obj.PutBytes(ctx, obj.GCSBucket(), "gen/backfill-run-42/manifest.json", []byte(`{"version":1,"kind":"run","files":{"view.json":"gen/backfill-run-42/view.json"}}`), "application/json")
	_ = obj.PutBytes(ctx, obj.GCSBucket(), "gen/backfill-batch-10/manifest.json", []byte(`{"version":1,"kind":"batch","files":{"view.json":"gen/backfill-batch-10/view.json"}}`), "application/json")

	sum, err := migrate.SQLiteToPG(ctx, migrate.Options{
		WebDBPath: webPath, OAuthDBPath: oauthPath, VerifyManifests: true,
	}, pool, obj)
	if err != nil {
		t.Fatalf("SQLiteToPG failed: %v", err)
	}
	if sum.Tables["runs"] != 2 || sum.Tables["batches"] != 2 || sum.Tables["grants"] != 1 {
		t.Fatalf("unexpected counts: %+v", sum.Tables)
	}

	// Verify BIGSERIAL sequence advanced past 43 (next insert gets id >= 44).
	var nextID int64
	if err := pool.QueryRow(ctx, `INSERT INTO runs (sample_id, model, task, arguments, input, state) VALUES ('s1','m1','embedding','{}','{}','done') RETURNING id`).Scan(&nextID); err != nil {
		t.Fatal(err)
	}
	if nextID <= 43 {
		t.Fatalf("BIGSERIAL sequence not reset: next id = %d, want > 43", nextID)
	}

	// T22: Retry migrated failed batch #11 (run #43 has legacy arguments.gene_key="index" and real runs.input gene_key="ensembl", coordinates_key="X_spatial").
	// Verify RunQueue dispatches the real keys from runs.input!
	var gotGeneKey, gotCoordKey string
	doneCh := make(chan struct{}, 1)
	swy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotGeneKey = r.URL.Query().Get("gene_key")
		gotCoordKey = r.URL.Query().Get("coordinates_key")
		doneCh <- struct{}{}
		_, _ = w.Write([]byte("OK"))
	}))
	defer swy.Close()

	_, _ = pool.Exec(ctx, `UPDATE runs SET state = 'queued', attempts = 0 WHERE id = 43`)
	rq := queue.New(queue.Config{PollInterval: 20 * time.Millisecond}, st, obj, upstream.New(upstream.Config{SwitchyardURL: swy.URL, HTTPClient: swy.Client()}))
	qCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	go rq.Run(qCtx)

	select {
	case <-doneCh:
	case <-time.After(3 * time.Second):
		t.Fatal("retried migrated batch member was never dispatched")
	}
	if gotGeneKey != "ensembl" || gotCoordKey != "X_spatial" {
		t.Fatalf("retried migrated batch sent wrong query keys: gene_key=%q coordinates_key=%q", gotGeneKey, gotCoordKey)
	}
	_ = json.Valid([]byte("{}"))
}
