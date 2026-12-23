package httpapi_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
)

// T13: the 3 list routes answer their named envelope, also for an empty table.
func TestT13ListEnvelopes(t *testing.T) {
	srv, st, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	routes := map[string]string{"/api/training": "jobs", "/api/datasets": "datasets", "/api/classifiers": "classifiers"}
	check := func(want int) {
		t.Helper()
		for path, key := range routes {
			var out map[string]json.RawMessage
			var rows []map[string]any
			code := call(t, h, "GET", path, nil, &out)
			if err := json.Unmarshal(out[key], &rows); code != 200 || err != nil || rows == nil || len(rows) != want || len(out) != 1 {
				t.Errorf("%s: %d %s, want %d rows below %q", path, code, out, want, key)
			}
		}
	}
	check(0)
	if _, err := st.Pool().Exec(context.Background(), `
		INSERT INTO training_jobs (name, recipe, base_model, base_image, sample_ids, hyperparams, state, s3_prefix) VALUES ('a', 'classifier-fit', 'm', '', '[]', '{}', 'done', 'training/1');
		INSERT INTO classifiers (id, name, source, hidden_size, classes, s3_uri, sha256) VALUES ('c1', 'c', 'upload', 8, '["x"]', 's3://b/k', 'abc');
		INSERT INTO datasets (id, name, s3_uri, nfs_path, state) VALUES ('d1', 'd', 's3://b/d', '/mnt/d1', 'ready')`); err != nil {
		t.Fatal(err)
	}
	check(1)
}

// T28: a run with no output goes to the queue with fresh counters, a run with an output derives again, and the run of
// a batch is refused.
func TestT28RetryRun(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h, ctx := srv.Routes(), context.Background()
	seedSample(t, st, fake, "s1", 30, `{}`)
	if _, err := st.Pool().Exec(ctx, `
		INSERT INTO batches (id, name, model, task, arguments, input_policy, state, total_runs, turn) VALUES (1,'b','m','embedding','{}','{}','failed',2,0);
		INSERT INTO runs (id, sample_id, batch_id, batch_order, model, task, arguments, input, state, output_key, cancel_requested, attempts, wait_seconds, status, error, finished_at, lease_until, derive_attempts) VALUES
		(1, 's1', NULL, NULL, 'm', 'embedding', '{}', '{}', 'failed',    NULL, FALSE, 2, 1800, 503, 'e', now(), now(), 0),
		(2, 's1', NULL, NULL, 'm', 'embedding', '{}', '{}', 'cancelled', NULL, TRUE,  1, 12,   NULL, NULL, now(), now(), 0),
		(3, 's1', NULL, NULL, 'm', 'embedding', '{}', '{}', 'failed', 'runs/3/output.npy', FALSE, 1, 60, 200, 'derive', now(), NULL, 2),
		(4, 's1', 1, 0, 'm', 'embedding', '{}', '{}', 'failed', NULL, FALSE, 2, 1800, 503, 'e', now(), NULL, 0),
		(5, 's1', 1, 1, 'm', 'embedding', '{}', '{}', 'failed', 'runs/5/output.npy', FALSE, 1, 0, 200, 'e', now(), NULL, 2),
		(6, 's1', NULL, NULL, 'm', 'embedding', '{}', '{}', 'done', 'runs/6/output.npy', FALSE, 1, 0, 200, NULL, now(), NULL, 0)`); err != nil {
		t.Fatal(err)
	}
	fields := func(id int) (out string) {
		_ = st.Pool().QueryRow(ctx, `
			SELECT concat_ws('|', state, cancel_requested, attempts, wait_seconds, status IS NULL, error IS NULL, finished_at IS NULL, lease_until IS NULL)
			FROM runs WHERE id = $1`, id).Scan(&out)
		return out
	}
	for id, want := range map[int]int{1: 200, 2: 200, 3: http.StatusAccepted, 4: 409, 5: 409, 6: 409, 99: 404} {
		before := fields(id)
		var out map[string]any
		if code := call(t, h, "POST", fmt.Sprintf("/api/runs/%d/retry", id), nil, &out); code != want {
			t.Errorf("run %d got %d %v, want %d", id, code, out, want)
		}
		switch after := fields(id); {
		case want == 200 && (after != "queued|f|0|0|t|t|t|t" || out["state"] != "queued"):
			t.Errorf("run %d is %s", id, after)
		case want == http.StatusAccepted && (after != "deriving|f|1|60|f|t|t|t" || out["job_id"] == nil):
			t.Errorf("run %d is %s, %v", id, after, out)
		case want >= 400 && after != before:
			t.Errorf("run %d changed from %s to %s", id, before, after)
		}
	}
	var jobs int
	_ = st.Pool().QueryRow(ctx, `SELECT count(*) FROM cpu_jobs WHERE kind = 'derive_run' AND ref_id = '3'`).Scan(&jobs)
	if jobs != 1 {
		t.Errorf("%d derive_run jobs of run 3", jobs)
	}
}
