package httpapi_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/training"
)

// T27: the checks of a CPU fit at the create, its dispatch as a cpu_fit job, and the digest for an agent.
func TestT27TrainingCreateDispatchAndDigest(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h, ctx := srv.Routes(), context.Background()
	seedSample(t, st, fake, "s1", 30, `{}`)
	seedSample(t, st, fake, "big", 500_001, `{}`)
	if _, err := st.Pool().Exec(ctx, `
		INSERT INTO batches (id, name, model, task, arguments, input_policy, state, total_runs, turn)
		VALUES (1, 'b', 'bm', 'embedding', '{"with_centre_cells":"false"}', '{}', 'done', 2, 0);
		INSERT INTO runs (id, sample_id, batch_id, batch_order, model, task, arguments, input, state, output_key) VALUES
		(1, 's1', NULL, NULL, 'm', 'embedding', '{"with_centre_cells":false}', '{}', 'done', 'runs/1/output.npy'),
		(2, 's1', NULL, NULL, 'm', 'embedding', '{}', '{}', 'done', 'runs/2/output.npy'),
		(3, 's1', NULL, NULL, 'm', 'embedding', '{"with_centre_cells":"false"}', '{}', 'failed', NULL),
		(4, 'big', NULL, NULL, 'm', 'embedding', '{"with_centre_cells":"false"}', '{}', 'done', 'runs/4/output.npy'),
		(5, 's1', 1, 0, 'bm', 'embedding', '{"with_centre_cells":"false"}', '{}', 'done', 'runs/5/output.npy'),
		(6, 's1', 1, 1, 'bm', 'embedding', '{"with_centre_cells":"false"}', '{}', 'failed', NULL)`); err != nil {
		t.Fatal(err)
	}
	type job struct {
		ID           int64          `json:"id"`
		State        string         `json:"state"`
		BaseModel    string         `json:"base_model"`
		SampleIDs    []string       `json:"sample_ids"`
		S3Prefix     string         `json:"s3_prefix"`
		Hyperparams  map[string]any `json:"hyperparams"`
		ClassifierID *string        `json:"classifier_id"`
	}
	fit := func(hyper map[string]any) map[string]any {
		return map[string]any{"name": "fit", "recipe": "classifier-fit", "hyperparams": hyper}
	}
	for name, body := range map[string]map[string]any{
		"no label":      fit(map[string]any{"embedding_run_id": 1}),
		"centre cells":  fit(map[string]any{"embedding_run_id": 2, "label_key": "t"}),
		"failed run":    fit(map[string]any{"embedding_run_id": 3, "label_key": "t"}),
		"unknown run":   fit(map[string]any{"embedding_run_id": 99, "label_key": "t"}),
		"unknown batch": fit(map[string]any{"embedding_batch_id": 99, "label_key": "t"}),
		"many cells":    fit(map[string]any{"embedding_run_id": 4, "label_key": "t"}),
		"recipe":        {"name": "x", "recipe": "nope"},
		"name":          {"name": " ", "recipe": "classifier-fit"},
	} {
		var out map[string]any
		if code := call(t, h, "POST", "/api/training", body, &out); code != http.StatusBadRequest {
			t.Errorf("%s: %d %v", name, code, out)
		}
	}
	var one, two job
	if code := call(t, h, "POST", "/api/training", fit(map[string]any{"embedding_run_id": 1, "label_key": "t"}), &one); code != 201 {
		t.Fatalf("create got %d", code)
	}
	call(t, h, "POST", "/api/training", fit(map[string]any{"embedding_batch_id": "1", "label_key": "t"}), &two)
	if one.S3Prefix != fmt.Sprintf("training/%d", one.ID) || one.BaseModel != "m" || len(one.SampleIDs) != 1 || one.ClassifierID != nil {
		t.Fatalf("job of a run: %+v", one)
	}
	if two.ID != one.ID+1 || two.BaseModel != "bm" || len(two.SampleIDs) != 1 || two.State != "queued" {
		t.Fatalf("job of a batch: %+v", two)
	}

	if err := training.New(training.Config{}, st, nil).PollOnce(ctx); err != nil {
		t.Fatal(err)
	}
	var fits, running int
	_ = st.Pool().QueryRow(ctx, `SELECT count(*) FROM cpu_jobs WHERE kind = 'cpu_fit' AND spec->>'training_job_id' = ref_id`).Scan(&fits)
	_ = st.Pool().QueryRow(ctx, `SELECT count(*) FROM training_jobs WHERE state = 'running'`).Scan(&running)
	if fits != 2 || running != 2 {
		t.Fatalf("%d cpu_fit jobs, %d running training jobs", fits, running)
	}

	// The digest has at most 8,192 bytes, 12 points of the history, and no control character.
	points := make([]map[string]any, 40)
	for i := range points {
		points[i] = map[string]any{"epoch": i, "val_loss": 0.5, "preempted": i%3 == 1}
	}
	classes := make([]string, 2000)
	for i := range classes {
		classes[i] = fmt.Sprintf("class %d", i)
	}
	history, _ := json.Marshal(map[string]any{"epoch": 40, "history": points})
	metrics, _ := json.Marshal(map[string]any{"accuracy": 0.9, "macro_f1": 0.8, "classes": classes})
	if _, err := st.Pool().Exec(ctx, `
		UPDATE training_jobs SET progress = $2, error = E'line 1\nline 2' WHERE id = $1`, one.ID, history); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Pool().Exec(ctx, `UPDATE training_jobs SET metrics = $2 WHERE id = $1`, two.ID, metrics); err != nil {
		t.Fatal(err)
	}
	var digest struct {
		Schema   string `json:"schema"`
		ID       int64  `json:"id"`
		State    string `json:"state"`
		Error    string `json:"error"`
		Progress struct {
			Milestones []map[string]any `json:"milestones"`
		} `json:"progress_summary"`
		Eval      map[string]any `json:"eval_summary"`
		Truncated bool           `json:"truncated"`
	}
	if code := call(t, h, "GET", fmt.Sprintf("/api/training/%d/agent", one.ID), nil, &digest); code != 200 {
		t.Fatalf("agent got %d", code)
	}
	if digest.Schema != "singlomers.agent_training.v1" || digest.ID != one.ID || digest.State != "running" ||
		digest.Error != "line 1 line 2" || len(digest.Progress.Milestones) != 12 || digest.Progress.Milestones[11]["epoch"] != 39.0 {
		t.Fatalf("digest: %+v", digest)
	}
	var raw json.RawMessage
	call(t, h, "GET", fmt.Sprintf("/api/training/%d/agent", two.ID), nil, &raw)
	if len(raw) > 8192 || !strings.Contains(string(raw), `"truncated":true`) || !strings.Contains(string(raw), `"accuracy":0.9`) {
		t.Fatalf("the long digest has %d bytes: %.200s", len(raw), raw)
	}
	if code := call(t, h, "GET", "/api/training/99/agent", nil, nil); code != 404 {
		t.Fatalf("unknown job got %d", code)
	}

	var cancelled job
	path := fmt.Sprintf("/api/training/%d/cancel", one.ID)
	if code := call(t, h, "POST", path, nil, &cancelled); code != 200 || cancelled.State != "cancelled" || cancelled.Hyperparams["label_key"] != "t" {
		t.Fatalf("cancel got %d %+v", code, cancelled)
	}
	if code := call(t, h, "POST", path, nil, nil); code != http.StatusConflict {
		t.Fatalf("second cancel got %d", code)
	}
}
