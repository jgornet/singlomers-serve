package jobs_test

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/jobs"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// T27: validate_skops and cpu_fit register a classifier that a run can use, and an ingest stores the real summary.
func TestT27ResultsRegisterClassifiersAndSummaries(t *testing.T) {
	ctx := context.Background()
	st, obj, fake, k8s := setupJobsEnv(t)
	disp := jobs.NewKubeJobDispatcher(k8s, jobs.KubeConfig{Namespace: "singlomers-web"})
	ctrl := jobs.NewController(jobs.ControllerConfig{SignBaseURL: "http://sign", LaneCaps: store.LaneCaps{Interactive: 4, Run: 4, Bulk: 4}}, st, obj, disp)
	if _, err := st.Pool().Exec(ctx, `
		INSERT INTO training_jobs (id, name, recipe, base_model, base_image, sample_ids, hyperparams, state, s3_prefix) VALUES
		(7, 'my fit', 'classifier-fit', 'm', '', '[]', '{}', 'running', 'training/7'),
		(8, 'stopped', 'classifier-fit', 'm', '', '[]', '{}', 'cancelled', 'training/8')`); err != nil {
		t.Fatal(err)
	}
	// finish runs 1 job to its result: launch, result.json with its staged file, and no Kubernetes job any more.
	finish := func(kind, refType, refID, spec, result, target string) string {
		t.Helper()
		j, _, err := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: kind, Lane: "bulk", RefType: refType, RefID: refID, Spec: json.RawMessage(spec)})
		if err != nil {
			t.Fatal(err)
		}
		if err := ctrl.Reconcile(ctx); err != nil {
			t.Fatal(err)
		}
		staged := fmt.Sprintf("cpu-jobs/%s/a1/out/file", j.ID)
		fake.Put("singlomers-gke", staged, []byte("FILE"))
		res, _ := json.Marshal(store.JobResultFile{
			JobID: j.ID.String(), Attempt: 1, Status: "ok", HTTPCode: 200, Result: json.RawMessage(result),
			Promotions: []store.PromotionSpec{{Bucket: "singlomers-gke", StagingKey: staged, TargetKey: target, Bytes: 4}},
		})
		fake.Put("singlomers-gke-hot", fmt.Sprintf("cpu-jobs/%s/a1/result.json", j.ID), res)
		var name, state, stored string
		_ = st.Pool().QueryRow(ctx, `SELECT k8s_job_name FROM cpu_jobs WHERE id = $1`, j.ID).Scan(&name)
		_ = disp.Cancel(ctx, name)
		if err := ctrl.Reconcile(ctx); err != nil {
			t.Fatal(err)
		}
		_ = st.Pool().QueryRow(ctx, `SELECT state, result FROM cpu_jobs WHERE id = $1`, j.ID).Scan(&state, &stored)
		if state != "done" || !fake.Has("singlomers-gke", target) {
			t.Fatalf("%s: state %q, promoted %v", kind, state, fake.Has("singlomers-gke", target))
		}
		return stored
	}
	finish("validate_skops", "classifier", "up", `{"name":"types","base_model":""}`,
		`{"classifier_id":"abc","sha256":"abcdef","hidden_size":16,"classes":["T","B"]}`, "classifiers/abc/classifier.skops")
	fit := `{"classifier_id":"def","sha256":"defabc","hidden_size":32,"classes":["T","B"],"metrics":{"accuracy":0.9}}`
	finish("cpu_fit", "training_job", "7", `{}`, fit, "training/7/classifier/classifier.skops")
	finish("cpu_fit", "training_job", "8", `{}`, `{"classifier_id":"stopped","hidden_size":1,"classes":[]}`, "training/8/classifier/classifier.skops")

	row := func(sql string, args ...any) (out string) {
		t.Helper()
		if err := st.Pool().QueryRow(ctx, sql, args...).Scan(&out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	got := row(`SELECT string_agg(concat_ws('|', id, name, source, job_id, base_model, hidden_size, classes, s3_uri, sha256), E'\n' ORDER BY id) FROM classifiers`)
	want := `abc|types|upload|16|["T", "B"]|s3://singlomers-gke/classifiers/abc/classifier.skops|abcdef
def|my fit|job|7|m|32|["T", "B"]|s3://singlomers-gke/training/7/classifier/classifier.skops|defabc`
	if got != want {
		t.Errorf("classifiers:\n%s\nwant:\n%s", got, want)
	}
	if got := row(`SELECT concat_ws('|', state, model_uri, model_sha256, metrics) FROM training_jobs WHERE id = 7`); got != `done|s3://singlomers-gke/training/7/classifier/classifier.skops|defabc|{"accuracy": 0.9}` {
		t.Errorf("training job: %s", got)
	}
	if got := row(`SELECT concat_ws('|', state, model_uri) FROM training_jobs WHERE id = 8`); got != "cancelled" {
		t.Errorf("a cancelled training job became %s", got)
	}

	stored := finish("ingest", "sample", "up", `{"name":"a.h5ad"}`, `{"sample_id":"s1","cells":2,"genes":3,"bytes":4,"artifact_generation":"g",
		"summary":{"cells":2,"coordinates":["spatial"],"checks":[],"preview":[[1,2]]}}`, "samples/s1/sample.h5ad")
	if got := row(`SELECT concat_ws('|', name, bytes, summary, preview) FROM samples WHERE id = 's1'`); got != `a.h5ad|4|{"cells": 2, "checks": [], "coordinates": ["spatial"]}|[[1, 2]]` {
		t.Errorf("sample: %s", got)
	}
	var result map[string]any
	if _ = json.Unmarshal([]byte(stored), &result); result["sample_id"] != "s1" || result["summary"] != nil {
		t.Errorf("the stored result of the ingest: %s", stored)
	}
}
