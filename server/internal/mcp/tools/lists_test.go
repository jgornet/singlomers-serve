package tools

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/server"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webtest"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func depsOf(url string) *server.Deps {
	return &server.Deps{Web: &webclient.Client{BaseURL: url, PublicHost: "singlomers.com", MCPKey: webtest.Key, HTTP: http.DefaultClient}}
}

// T14: the tools read the lists of the real handlers.
func TestT14ToolsReadTheRealListRoutes(t *testing.T) {
	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	ctx := webclient.WithUser(context.Background(), 7)
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Exec(ctx, `INSERT INTO users (id, provider, subject, login, name) VALUES (7, 'github', '7', 'alice', 'Alice')`); err != nil {
		t.Fatal(err)
	}
	web := httptest.NewServer(httpapi.New(httpapi.Config{AllowedHosts: []string{"singlomers.com"}, MCPKey: webtest.Key, AuthRequired: true}, st, nil, nil).Routes())
	defer web.Close()
	d := depsOf(web.URL)

	empty1, err := listTrainingResources(ctx, d, empty{})
	if err != nil || empty1.Datasets == nil || len(empty1.Datasets) != 0 || empty1.Classifiers == nil {
		t.Fatalf("empty resources: %+v %v", empty1, err)
	}
	if list, err := getTraining(ctx, d, GetTrainingIn{}); err != nil || list.Total != 0 {
		t.Fatalf("empty jobs: %+v %v", list, err)
	}
	if _, err := pool.Exec(ctx, `
		INSERT INTO training_jobs (id, name, recipe, base_model, base_image, sample_ids, hyperparams, state, s3_prefix) VALUES
		(1, 'a', 'classifier-fit', 'm', '', '[]', '{}', 'done', 'training/1'), (2, 'b', 'classifier-fit', 'm', '', '[]', '{}', 'running', 'training/2');
		INSERT INTO classifiers (id, name, source, job_id, hidden_size, classes, s3_uri, sha256) VALUES ('c1', 'c', 'job', 1, 8, '["x"]', 's3://b/k', 'abc');
		INSERT INTO datasets (id, name, s3_uri, nfs_path, state) VALUES ('d1', 'd', 's3://b/d', '/mnt/d1', 'ready')`); err != nil {
		t.Fatal(err)
	}
	res, err := listTrainingResources(ctx, d, empty{})
	if err != nil || len(res.Datasets) != 1 || res.Datasets[0]["ready"] != true || len(res.Classifiers) != 1 || res.Classifiers[0]["id"] != "c1" || !res.TrainingEnabled {
		t.Fatalf("resources: %+v %v", res, err)
	}
	list, err := getTraining(ctx, d, GetTrainingIn{})
	if err != nil || list.Total != 2 || list.Jobs[1]["classifier_id"] != "c1" || list.Jobs[0]["state"] != "running" {
		t.Fatalf("jobs: %+v %v", list, err)
	}
	id, wait := 1, 0
	one, err := getTraining(ctx, d, GetTrainingIn{JobID: &id, WaitSeconds: &wait})
	if err != nil || one.StillActive || one.Job["schema"] != "singlomers.agent_training.v1" || one.Job["classifier_id"] != "c1" {
		t.Fatalf("job 1: %+v %v", one, err)
	}
	out, err := status(ctx, d, empty{})
	if err != nil || out.ActiveTraining != 1 || out.ActiveRuns != 0 {
		t.Fatalf("status: %+v %v", out, err)
	}
}

// T14: a named envelope and a bare array are good. Each other answer is an error, not an empty list.
func TestT14ListShapes(t *testing.T) {
	fake := webtest.New()
	defer fake.Close()
	ctx := webclient.WithUser(context.Background(), 7)
	answer := ""
	fake.Routes["GET /api/training"] = func(w http.ResponseWriter, _ *http.Request, _ *webtest.User) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, answer)
	}
	for body, want := range map[string]int{
		`{"jobs":[{"id":1},{"id":2}]}`: 2, `{"jobs":[]}`: 0, ` [{"id":1}]`: 1, `[]`: 0,
		`{"jobs":`: -1, `{"datasets":[]}`: -1, `{"jobs":{"id":1}}`: -1, `"text"`: -1, `[1]`: -1, ``: -1,
	} {
		answer = body
		rows, err := getList(ctx, depsOf(fake.URL), "/api/training", "jobs")
		if want < 0 {
			if err == nil || !strings.Contains(err.Error(), "/api/training") {
				t.Errorf("%q got %v %v, want an error that names the route", body, rows, err)
			}
		} else if err != nil || len(rows) != want {
			t.Errorf("%q got %v %v, want %d rows", body, rows, err, want)
		}
	}
}
