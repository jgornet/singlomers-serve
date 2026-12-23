package jobs_test

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/jobs"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// T12: a recluster of a recluster reads graph.npz below the first generation. The signer must allow that key, and the
// garbage collector must keep it while the job is active, also when no live row refers to the generation.
func TestT12InheritedKeysAreReadableAndKept(t *testing.T) {
	ctx := context.Background()
	st, obj, fakeS3, k8s := setupJobsEnv(t)
	ctrl := jobs.NewController(jobs.ControllerConfig{SignBaseURL: "http://sign"}, st, obj,
		jobs.NewKubeJobDispatcher(k8s, jobs.KubeConfig{Namespace: "singlomers-web"}))
	old := time.Now().Add(-48 * time.Hour)
	put := func(key, body string) {
		fakeS3.Put(obj.GCSBucket(), key, []byte(body))
		fakeS3.SetModTime(obj.GCSBucket(), key, old)
	}
	put("gen/A/graph.npz", "GRAPH")
	put("gen/A/cluster.bin", "ORPHAN")
	put("gen/B/view.json", "{}")
	put("gen/B/manifest.json", `{"version":1,"kind":"run","files":{"graph.npz":"gen/A/graph.npz","view.json":"gen/B/view.json","x":"samples/other/sample.h5ad"}}`)

	key := "runs/1/e1/output.npy"
	spec, err := store.BuildReclusterSpec(store.Buckets{GCS: obj.GCSBucket(), Wasabi: obj.WasabiBucket()}, store.JobMember{
		Run: store.JobRun{ID: 1, SampleID: "s1", Task: "embedding", OutputKey: &key, ArtifactGeneration: "B"},
	}, 1)
	if err != nil {
		t.Fatal(err)
	}
	job, _, err := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "recluster", Lane: "interactive", RefType: "run", RefID: "1", Spec: spec})
	if err != nil {
		t.Fatal(err)
	}
	check := func(when string) {
		t.Helper()
		if _, err := ctrl.RunGenerationGC(ctx, time.Now()); err != nil {
			t.Fatal(err)
		}
		if !fakeS3.Has(obj.GCSBucket(), "gen/A/graph.npz") || !fakeS3.Has(obj.GCSBucket(), "gen/B/view.json") {
			t.Fatalf("%s: the collector deleted a pinned input", when)
		}
	}
	check("queued")
	if fakeS3.Has(obj.GCSBucket(), "gen/A/cluster.bin") {
		t.Fatal("the collector kept an orphan")
	}
	if err := ctrl.Reconcile(ctx); err != nil {
		t.Fatal(err)
	}
	check("launched")

	var raw json.RawMessage
	var state string
	if err := st.Pool().QueryRow(ctx, `SELECT state, spec FROM cpu_jobs WHERE id = $1`, job.ID).Scan(&state, &raw); err != nil || state != "launching" {
		t.Fatalf("state %q, err %v", state, err)
	}
	j := store.CPUJob{ID: job.ID, Attempt: 1, Spec: raw}
	if !j.AllowsReadKey(obj.GCSBucket(), "gen/A/graph.npz") {
		t.Fatal("the signer refuses the inherited graph.npz")
	}
	for _, key := range []string{"gen/A/cluster.bin", "samples/other/sample.h5ad"} {
		if j.AllowsReadKey(obj.GCSBucket(), key) || j.AllowsReadKey(obj.WasabiBucket(), key) {
			t.Fatalf("the signer allows %s", key)
		}
	}

	// An unreadable manifest stops the collector.
	fakeS3.Put(obj.GCSBucket(), "gen/B/manifest.json", []byte("{"))
	if _, err := ctrl.RunGenerationGC(ctx, time.Now()); err == nil {
		t.Fatal("the collector did not fail closed")
	}
}
