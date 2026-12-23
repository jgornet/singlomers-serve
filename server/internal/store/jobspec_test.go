package store_test

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

type specView struct {
	SpecVersion int `json:"spec_version"`
	store.JobSpecEnvelope
	Run     *store.JobRun     `json:"run"`
	Sample  *store.JobSample  `json:"sample"`
	Members []store.JobMember `json:"members"`
}

func readSpec(t *testing.T, raw json.RawMessage, err error) specView {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
	var v specView
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	if v.SpecVersion != 1 {
		t.Fatalf("spec_version = %d", v.SpecVersion)
	}
	return v
}

func (v specView) reads() []string {
	var out []string
	for _, r := range v.AllowedReads {
		key := r.Bucket + "/" + r.Key
		if r.Prefix {
			key += "*"
		}
		out = append(out, key)
	}
	slices.Sort(out)
	return out
}

func wantReads(t *testing.T, name string, v specView, want ...string) {
	t.Helper()
	slices.Sort(want)
	if got := v.reads(); !slices.Equal(got, want) {
		t.Errorf("%s reads\n got %q\nwant %q", name, got, want)
	}
}

func TestT12BuildersAllowExactReadsAndPinGenerations(t *testing.T) {
	b := store.Buckets{GCS: "hot", Wasabi: "cold"}
	key := "runs/7/e1/output.npy"
	batchID := int64(3)
	m7 := store.JobMember{
		Run:    store.JobRun{ID: 7, SampleID: "s7", BatchID: &batchID, Task: "embedding", OutputKey: &key, ArtifactGeneration: "backfill-run-7"},
		Sample: store.JobSample{ID: "s7", Summary: json.RawMessage(`{"obs":[]}`)},
	}
	// A run from before the Go server has no output_key.
	m8 := store.JobMember{Run: store.JobRun{ID: 8, SampleID: "s8", Task: "embedding", ArtifactGeneration: "jx-a1"}, Sample: store.JobSample{ID: "s8"}}
	batch := store.JobBatch{ID: 3, Task: "embedding", ArtifactGeneration: "backfill-batch-3"}
	const s7, o7, g7 = "cold/samples/s7/sample.h5ad", "cold/runs/7/e1/output.npy", "hot/gen/backfill-run-7/*"
	const s8, o8, g8 = "cold/samples/s8/sample.h5ad", "cold/runs/8/output.npy", "hot/gen/jx-a1/*"
	const gb = "hot/gen/backfill-batch-3/*"

	raw, err := store.BuildDeriveRunSpec(b, m7)
	v := readSpec(t, raw, err)
	wantReads(t, "derive_run", v, s7, o7)
	if v.Run.SampleID != "s7" || string(v.Sample.Summary) != `{"obs":[]}` || len(v.PinnedGenerations) != 0 {
		t.Errorf("derive_run rows: %+v %+v", v.Run, v.Sample)
	}
	raw, err = store.BuildReclusterSpec(b, m7, 0.5)
	v = readSpec(t, raw, err)
	wantReads(t, "recluster", v, s7, o7, g7)
	if !slices.Equal(v.PinnedGenerations, []string{"backfill-run-7"}) {
		t.Errorf("recluster pins %v", v.PinnedGenerations)
	}
	raw, err = store.BuildAnnotatedSpec(b, m7, "backfill-batch-3", "run:7")
	wantReads(t, "annotated", readSpec(t, raw, err), s7, o7, g7, gb)
	raw, err = store.BuildAnnotatedSpec(b, m8, "", "run:8")
	wantReads(t, "annotated of a run without a batch", readSpec(t, raw, err), s8, o8, g8)
	raw, err = store.BuildDeriveBatchSpec(b, batch, []store.JobMember{m8, m7})
	v = readSpec(t, raw, err)
	wantReads(t, "derive_batch", v, s7, o7, g7, s8, o8, g8)
	if v.Members[0].Run.ID != 8 || v.Members[1].Run.ID != 7 {
		t.Errorf("the batch order is lost: %+v", v.Members)
	}
	raw, err = store.BuildBatchReclusterSpec(b, batch, 2)
	wantReads(t, "batch_recluster", readSpec(t, raw, err), gb)
	raw, err = store.BuildBatchAnnotatedSpec(b, batch, []store.JobMember{m7}, "batch:3")
	wantReads(t, "batch_annotated", readSpec(t, raw, err), s7, o7, g7, gb)
	raw, err = store.BuildCPUFitSpec(b, store.JobTraining{ID: 4}, []store.JobMember{m7, m8})
	wantReads(t, "cpu_fit", readSpec(t, raw, err), s7, o7, s8, o8)

	if _, err := store.BuildDeriveRunSpec(store.Buckets{}, m7); err == nil {
		t.Error("a store with no bucket names built a spec")
	}
	// The signer enforces the list: another sample, another bucket and another generation are refused.
	raw, _ = store.BuildReclusterSpec(b, m7, 1)
	j := store.CPUJob{Spec: raw}
	for key, want := range map[[2]string]bool{
		{"cold", "samples/s7/sample.h5ad"}: true, {"cold", "samples/s8/sample.h5ad"}: false,
		{"hot", "gen/backfill-run-7/graph.npz"}: true, {"hot", "gen/backfill-run-70/graph.npz"}: false,
		{"cold", "gen/backfill-run-7/graph.npz"}: false, {"hot", "samples/s7/sample.h5ad"}: false,
	} {
		if j.AllowsReadKey(key[0], key[1]) != want {
			t.Errorf("AllowsReadKey(%v) != %v", key, want)
		}
	}
}

func TestT12StoreSpecsReadTrustedRows(t *testing.T) {
	ctx := context.Background()
	s := setupStore(t, "")
	exec := func(sql string) {
		t.Helper()
		if _, err := s.Pool().Exec(ctx, sql); err != nil {
			t.Fatal(err)
		}
	}
	exec(`INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('s1','one','upload',10,3,2,'{"obs":[{"name":"type"}]}'), ('s2','two','upload',10,4,2,'{}')`)
	exec(`INSERT INTO classifiers (id, name, source, hidden_size, classes, s3_uri, sha256) VALUES ('c1','types','upload',8,'["a","b"]','s3://cold/classifiers/c1/classifier.skops','ff')`)
	exec(`INSERT INTO batches (id, name, model, task, arguments, input_policy, state, total_runs, turn, artifact_generation) VALUES (5,'b','m','embedding','{}','{}','done',3,1,'gb')`)
	exec(`INSERT INTO runs (id, sample_id, batch_id, batch_order, model, task, arguments, input, state, output_key, artifact_generation, classifier_id) VALUES
		(11,'s2',5,1,'m','embedding','{"radius":20}','{"gene_key":"index"}','done','runs/11/e1/output.npy','g11',NULL),
		(12,'s1',5,0,'m','embedding','{}','{}','done','runs/12/e1/output.npy','g12','c1'),
		(13,'s1',5,2,'m','embedding','{}','{}','failed',NULL,'',NULL)`)

	raw, err := s.DeriveBatchSpec(ctx, s.Pool(), 5)
	v := readSpec(t, raw, err)
	if len(v.Members) != 2 || v.Members[0].Run.ID != 12 || v.Members[1].Run.ID != 11 {
		t.Fatalf("members: %+v", v.Members)
	}
	if v.Members[0].Classifier == nil || v.Members[0].Classifier.HiddenSize != 8 || v.Members[1].Classifier != nil {
		t.Fatalf("classifiers: %+v", v.Members)
	}
	if string(v.Members[1].Run.Arguments) != `{"radius":20}` || v.Members[0].Sample.Name != "one" || v.Members[0].Run.CreatedAt == "" {
		t.Fatalf("rows: %+v", v.Members)
	}
	if _, err := s.ReclusterSpec(ctx, 13, 1); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("recluster of a failed run: %v", err)
	}
	if _, err := s.ReclusterSpec(ctx, 12, 9); !errors.Is(err, store.ErrInvalid) {
		t.Fatalf("resolution 9: %v", err)
	}
	if _, err := s.ReclusterSpec(ctx, 99, 1); !errors.Is(err, store.ErrNotFound) {
		t.Fatalf("unknown run: %v", err)
	}
	// The source of a CPU fit is a run or a batch. The MCP tool sends the ID as text.
	exec(`INSERT INTO training_jobs (id, name, recipe, base_model, base_image, sample_ids, hyperparams, state, s3_prefix) VALUES
		(1,'t','classifier-fit','m','i','[]','{"embedding_batch_id":5,"label_key":"type"}','queued','training/1'),
		(2,'t','classifier-fit','m','i','[]','{"embedding_run_id":"11"}','queued','training/2'),
		(3,'t','classifier-fit','m','i','[]','{"embedding_run_id":13}','queued','training/3')`)
	raw, err = s.CPUFitSpec(ctx, 1)
	if v := readSpec(t, raw, err); len(v.Members) != 2 {
		t.Fatalf("batch source: %+v", v.Members)
	}
	raw, err = s.CPUFitSpec(ctx, 2)
	if v := readSpec(t, raw, err); len(v.Members) != 1 || v.Members[0].Run.ID != 11 {
		t.Fatalf("run source: %+v", v.Members)
	}
	if _, err := s.CPUFitSpec(ctx, 3); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("failed source: %v", err)
	}
}
