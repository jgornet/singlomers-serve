package store_test

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"slices"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func specFields(t *testing.T, raw json.RawMessage) []string {
	t.Helper()
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		t.Fatal(err)
	}
	return slices.Sorted(maps.Keys(fields))
}

// T3: the reads and the fields of the ingest and preprocess specifications are exact.
func TestSampleSpecs(t *testing.T) {
	b := store.Buckets{GCS: "hot", Wasabi: "cold"}
	raw, err := store.BuildIngestSpec(b, store.IngestUpload{Name: "a.zip", StagingKey: "uri-staging/upload-1", ContentType: "application/zip"})
	wantReads(t, "ingest", readSpec(t, raw, err), "cold/uri-staging/upload-1")
	if got := specFields(t, raw); !slices.Equal(got, []string{"allowed_reads", "content_type", "min_counts", "name", "spec_version", "staging_key"}) {
		t.Errorf("ingest fields %q", got) // min_counts is there when it is 0
	}

	parent := store.JobSample{ID: "s1", Name: "one", Source: "h5ad", Summary: json.RawMessage(`{"nnz":3}`)}
	raw, err = store.BuildPreprocessSpec(b, parent, map[string]any{"staging_key": "runs/1/output.npy"}, "", 7)
	wantReads(t, "preprocess", readSpec(t, raw, err), "cold/samples/s1/sample.h5ad")
	if got := specFields(t, raw); !slices.Equal(got, []string{"allowed_reads", "max_nnz", "parent", "payload", "spec_version"}) {
		t.Errorf("preprocess fields %q", got)
	}
	raw, err = store.BuildPreprocessSpec(b, parent, nil, "training/4/model/config.json", 7)
	wantReads(t, "preprocess for a trained model", readSpec(t, raw, err), "cold/samples/s1/sample.h5ad", "cold/training/4/model/config.json")
}

// T3: the reads and the fields of the training inputs are exact.
func TestTrainingInputsSpec(t *testing.T) {
	b := store.Buckets{GCS: "hot", Wasabi: "cold"}
	raw, err := store.BuildTrainingInputsSpec(b, store.JobTraining{ID: 4, Recipe: "lora"}, []store.JobSample{{ID: "s2"}, {ID: "s1"}})
	wantReads(t, "build_request", readSpec(t, raw, err), "cold/samples/s1/sample.h5ad", "cold/samples/s2/sample.h5ad")
	if got := specFields(t, raw); !slices.Equal(got, []string{"allowed_reads", "sample_ids", "samples", "spec_version", "training", "training_job_id"}) {
		t.Errorf("build_request fields %q", got)
	}
}

// T3: the vocabulary key of a target model comes from the training row, never from the client.
func TestSpecVocabularyKey(t *testing.T) {
	ctx := context.Background()
	s := setupStore(t, "")
	s.UseBuckets(store.Buckets{GCS: "hot", Wasabi: "cold"})
	if _, err := s.Pool().Exec(ctx, `
		INSERT INTO training_jobs (id, name, recipe, base_model, base_image, sample_ids, hyperparams, state, s3_prefix, model_uri, deployed_model) VALUES
		(1,'a','finetune','m','i','[]','{}','done','p','s3://cold/training/1/model/','ft-a'),
		(2,'a','finetune','m','i','[]','{}','failed','p',NULL,'ft-a'),
		(3,'b','finetune','m','i','[]','{}','running','p',NULL,'ft-b'),
		(4,'c','finetune','m','i','[]','{}','done','p','s3://other/model','ft-c'),
		(5,'d','classifier-fit','m','i','[]','{}','done','p',NULL,'ft-d')`); err != nil {
		t.Fatal(err)
	}
	for model, want := range map[string]string{"": "", "cifm-x": "", "ft-d": "", "ft-a": "training/1/model/config.json"} {
		if got, err := s.VocabularyKey(ctx, s.Pool(), model); err != nil || got != want {
			t.Errorf("%q: %q %v, want %q", model, got, err, want)
		}
	}
	for _, model := range []string{"ft-b", "ft-c"} {
		if _, err := s.VocabularyKey(ctx, s.Pool(), model); !errors.Is(err, store.ErrInvalid) {
			t.Errorf("%q: %v", model, err)
		}
	}
}
