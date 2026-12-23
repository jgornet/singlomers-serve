package queue

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// T9: the form, the output and the payload of each task at each size.
func TestPlanDispatch(t *testing.T) {
	const mib, gib = int64(1) << 20, int64(1) << 30
	clf := &classifierFile{S3URI: "s3://cold/classifiers/c1/classifier.skops", SHA256: "abc"}
	for _, tc := range []struct {
		name, task      string
		request, sample int64
		cells           int
		clf             *classifierFile
		form, key, ct   string
		status          int // -1: no error
	}{
		{"embedding, 256 MiB - 1", "embedding", 256*mib - 1, 0, 3, nil, "body", "runs/7/e2/output.npy", "application/x-npy", -1},
		{"embedding, 256 MiB", "embedding", 256 * mib, 0, 3, nil, "body", "runs/7/e2/output.npy", "application/x-npy", -1},
		{"embedding, 256 MiB + 1", "embedding", 256*mib + 1, 300 * mib, 3, nil, "uri", "runs/7/e2/output.npy", "application/x-npy", -1},
		{"simulation, small", "simulation", 10, 0, 2, nil, "body", "runs/7/e2/output.h5ad", "application/x-hdf5", -1},
		{"simulation, large", "simulation", gib, 2 * gib, 2, nil, "uri", "runs/7/e2/output.h5ad", "application/x-hdf5", -1},
		{"classification, small", "classification", 10, 20, 2, clf, "uri", "runs/7/e2/output.npz", "application/octet-stream", -1},
		{"classification, no classifier", "classification", 10, 20, 2, nil, "uri", "runs/7/e2/output.npz", "application/octet-stream", -1},
		{"classification, classifier with no file", "classification", 10, 20, 2, &classifierFile{}, "", "", "", 400},
		{"request of 8 GiB + 1", "embedding", 8*gib + 1, 8*gib + 1, 3, nil, "", "", "", 413},
		{"sample of 8 GiB", "embedding", gib, 8 * gib, 3, nil, "uri", "runs/7/e2/output.npy", "application/x-npy", -1},
		{"sample of 8 GiB + 1", "classification", 10, 8*gib + 1, 3, clf, "", "", "", 413},
		{"2 cells", "embedding", 10, 0, 2, nil, "", "", "", 400},
		{"empty request", "embedding", 0, 0, 3, nil, "", "", "", 0},
		{"unknown task", "other", 10, 0, 3, nil, "", "", "", 400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := planDispatch(planInput{
				Run: store.Run{ID: 7, SampleID: "s1", Task: tc.task, DispatchEpoch: 2}, SampleCells: tc.cells,
				RequestKey: "gen/g/request.h5ad", RequestBytes: tc.request, SampleBytes: tc.sample,
				WasabiBucket: "cold", Classifier: tc.clf,
			})
			if tc.status >= 0 {
				var pe *planError
				if !errors.As(err, &pe) || pe.status != tc.status || pe.retryable() != (tc.status == 0) {
					t.Fatalf("err = %v", err)
				}
				return
			}
			if err != nil || plan.Form != tc.form || plan.OutputKey != tc.key || plan.OutputContentType != tc.ct {
				t.Fatalf("plan = %+v, err = %v", plan, err)
			}
			if tc.form == "body" {
				if plan.RequestKey != "gen/g/request.h5ad" || plan.RequestBytes != tc.request || plan.RequestContentType != "application/x-hdf5" || plan.Payload != nil {
					t.Fatalf("plan = %+v", plan)
				}
				return
			}
			var payload map[string]string
			if err := json.Unmarshal(plan.Payload, &payload); err != nil {
				t.Fatal(err)
			}
			want := map[string]string{"input_uri": "s3://cold/samples/s1/sample.h5ad", "output_uri": "s3://cold/" + tc.key}
			if tc.clf != nil {
				want["classifier_uri"], want["classifier_sha256"] = clf.S3URI, clf.SHA256
			}
			if len(payload) != len(want) {
				t.Fatalf("payload = %v", payload)
			}
			for key, value := range want {
				if payload[key] != value {
					t.Fatalf("payload = %v, want %v", payload, want)
				}
			}
			if plan.RequestBytes != tc.sample || plan.RequestContentType != "application/json" {
				t.Fatalf("plan = %+v", plan)
			}
			if plan.checkReceipt(want["output_uri"]) != nil || plan.checkReceipt("s3://cold/runs/8/e1/output.npy") == nil {
				t.Fatal("the receipt check does not compare the URI")
			}
		})
	}
}
