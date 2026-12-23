package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"github.com/jackc/pgx/v5"

	"github.com/jgornet/singlomers-serve/server/internal/sanity"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

// The width of the built-in 100m weights, and the bound of the bytes of 1 simulated value (batches.py).
const (
	defaultHiddenSize        = 1024
	simulationBytesPerOutput = 8
)

// admissionError is a request that no run or batch can start from.
type admissionError struct {
	status  int
	message string
}

func (e *admissionError) Error() string { return e.message }

func refuse(status int, format string, args ...any) error {
	return &admissionError{status: status, message: fmt.Sprintf(format, args...)}
}

func writeAdmissionError(w http.ResponseWriter, err error) {
	var adm *admissionError
	if errors.As(err, &adm) {
		writeJSONError(w, adm.status, adm.message)
		return
	}
	writeStoreError(w, err)
}

// admissionSample has the columns of a sample that the checks of a run read.
type admissionSample struct {
	ID         string
	Name       string
	Bytes      int64
	Cells      int
	Genes      int
	Generation string
	Summary    struct {
		Coordinates []string `json:"coordinates"`
		GeneKey     string   `json:"gene_key"`
	}
}

// loadAdmissionSamples returns the samples in the order of ids. It refuses an empty id list, a duplicate and an
// unknown sample.
func (s *HTTPServer) loadAdmissionSamples(ctx context.Context, ids []string) ([]admissionSample, error) {
	if len(ids) == 0 {
		return nil, refuse(http.StatusBadRequest, "select at least 1 sample")
	}
	seen := make(map[string]bool, len(ids))
	for _, id := range ids {
		if seen[id] {
			return nil, refuse(http.StatusBadRequest, "sample %q is selected 2 times", id)
		}
		seen[id] = true
	}
	rows, err := s.store.Pool().Query(ctx, `
		SELECT id, name, bytes, cells, genes, artifact_generation, summary FROM samples WHERE id = ANY($1)`, ids)
	if err != nil {
		return nil, err
	}
	byID, err := pgx.CollectRows(rows, func(row pgx.CollectableRow) (admissionSample, error) {
		var out admissionSample
		var summary []byte
		if err := row.Scan(&out.ID, &out.Name, &out.Bytes, &out.Cells, &out.Genes, &out.Generation, &summary); err != nil {
			return out, err
		}
		_ = json.Unmarshal(summary, &out.Summary) // a summary with another shape gives no keys to resolve from
		return out, nil
	})
	if err != nil {
		return nil, err
	}
	out := make([]admissionSample, 0, len(ids))
	for _, id := range ids {
		i := slices.IndexFunc(byID, func(sample admissionSample) bool { return sample.ID == id })
		if i < 0 {
			return nil, refuse(http.StatusNotFound, "unknown sample %q", id)
		}
		out = append(out, byID[i])
	}
	return out, nil
}

// checkRequest validates the task and the model, and the classifier when the request has one. It returns the
// classifier id to store (nil for none) and the number of its classes.
func (s *HTTPServer) checkRequest(ctx context.Context, model, task string, classifierID *string) (*string, int, error) {
	if model == "" {
		return nil, 0, refuse(http.StatusBadRequest, "model is required")
	}
	if !slices.Contains([]string{"embedding", "simulation", "classification"}, task) {
		return nil, 0, refuse(http.StatusBadRequest, "the task is embedding, simulation, or classification, not %q", task)
	}
	if classifierID == nil || *classifierID == "" {
		return nil, 0, nil
	}
	var uri, sha string
	var classesRaw []byte
	err := s.store.Pool().QueryRow(ctx, `SELECT s3_uri, sha256, classes FROM classifiers WHERE id = $1`, *classifierID).
		Scan(&uri, &sha, &classesRaw)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, 0, refuse(http.StatusBadRequest, "unknown classifier %q", *classifierID)
	}
	if err != nil {
		return nil, 0, err
	}
	if uri == "" || sha == "" {
		return nil, 0, refuse(http.StatusBadRequest, "classifier %q has no uploaded file", *classifierID)
	}
	var classes []any
	_ = json.Unmarshal(classesRaw, &classes)
	return classifierID, len(classes), nil
}

// admitSamples is the gate of POST /api/runs and POST /api/batches: a sample that the derive step cannot finish does
// not start.
func admitSamples(task string, samples []admissionSample) error {
	for _, sample := range samples {
		if item := sanity.CheckCells(task, sample.Cells); item.Status == sanity.StatusFail {
			return refuse(http.StatusBadRequest, "sample %q: %s", sample.Name, item.Message)
		}
	}
	return nil
}

// resolveInput gives each of coordinates_key and gene_key that is absent or "auto" the key of the sample. The other
// keys of the input stay as they are.
func resolveInput(sample admissionSample, man *storage.SampleManifest, input map[string]any) map[string]any {
	out := map[string]any{"sample_key": nil}
	for key, value := range input {
		out[key] = value
	}
	auto := func(key string) bool {
		value, _ := out[key].(string)
		return value == "" || value == "auto"
	}
	if auto("coordinates_key") {
		coordinates := sample.Summary.Coordinates
		switch {
		case slices.Contains(coordinates, "spatial"):
			out["coordinates_key"] = "spatial"
		case len(coordinates) > 0:
			out["coordinates_key"] = coordinates[0]
		case man != nil:
			out["coordinates_key"] = sanity.ResolveCoordKey(*man, "")
		default:
			out["coordinates_key"] = "spatial"
		}
	}
	if auto("gene_key") {
		out["gene_key"] = "index"
		if sample.Summary.GeneKey != "" {
			out["gene_key"] = sample.Summary.GeneKey
		} else if man != nil {
			out["gene_key"] = ensemblKey(*man)
		}
	}
	if key, _ := out["sample_key"].(string); key == "" {
		out["sample_key"] = nil
	}
	return out
}

// ensemblKey is the first var column whose first 100 values are Ensembl IDs, or the index (samples.py summarize).
func ensemblKey(man storage.SampleManifest) string {
	keys := make([]string, 0, len(man.Var))
	for key := range man.Var {
		if key != "index" {
			keys = append(keys, key)
		}
	}
	slices.Sort(keys)
	for _, key := range append([]string{"index"}, keys...) {
		values := man.Var[key]
		values = values[:min(len(values), 100)]
		if len(values) > 0 && !slices.ContainsFunc(values, func(v string) bool { return !strings.HasPrefix(v, "ENS") }) {
			return key
		}
	}
	return "index"
}

// sampleManifest reads the manifest of a sample, or nil when it cannot be read.
func (s *HTTPServer) sampleManifest(ctx context.Context, sample admissionSample) *storage.SampleManifest {
	if s.obj == nil || sample.Generation == "" {
		return nil
	}
	man, err := s.obj.ReadSampleManifest(ctx, sample.Generation)
	if err != nil {
		return nil
	}
	return &man
}

// checkRunInput is the report of 1 sample for a request: the checks of the manifest and the cell count of the row.
func checkRunInput(sample admissionSample, man storage.SampleManifest, model, task string, req sanity.RunCheckRequest) sanity.SanityReport {
	req.Task = task
	report := sanity.CheckRun(man, sanity.ModelInfo{Name: model, Spatial: true}, req)
	report.Add(sanity.CheckCells(task, sample.Cells))
	return report
}

func estimatedOutputBytes(task string, sample admissionSample, classes, steps int) int64 {
	cells := int64(sample.Cells)
	switch task {
	case "embedding":
		return cells * defaultHiddenSize * 4
	case "classification":
		return cells * int64(max(classes, 1)) * 4
	default:
		return cells * int64(sample.Genes) * int64(max(steps, 1)) * simulationBytesPerOutput
	}
}
