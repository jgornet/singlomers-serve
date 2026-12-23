package httpapi

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

const maxPreprocessBody = 1 << 20

// PreprocessRequest has the fields that a client can set. The worker checks the values of qc and normalization.
type PreprocessRequest struct {
	Name           string          `json:"name,omitempty"`
	Preset         string          `json:"preset,omitempty"`
	CoordinatesKey string          `json:"coordinates_key,omitempty"`
	GeneKey        string          `json:"gene_key,omitempty"`
	SampleKey      string          `json:"sample_key,omitempty"`
	TargetModel    string          `json:"target_model,omitempty"`
	QC             json.RawMessage `json:"qc,omitempty"`
	Normalization  json.RawMessage `json:"normalization,omitempty"`
	DryRun         bool            `json:"dry_run,omitempty"`
}

var (
	errTooManyValues = errors.New("too many values")
	rawSources       = []string{"h5ad", "xenium", "upload"} // the first Go release wrote "upload"
)

// canonicalObject gives 1 text for equal JSON objects, and nil for no value, null and {}.
func canonicalObject(name string, raw json.RawMessage) (map[string]any, json.RawMessage, error) {
	if len(raw) == 0 {
		return nil, nil, nil
	}
	var fields map[string]any
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, nil, fmt.Errorf("%s is not an object", name)
	}
	if len(fields) == 0 {
		return nil, nil, nil
	}
	canonical, err := json.Marshal(fields)
	return fields, canonical, err
}

// decodePreprocess reads the body, refuses an unknown field, and makes qc and normalization canonical. layer is the
// layer that qc selects, or "" for X.
func decodePreprocess(body io.Reader) (p PreprocessRequest, layer string, err error) {
	dec := json.NewDecoder(body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&p); err != nil {
		return p, "", err
	}
	if _, err := dec.Token(); err != io.EOF {
		return p, "", errors.New("the body is 1 JSON object")
	}
	var qc map[string]any
	if qc, p.QC, err = canonicalObject("qc", p.QC); err != nil {
		return p, "", err
	}
	if _, p.Normalization, err = canonicalObject("normalization", p.Normalization); err != nil {
		return p, "", err
	}
	if value := qc["layer"]; value != nil {
		text, ok := value.(string)
		if !ok || text == "" {
			return p, "", errors.New("qc.layer is the name of a layer, or null")
		}
		layer = text
	}
	return p, layer, nil
}

// checkPreprocessParent refuses a sample that is not raw, an unknown layer, and an X with too many stored values. The
// row does not have the size of a layer, so the worker checks a selected layer.
func checkPreprocessParent(parent store.JobSample, layer string, maxNnz int64) error {
	if !slices.Contains(rawSources, parent.Source) {
		return fmt.Errorf("%w: Preprocess & QC runs only on raw uploaded samples (h5ad or xenium)", store.ErrInvalid)
	}
	var summary struct {
		RawLayers []string `json:"raw_layers"`
		Nnz       float64  `json:"nnz"`
	}
	if err := json.Unmarshal(parent.Summary, &summary); err != nil {
		return err
	}
	if layer != "" && !slices.Contains(summary.RawLayers, layer) {
		return fmt.Errorf("%w: unknown raw layer %q; valid: %q", store.ErrInvalid, layer, summary.RawLayers)
	}
	if layer == "" && summary.Nnz > float64(maxNnz) {
		return fmt.Errorf("%w: the matrix has %.0f stored values, and the limit is %d; "+
			"run `python -m singlomers.data.preprocessing` on the file and upload its output", errTooManyValues, summary.Nnz, maxNnz)
	}
	return nil
}

// handlePreprocessSample starts a Preprocess & QC job of a raw sample. A dry run gives only the report.
func (s *HTTPServer) handlePreprocessSample(w http.ResponseWriter, r *http.Request) {
	p, layer, err := decodePreprocess(http.MaxBytesReader(w, r.Body, maxPreprocessBody))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "bad preprocess request: "+err.Error())
		return
	}
	id := r.PathValue("id")
	// A struct has 1 order of its fields, and dry_run gives the kind.
	canonical, err := json.Marshal(struct {
		SampleID string
		PreprocessRequest
	}{id, p})
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	digest := sha256.Sum256(canonical)
	job, err := s.store.EnqueuePreprocess(r.Context(), store.PreprocessParams{
		SampleID: id, TargetModel: p.TargetModel, Payload: p, MaxNnz: s.cfg.MaxPreprocessNnz, DryRun: p.DryRun,
		DedupeKey: hex.EncodeToString(digest[:]), MaxDataBytes: s.cfg.MaxDataBytes,
		Check: func(parent store.JobSample) error {
			return checkPreprocessParent(parent, layer, s.cfg.MaxPreprocessNnz)
		},
	})
	switch {
	case errors.Is(err, errTooManyValues):
		writeJSONError(w, http.StatusRequestEntityTooLarge, err.Error())
	case err != nil:
		writeStoreError(w, err)
	default:
		s.wake()
		writeJSON(w, http.StatusAccepted, map[string]any{"job_id": job.ID.String(), "state": job.State})
	}
}
