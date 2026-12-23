package httpapi

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/sanity"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func (s *HTTPServer) queryRuns(ctx context.Context, where string, args ...any) ([]map[string]any, error) {
	q := `
		SELECT r.id, r.sample_id, s.name, r.batch_id, r.batch_order, r.model, r.task,
		       r.arguments, r.input, r.state, r.status, COALESCE(r.error, ''),
		       r.cells, r.request_bytes, r.output_bytes, r.wait_seconds, r.request_seconds, r.derive_seconds,
		       r.classifier_id, r.artifact_generation, r.created_at, r.finished_at
		FROM runs r JOIN samples s ON s.id = r.sample_id ` + where + ` ORDER BY r.id DESC`
	rows, err := s.store.Pool().Query(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id int64
		var sampleID, sampleName, model, task, state, errMsg, gen string
		var argsRaw, inpRaw []byte
		var batchID, reqBytes, outBytes *int64
		var batchOrder, status, cells *int
		var waitSec float64
		var reqSec, derSec *float64
		var clfID *string
		var createdAt time.Time
		var finishedAt *time.Time
		if err := rows.Scan(
			&id, &sampleID, &sampleName, &batchID, &batchOrder, &model, &task,
			&argsRaw, &inpRaw, &state, &status, &errMsg,
			&cells, &reqBytes, &outBytes, &waitSec, &reqSec, &derSec,
			&clfID, &gen, &createdAt, &finishedAt,
		); err != nil {
			return nil, err
		}
		argsMap := map[string]any{}
		_ = json.Unmarshal(argsRaw, &argsMap)
		inpMap := map[string]any{}
		_ = json.Unmarshal(inpRaw, &inpMap)
		var errVal any
		if errMsg != "" {
			errVal = errMsg
		}
		out = append(out, map[string]any{
			"id": id, "sample_id": sampleID, "sample_name": sampleName,
			"batch_id": batchID, "batch_order": batchOrder,
			"model": model, "task": task, "arguments": argsMap, "input": inpMap,
			"state": state, "status": status, "error": errVal,
			"cells": cells, "request_bytes": reqBytes, "output_bytes": outBytes,
			"wait_seconds": waitSec, "request_seconds": reqSec, "derive_seconds": derSec,
			"classifier_id": clfID, "artifact_generation": gen,
			"created_at": createdAt, "finished_at": finishedAt,
		})
	}
	return out, rows.Err()
}

func (s *HTTPServer) handleListRuns(w http.ResponseWriter, r *http.Request) {
	where := ""
	if r.URL.Query().Get("active") == "1" {
		where = `WHERE r.state NOT IN ('done', 'failed', 'cancelled')`
	}
	out, err := s.queryRuns(r.Context(), where)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *HTTPServer) handleCreateRun(w http.ResponseWriter, r *http.Request) {
	var body struct {
		SampleID     string         `json:"sample_id"`
		Model        string         `json:"model"`
		Task         string         `json:"task"`
		Arguments    map[string]any `json:"arguments"`
		Input        map[string]any `json:"input"`
		ClassifierID *string        `json:"classifier_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	if body.Arguments == nil {
		body.Arguments = map[string]any{}
	}
	if body.Input == nil {
		body.Input = map[string]any{"gene_key": "index", "coordinates_key": "spatial"}
	}
	classifierID, _, err := s.checkRequest(r.Context(), body.Model, body.Task, body.ClassifierID)
	if err != nil {
		writeAdmissionError(w, err)
		return
	}
	samples, err := s.loadAdmissionSamples(r.Context(), []string{body.SampleID})
	if err == nil {
		err = admitSamples(body.Task, samples)
	}
	if err != nil {
		writeAdmissionError(w, err)
		return
	}
	body.Input = resolveInput(samples[0], s.sampleManifest(r.Context(), samples[0]), body.Input)
	argsJSON, _ := json.Marshal(body.Arguments)
	inputJSON, _ := json.Marshal(body.Input)
	var actorID *int64
	if u := userFromCtx(r.Context()); u != nil {
		actorID = &u.ID
	}
	var runID int64
	err = s.store.Pool().QueryRow(r.Context(), `
		INSERT INTO runs (sample_id, model, task, arguments, input, state, classifier_id, created_by_user_id)
		VALUES ($1, $2, $3, $4, $5, 'queued', $6, $7)
		RETURNING id`, body.SampleID, body.Model, body.Task, argsJSON, inputJSON, classifierID, actorID).Scan(&runID)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	s.wake()
	if out, err := s.queryRuns(r.Context(), `WHERE r.id = $1`, runID); err == nil && len(out) == 1 {
		writeJSON(w, http.StatusCreated, out[0]) // the UI puts this row in its list
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"id": runID, "state": "queued"})
}

func (s *HTTPServer) handleCheckRun(w http.ResponseWriter, r *http.Request) {
	var body struct {
		SampleID       string             `json:"sample_id"`
		Model          string             `json:"model"`
		Task           string             `json:"task"`
		GeneKey        string             `json:"gene_key"`
		CoordinatesKey string             `json:"coordinates_key"`
		SampleKey      string             `json:"sample_key"`
		Clamps         map[string]float64 `json:"clamps"`
		Input          struct {           // the shape of POST /api/runs, which the UI and the MCP tools send
			GeneKey        string `json:"gene_key"`
			CoordinatesKey string `json:"coordinates_key"`
			SampleKey      string `json:"sample_key"`
		} `json:"input"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	samples, err := s.loadAdmissionSamples(r.Context(), []string{body.SampleID})
	if err != nil {
		writeAdmissionError(w, err)
		return
	}
	man, err := s.obj.ReadSampleManifest(r.Context(), samples[0].Generation)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "sample manifest unavailable")
		return
	}
	writeJSON(w, http.StatusOK, checkRunInput(samples[0], man, body.Model, body.Task, sanity.RunCheckRequest{
		GeneKey:        cmp.Or(body.GeneKey, body.Input.GeneKey),
		CoordinatesKey: cmp.Or(body.CoordinatesKey, body.Input.CoordinatesKey),
		SampleKey:      cmp.Or(body.SampleKey, body.Input.SampleKey),
		Clamps:         body.Clamps,
	}))
}

func (s *HTTPServer) handleGetRun(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	out, err := s.queryRuns(r.Context(), `WHERE r.id = $1`, id)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if len(out) == 0 {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	writeJSON(w, http.StatusOK, out[0])
}

func (s *HTTPServer) handleDeleteRun(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	k8sNames, err := s.store.DeleteRunTx(r.Context(), id)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": id, "cancelled_jobs": k8sNames})
}

func (s *HTTPServer) handleCancelRun(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	k8sNames, err := s.store.CancelRunTx(r.Context(), id)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "state": "cancelled", "cancelled_jobs": k8sNames})
}

func (s *HTTPServer) handleRetryRun(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	job, queued, err := s.store.RetryRunTx(r.Context(), id)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	if queued {
		writeJSON(w, http.StatusOK, map[string]any{"id": id, "state": "queued"})
		return
	}
	writeJSON(w, http.StatusAccepted, map[string]any{"id": id, "state": "deriving", "job_id": job.ID.String()})
}

// readResolution reads the body {"resolution": <number>} of a recluster request. No other field enters a job spec.
func readResolution(w http.ResponseWriter, r *http.Request) (float64, bool) {
	var body struct {
		Resolution *float64 `json:"resolution"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.Resolution == nil {
		writeJSONError(w, http.StatusBadRequest, `the body is {"resolution": <number>}`)
		return 0, false
	}
	return *body.Resolution, true
}

func (s *HTTPServer) handleReclusterRun(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	resolution, ok := readResolution(w, r)
	if !ok {
		return
	}
	specBytes, err := s.store.ReclusterSpec(r.Context(), id, resolution)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	job, _, err := s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
		Kind: "recluster", Lane: "interactive", RefType: "run", RefID: strconv.FormatInt(id, 10), Spec: specBytes,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	writeJSON(w, http.StatusAccepted, map[string]any{"job_id": job.ID.String(), "state": job.State})
}

func (s *HTTPServer) handleDownloadRunAnnotated(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	var runGen, batchGen string
	err = s.store.Pool().QueryRow(r.Context(), `
		SELECT r.artifact_generation, COALESCE(b.artifact_generation, '')
		FROM runs r LEFT JOIN batches b ON b.id = r.batch_id
		WHERE r.id = $1`, id).Scan(&runGen, &batchGen)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	dedupe := fmt.Sprintf("run:%d:%s:%s", id, runGen, batchGen)
	var existingKey string
	if err := s.store.Pool().QueryRow(r.Context(), `SELECT object_key FROM annotated_exports WHERE dedupe_key = $1`, dedupe).Scan(&existingKey); err == nil && existingKey != "" {
		u, err := s.obj.PresignDownload(r.Context(), existingKey, 15*time.Minute)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"download_url": u, "ready": true})
		return
	}
	specBytes, err := s.store.AnnotatedSpec(r.Context(), id, batchGen, dedupe)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	job, _, err := s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
		Kind: "annotated", Lane: "interactive", RefType: "run", RefID: strconv.FormatInt(id, 10),
		DedupeKey: &dedupe, Spec: specBytes,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	writeJSON(w, http.StatusAccepted, map[string]any{"job_id": job.ID.String(), "state": job.State})
}

func (s *HTTPServer) loadRunExportInput(r *http.Request) (export.RunExportInput, error) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		return export.RunExportInput{}, store.ErrNotFound
	}
	var in export.RunExportInput
	in.RunID = id
	err = s.store.Pool().QueryRow(r.Context(), `
		SELECT r.state, r.model, r.task, r.artifact_generation, s.name, s.artifact_generation,
		       COALESCE(r.input->>'coordinates_key', ''), COALESCE(r.input->>'sample_key', '')
		FROM runs r JOIN samples s ON s.id = r.sample_id WHERE r.id = $1`, id).Scan(
		&in.State, &in.Model, &in.Task, &in.ArtifactGeneration, &in.SampleName, &in.SampleArtifactGeneration,
		&in.CoordinatesKey, &in.SampleKey)
	return in, err
}

// loadDoneRun reads a run in the state done. Another run has its answer already: 404.
func (s *HTTPServer) loadDoneRun(w http.ResponseWriter, r *http.Request) (export.RunExportInput, bool) {
	in, err := s.loadRunExportInput(r)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return in, false
	}
	if in.State != "done" {
		writeJSONError(w, http.StatusNotFound, fmt.Sprintf("no run %d in the state done", in.RunID))
		return in, false
	}
	return in, true
}

func (s *HTTPServer) handleRunTableCSV(w http.ResponseWriter, r *http.Request) {
	in, ok := s.loadDoneRun(w, r)
	if !ok {
		return
	}
	step, ok := readStep(w, r)
	if !ok {
		return
	}
	streamExport(w, "text/csv; charset=utf-8", export.DownloadName(in.SampleName, in.Task, in.RunID, "csv"), func(out io.Writer) error {
		return export.StreamRunTableCSV(r.Context(), out, s.store, s.obj, in, step)
	})
}

func (s *HTTPServer) handleRunCompare(w http.ResponseWriter, r *http.Request) {
	in, err := s.loadRunExportInput(r)
	if err != nil || in.State != "done" || in.Task != "classification" {
		writeJSONError(w, http.StatusNotFound, "no classification run "+r.PathValue("id")+" in the state done")
		return
	}
	obs := r.URL.Query().Get("obs")
	out, err := export.CompareRun(r.Context(), s.store, s.obj, in, obs)
	writeComparison(w, obs, out, err)
}

func (s *HTTPServer) handleRunRecordsJSONL(w http.ResponseWriter, r *http.Request) {
	in, ok := s.loadDoneRun(w, r)
	if !ok {
		return
	}
	q, err := export.ParseRecordQuery(r.URL.Query())
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	streamExport(w, "application/x-ndjson", "", func(out io.Writer) error {
		return export.StreamRunRecordsJSONL(r.Context(), out, s.store, s.obj, in, q)
	})
}

func (s *HTTPServer) handleRunReportMD(w http.ResponseWriter, r *http.Request) {
	in, ok := s.loadDoneRun(w, r)
	if !ok {
		return
	}
	streamExport(w, "text/markdown; charset=utf-8", "", func(out io.Writer) error {
		return export.WriteRunReportMD(r.Context(), out, s.store, s.obj, in)
	})
}

func (s *HTTPServer) handleRunView(w http.ResponseWriter, r *http.Request) {
	in, err := s.loadRunExportInput(r)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	man, err := s.obj.ReadGenerationManifest(r.Context(), in.ArtifactGeneration)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "view unavailable")
		return
	}
	raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), man.Files["view.json"])
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "view.json missing")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(raw)
}

func (s *HTTPServer) handleRunAgent(w http.ResponseWriter, r *http.Request) {
	in, err := s.loadRunExportInput(r)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	man, err := s.obj.ReadGenerationManifest(r.Context(), in.ArtifactGeneration)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "agent digest unavailable")
		return
	}
	raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), man.Files["agent.json"])
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "agent.json missing")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(raw)
}

func (s *HTTPServer) handleDownloadRunOutput(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	var task, outKey string
	err = s.store.Pool().QueryRow(r.Context(), `SELECT task, COALESCE(output_key, '') FROM runs WHERE id = $1`, id).Scan(&task, &outKey)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	outKey = store.OutputObjectKey(id, task, &outKey)
	u, err := s.obj.PresignDownload(r.Context(), outKey, 15*time.Minute)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	http.Redirect(w, r, u, http.StatusFound)
}

func (s *HTTPServer) handleRunColumn(w http.ResponseWriter, r *http.Request) {
	in, err := s.loadRunExportInput(r)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	raw, err := export.RunColumn(r.Context(), s.obj, in, r.PathValue("name"))
	writeColumn(w, raw, err)
}

func writeColumn(w http.ResponseWriter, raw []byte, err error) {
	switch {
	case errors.Is(err, export.ErrNoColumn) || errors.Is(err, storage.ErrObjectNotFound):
		writeJSONError(w, http.StatusNotFound, "column missing")
	case err != nil:
		writeJSONError(w, http.StatusBadGateway, "the column cannot be read: "+err.Error())
	default:
		w.Header().Set("Content-Type", "application/octet-stream")
		_, _ = w.Write(raw)
	}
}
