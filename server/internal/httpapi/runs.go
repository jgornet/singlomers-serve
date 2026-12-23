package httpapi

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/sanity"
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
	specBytes, _ := json.Marshal(map[string]any{"run_id": id})
	job, err := s.store.RetryRunDeriveTx(r.Context(), id, specBytes)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	writeJSON(w, http.StatusAccepted, map[string]any{"id": id, "state": "deriving", "job_id": job.ID.String()})
}

func (s *HTTPServer) handleReclusterRun(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	var priorGen string
	if err := s.store.Pool().QueryRow(r.Context(), `SELECT artifact_generation FROM runs WHERE id = $1`, id).Scan(&priorGen); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	body["run_id"] = id
	body["prior_generation"] = priorGen
	body["pinned_generations"] = []string{priorGen}
	specBytes, _ := json.Marshal(body)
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
	specBytes, _ := json.Marshal(map[string]any{
		"run_id": id, "run_generation": runGen, "batch_generation": batchGen, "dedupe_key": dedupe,
		"pinned_generations": []string{runGen, batchGen},
	})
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
		SELECT r.model, r.task, r.artifact_generation, s.artifact_generation
		FROM runs r JOIN samples s ON s.id = r.sample_id WHERE r.id = $1`, id).Scan(
		&in.Model, &in.Task, &in.ArtifactGeneration, &in.SampleArtifactGeneration)
	return in, err
}

func (s *HTTPServer) handleRunTableCSV(w http.ResponseWriter, r *http.Request) {
	in, err := s.loadRunExportInput(r)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	w.Header().Set("Content-Type", "text/csv; charset=utf-8")
	_ = export.StreamRunTableCSV(r.Context(), w, s.store, s.obj, in)
}

func (s *HTTPServer) handleRunRecordsJSONL(w http.ResponseWriter, r *http.Request) {
	in, err := s.loadRunExportInput(r)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	w.Header().Set("Content-Type", "application/x-ndjson")
	_ = export.StreamRunRecordsJSONL(r.Context(), w, s.obj, in)
}

func (s *HTTPServer) handleRunReportMD(w http.ResponseWriter, r *http.Request) {
	in, err := s.loadRunExportInput(r)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	w.Header().Set("Content-Type", "text/markdown; charset=utf-8")
	_ = export.WriteRunReportMD(r.Context(), w, s.obj, in)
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
	if outKey == "" {
		switch task {
		case "embedding":
			outKey = fmt.Sprintf("runs/%d/output.npy", id)
		case "classification":
			outKey = fmt.Sprintf("runs/%d/output.npz", id)
		default:
			outKey = fmt.Sprintf("runs/%d/output.h5ad", id)
		}
	}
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
	name := r.PathValue("name")
	if man, err := s.obj.ReadGenerationManifest(r.Context(), in.ArtifactGeneration); err == nil {
		for _, cand := range []string{name + ".bin", "columns/" + name + ".bin", name, "columns/" + name} {
			if key := man.Files[cand]; key != "" {
				if raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), key); err == nil {
					w.Header().Set("Content-Type", "application/octet-stream")
					_, _ = w.Write(raw)
					return
				}
			}
		}
	}
	// Fall back to sample manifest for x, y, obs:<col> columns.
	if sman, err := s.obj.ReadSampleManifest(r.Context(), in.SampleArtifactGeneration); err == nil {
		if name == "x" || name == "y" {
			for _, coord := range sman.Obsm {
				key := coord.XKey
				if name == "y" {
					key = coord.YKey
				}
				if raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), key); err == nil {
					w.Header().Set("Content-Type", "application/octet-stream")
					_, _ = w.Write(raw)
					return
				}
				break
			}
		}
		if col, ok := strings.CutPrefix(name, "obs:"); ok {
			if entry, exists := sman.Obs[col]; exists {
				if raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), entry.Key); err == nil {
					w.Header().Set("Content-Type", "application/octet-stream")
					_, _ = w.Write(raw)
					return
				}
			}
		}
	}
	writeJSONError(w, http.StatusNotFound, "column missing")
}
