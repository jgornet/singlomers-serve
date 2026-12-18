package httpapi

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/sanity"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func (s *HTTPServer) handleListRuns(w http.ResponseWriter, r *http.Request) {
	rows, err := s.store.Pool().Query(r.Context(), `
		SELECT r.id, r.sample_id, s.name, r.model, r.task, r.state, COALESCE(r.error, ''),
		       r.artifact_generation, r.created_at, r.finished_at
		FROM runs r JOIN samples s ON s.id = r.sample_id
		ORDER BY r.id DESC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id int64
		var sampleID, sampleName, model, task, state, errMsg, gen string
		var createdAt time.Time
		var finishedAt *time.Time
		if err := rows.Scan(&id, &sampleID, &sampleName, &model, &task, &state, &errMsg, &gen, &createdAt, &finishedAt); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		out = append(out, map[string]any{
			"id": id, "sample_id": sampleID, "sample_name": sampleName, "model": model, "task": task,
			"state": state, "error": errMsg, "artifact_generation": gen, "created_at": createdAt, "finished_at": finishedAt,
		})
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
	argsJSON, _ := json.Marshal(body.Arguments)
	inputJSON, _ := json.Marshal(body.Input)
	var actorID *int64
	if u := userFromCtx(r.Context()); u != nil {
		actorID = &u.ID
	}
	var runID int64
	err := s.store.Pool().QueryRow(r.Context(), `
		INSERT INTO runs (sample_id, model, task, arguments, input, state, classifier_id, created_by_user_id)
		VALUES ($1, $2, $3, $4, $5, 'queued', $6, $7)
		RETURNING id`, body.SampleID, body.Model, body.Task, argsJSON, inputJSON, body.ClassifierID, actorID).Scan(&runID)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	s.wake()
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
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	var gen string
	if err := s.store.Pool().QueryRow(r.Context(), `SELECT artifact_generation FROM samples WHERE id = $1`, body.SampleID).Scan(&gen); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown sample")
		return
	}
	man, err := s.obj.ReadSampleManifest(r.Context(), gen)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "sample manifest unavailable")
		return
	}
	rep := sanity.CheckRun(man, sanity.ModelInfo{Name: body.Model, Spatial: true}, sanity.RunCheckRequest{
		Task: body.Task, GeneKey: body.GeneKey, CoordinatesKey: body.CoordinatesKey,
		SampleKey: body.SampleKey, Clamps: body.Clamps,
	})
	writeJSON(w, http.StatusOK, rep)
}

func (s *HTTPServer) handleGetRun(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid run id")
		return
	}
	var sampleID, model, task, state, errMsg, gen string
	var createdAt time.Time
	var finishedAt *time.Time
	err = s.store.Pool().QueryRow(r.Context(), `
		SELECT sample_id, model, task, state, COALESCE(error,''), artifact_generation, created_at, finished_at
		FROM runs WHERE id = $1`, id).Scan(&sampleID, &model, &task, &state, &errMsg, &gen, &createdAt, &finishedAt)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": id, "sample_id": sampleID, "model": model, "task": task, "state": state,
		"error": errMsg, "artifact_generation": gen, "created_at": createdAt, "finished_at": finishedAt,
	})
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

func (s *HTTPServer) handleRunColumn(w http.ResponseWriter, r *http.Request) {
	in, err := s.loadRunExportInput(r)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown run")
		return
	}
	man, err := s.obj.ReadGenerationManifest(r.Context(), in.ArtifactGeneration)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "manifest unavailable")
		return
	}
	key := man.Files[r.PathValue("name")+".bin"]
	if key == "" {
		key = man.Files[r.PathValue("name")]
	}
	raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), key)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "column missing")
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	_, _ = w.Write(raw)
}
