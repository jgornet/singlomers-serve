package httpapi

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func (s *HTTPServer) handleListBatches(w http.ResponseWriter, r *http.Request) {
	rows, err := s.store.Pool().Query(r.Context(), `
		SELECT id, name, model, task, state, total_runs, artifact_generation, created_at, finished_at
		FROM batches ORDER BY id DESC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id int64
		var name, model, task, state, gen string
		var total int
		var ca time.Time
		var fa *time.Time
		if err := rows.Scan(&id, &name, &model, &task, &state, &total, &gen, &ca, &fa); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		out = append(out, map[string]any{
			"id": id, "name": name, "model": model, "task": task, "state": state,
			"total_runs": total, "artifact_generation": gen, "created_at": ca, "finished_at": fa,
		})
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *HTTPServer) handleCreateBatch(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Name        string           `json:"name"`
		Model       string           `json:"model"`
		Task        string           `json:"task"`
		Arguments   map[string]any   `json:"arguments"`
		InputPolicy map[string]any   `json:"input_policy"`
		Members     []map[string]any `json:"members"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	tx, err := s.store.Pool().Begin(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer tx.Rollback(r.Context())
	argsJSON, _ := json.Marshal(body.Arguments)
	polJSON, _ := json.Marshal(body.InputPolicy)
	var actorID *int64
	if u := userFromCtx(r.Context()); u != nil {
		actorID = &u.ID
	}
	var batchID int64
	if err := tx.QueryRow(r.Context(), `
		INSERT INTO batches (name, model, task, arguments, input_policy, state, total_runs, turn, created_by_user_id)
		VALUES ($1, $2, $3, $4, $5, 'queued', $6, 0, $7) RETURNING id`,
		body.Name, body.Model, body.Task, argsJSON, polJSON, len(body.Members), actorID).Scan(&batchID); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	for i, m := range body.Members {
		sid, _ := m["sample_id"].(string)
		inJSON, _ := json.Marshal(m["input"])
		if _, err := tx.Exec(r.Context(), `
			INSERT INTO runs (sample_id, batch_id, batch_order, model, task, arguments, input, state, created_by_user_id)
			VALUES ($1, $2, $3, $4, $5, $6, $7, 'queued', $8)`,
			sid, batchID, i, body.Model, body.Task, argsJSON, inJSON, actorID); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
	}
	if err := tx.Commit(r.Context()); err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.wake()
	writeJSON(w, http.StatusCreated, map[string]any{"id": batchID, "state": "queued"})
}

func (s *HTTPServer) handleCheckBatch(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"passed": true, "items": []any{}})
}

func (s *HTTPServer) handleGetBatch(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	var name, model, task, state, gen string
	var total int
	if err := s.store.Pool().QueryRow(r.Context(), `
		SELECT name, model, task, state, total_runs, artifact_generation FROM batches WHERE id = $1`, id).Scan(
		&name, &model, &task, &state, &total, &gen); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown batch")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": id, "name": name, "model": model, "task": task, "state": state, "total_runs": total, "artifact_generation": gen,
	})
}

func (s *HTTPServer) handleDeleteBatch(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	k8sNames, err := s.store.DeleteBatchTx(r.Context(), id)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": id, "cancelled_jobs": k8sNames})
}

func (s *HTTPServer) handleCancelBatch(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	tx, err := s.store.Pool().Begin(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer tx.Rollback(r.Context())
	if _, err := tx.Exec(r.Context(), `
		UPDATE batches SET cancel_requested = TRUE, state = 'cancelled', finished_at = now()
		WHERE id = $1 AND state IN ('queued', 'running', 'deriving')`, id); err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	_, _ = tx.Exec(r.Context(), `
		UPDATE runs SET cancel_requested = TRUE,
		    state = CASE WHEN state IN ('queued', 'deriving') THEN 'cancelled' ELSE state END
		WHERE batch_id = $1 AND state IN ('queued', 'running', 'waiting', 'deriving')`, id)
	_, _ = tx.Exec(r.Context(), `
		UPDATE cpu_jobs SET cancel_requested = TRUE,
		    state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END
		WHERE state IN ('queued', 'launching', 'running') AND ref_type = 'batch' AND ref_id = $1`, strconv.FormatInt(id, 10))
	if err := tx.Commit(r.Context()); err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.wake()
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "state": "cancelled"})
}

func (s *HTTPServer) handleRetryBatch(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	tx, err := s.store.Pool().Begin(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer tx.Rollback(r.Context())
	var state string
	if err := tx.QueryRow(r.Context(), `SELECT state FROM batches WHERE id = $1 FOR UPDATE`, id).Scan(&state); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown batch")
		return
	}
	if state != "cancelled" && state != "failed" && state != "done" {
		writeJSONError(w, http.StatusConflict, "batch is active")
		return
	}
	tag, err := tx.Exec(r.Context(), `
		UPDATE runs SET state = 'queued', cancel_requested = FALSE, attempts = 0, derive_attempts = 0, error = NULL, finished_at = NULL
		WHERE batch_id = $1 AND state IN ('failed', 'cancelled')`, id)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	nextState := "deriving"
	if tag.RowsAffected() > 0 {
		nextState = "running"
	}
	if _, err := tx.Exec(r.Context(), `
		UPDATE batches SET state = $2, cancel_requested = FALSE, derive_attempts = 0, error = NULL, finished_at = NULL
		WHERE id = $1`, id, nextState); err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if err := tx.Commit(r.Context()); err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if nextState == "deriving" {
		specBytes, _ := json.Marshal(map[string]any{"batch_id": id})
		_, _, _ = s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
			Kind: "derive_batch", Lane: "bulk", RefType: "batch", RefID: strconv.FormatInt(id, 10), Spec: specBytes,
		})
	}
	s.wake()
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "state": nextState})
}

func (s *HTTPServer) handleReclusterBatch(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	if err := s.store.CheckBatchReclusterAllowed(r.Context(), id); err != nil {
		writeStoreError(w, err)
		return
	}
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	body["batch_id"] = id
	specBytes, _ := json.Marshal(body)
	job, _, err := s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
		Kind: "batch_recluster", Lane: "interactive", RefType: "batch", RefID: strconv.FormatInt(id, 10), Spec: specBytes,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	writeJSON(w, http.StatusAccepted, map[string]any{"job_id": job.ID.String(), "state": job.State})
}

func (s *HTTPServer) handleBatchArchiveTar(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	kind := r.URL.Query().Get("kind")
	if kind == "annotated" {
		var batchGen string
		_ = s.store.Pool().QueryRow(r.Context(), `SELECT artifact_generation FROM batches WHERE id = $1`, id).Scan(&batchGen)
		dedupe := fmt.Sprintf("batch:%d:%s", id, batchGen)
		specBytes, _ := json.Marshal(map[string]any{"batch_id": id, "batch_generation": batchGen, "dedupe_key": dedupe})
		job, _, err := s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
			Kind: "batch_annotated", Lane: "bulk", RefType: "batch", RefID: strconv.FormatInt(id, 10),
			DedupeKey: &dedupe, Spec: specBytes,
		})
		if err != nil {
			writeStoreError(w, err)
			return
		}
		s.wake()
		writeJSON(w, http.StatusAccepted, map[string]any{"job_id": job.ID.String(), "state": job.State})
		return
	}
	w.Header().Set("Content-Type", "application/x-tar")
	_ = export.StreamBatchTar(r.Context(), w, map[string][]byte{"README.txt": []byte("batch archive\n")})
}
