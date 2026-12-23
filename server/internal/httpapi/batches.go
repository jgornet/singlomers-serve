package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/sanity"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func (s *HTTPServer) queryBatches(ctx context.Context, where string, args ...any) ([]map[string]any, error) {
	rows, err := s.store.Pool().Query(ctx, `
		SELECT id, name, model, task, classifier_id, arguments, input_policy, state, total_runs,
		       artifact_generation, derive_seconds, COALESCE(error, ''), created_at, finished_at
		FROM batches `+where+` ORDER BY id DESC`, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id int64
		var name, model, task, state, gen, errMsg string
		var clfID *string
		var argsRaw, polRaw []byte
		var total int
		var derSec *float64
		var ca time.Time
		var fa *time.Time
		if err := rows.Scan(&id, &name, &model, &task, &clfID, &argsRaw, &polRaw, &state, &total, &gen, &derSec, &errMsg, &ca, &fa); err != nil {
			return nil, err
		}
		argsMap := map[string]any{}
		_ = json.Unmarshal(argsRaw, &argsMap)
		polMap := map[string]any{}
		_ = json.Unmarshal(polRaw, &polMap)
		members, _ := s.queryRuns(ctx, `WHERE r.batch_id = $1`, id)
		var doneN, failN, cancelN int
		for _, m := range members {
			switch m["state"] {
			case "done":
				doneN++
			case "failed":
				failN++
			case "cancelled":
				cancelN++
			}
		}
		var errVal any
		if errMsg != "" {
			errVal = errMsg
		}
		out = append(out, map[string]any{
			"id": id, "name": name, "model": model, "task": task, "classifier_id": clfID,
			"arguments": argsMap, "input_policy": polMap, "state": state, "total_runs": total,
			"done_runs": doneN, "failed_runs": failN, "cancelled_runs": cancelN,
			"derive_seconds": derSec, "error": errVal, "artifact_generation": gen,
			"created_at": ca, "finished_at": fa, "runs": members,
		})
	}
	return out, rows.Err()
}

func (s *HTTPServer) handleListBatches(w http.ResponseWriter, r *http.Request) {
	where := ""
	if r.URL.Query().Get("active") == "1" {
		where = `WHERE state NOT IN ('done', 'failed', 'cancelled')`
	}
	out, err := s.queryBatches(r.Context(), where)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, out)
}

// batchRequest is the body of POST /api/batches and POST /api/batches/check. It names its samples with members, which
// have 1 input each, or with sample_ids and 1 input_policy for all.
type batchRequest struct {
	Name         string         `json:"name"`
	Model        string         `json:"model"`
	Task         string         `json:"task"`
	ClassifierID *string        `json:"classifier_id"`
	Arguments    map[string]any `json:"arguments"`
	InputPolicy  map[string]any `json:"input_policy"`
	SampleIDs    []string       `json:"sample_ids"`
	Members      []struct {
		SampleID string         `json:"sample_id"`
		Input    map[string]any `json:"input"`
	} `json:"members"`
}

// batchMember is 1 sample of a batch with the input keys of its run.
type batchMember struct {
	sample   admissionSample
	manifest *storage.SampleManifest
	input    map[string]any
}

// admittedBatch is a batch request whose samples and classifier are known.
type admittedBatch struct {
	batchRequest
	classifierID *string
	classes      int
	members      []batchMember
}

func (s *HTTPServer) readBatchRequest(r *http.Request) (admittedBatch, error) {
	var out admittedBatch
	if err := json.NewDecoder(r.Body).Decode(&out.batchRequest); err != nil {
		return out, refuse(http.StatusBadRequest, "invalid json")
	}
	if out.Arguments == nil {
		out.Arguments = map[string]any{}
	}
	if out.InputPolicy == nil {
		out.InputPolicy = map[string]any{}
	}
	var err error
	if out.classifierID, out.classes, err = s.checkRequest(r.Context(), out.Model, out.Task, out.ClassifierID); err != nil {
		return out, err
	}
	ids, inputs := out.SampleIDs, make([]map[string]any, len(out.SampleIDs))
	if len(out.Members) > 0 {
		if len(out.SampleIDs) > 0 {
			return out, refuse(http.StatusBadRequest, "send members or sample_ids, not both")
		}
		for _, m := range out.Members {
			ids, inputs = append(ids, m.SampleID), append(inputs, m.Input)
		}
	}
	samples, err := s.loadAdmissionSamples(r.Context(), ids)
	if err != nil {
		return out, err
	}
	for i, sample := range samples {
		input := inputs[i]
		if input == nil {
			input = out.InputPolicy
		}
		man := s.sampleManifest(r.Context(), sample)
		out.members = append(out.members, batchMember{sample: sample, manifest: man, input: resolveInput(sample, man, input)})
	}
	return out, nil
}

func (s *HTTPServer) handleCreateBatch(w http.ResponseWriter, r *http.Request) {
	body, err := s.readBatchRequest(r)
	if err != nil {
		writeAdmissionError(w, err)
		return
	}
	for _, m := range body.members {
		if err := admitSamples(body.Task, []admissionSample{m.sample}); err != nil {
			writeAdmissionError(w, err)
			return
		}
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
		INSERT INTO batches (name, model, task, classifier_id, arguments, input_policy, state, total_runs, turn, created_by_user_id)
		VALUES ($1, $2, $3, $4, $5, $6, 'queued', $7, 0, $8) RETURNING id`,
		body.Name, body.Model, body.Task, body.classifierID, argsJSON, polJSON, len(body.members), actorID).Scan(&batchID); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	for i, m := range body.members {
		inJSON, _ := json.Marshal(m.input)
		if _, err := tx.Exec(r.Context(), `
			INSERT INTO runs (sample_id, batch_id, batch_order, model, task, classifier_id, arguments, input, state, created_by_user_id)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 'queued', $9)`,
			m.sample.ID, batchID, i, body.Model, body.Task, body.classifierID, argsJSON, inJSON, actorID); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
	}
	if err := tx.Commit(r.Context()); err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.wake()
	if out, err := s.queryBatches(r.Context(), `WHERE id = $1`, batchID); err == nil && len(out) == 1 {
		writeJSON(w, http.StatusCreated, out[0]) // the UI puts this row in its list
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"id": batchID, "state": "queued"})
}

// checkBatchMember is 1 item of the batch check. It reads the sample row and the manifest, and no part of X.
func checkBatchMember(body admittedBatch, m batchMember, steps int) (map[string]any, bool) {
	text := func(key string) string { value, _ := m.input[key].(string); return value }
	report := sanity.SanityReport{Passed: true}
	if m.manifest != nil {
		report = checkRunInput(m.sample, *m.manifest, body.Model, body.Task, sanity.RunCheckRequest{
			GeneKey: text("gene_key"), CoordinatesKey: text("coordinates_key"), SampleKey: text("sample_key"),
		})
	} else {
		report.Add(sanity.CheckItem{Name: "sample_manifest", Status: sanity.StatusFail, Message: "sample manifest unavailable"})
		report.Add(sanity.CheckCells(body.Task, m.sample.Cells))
	}
	form := sanity.RequestForm(body.Task, m.sample.Bytes)
	if form == "" {
		report.Add(sanity.CheckItem{
			Name: "no_request_form", Status: sanity.StatusFail,
			Message: fmt.Sprintf("the sample has %d bytes, and the limit of a request is %d", m.sample.Bytes, int64(sanity.MaxURIBytes)),
		})
	}
	findings := []sanity.CheckItem{} // the form of a batch lists only what needs an action
	for _, item := range report.Checks {
		if item.Status != sanity.StatusPass {
			findings = append(findings, item)
		}
	}
	item := map[string]any{
		"sample_id": m.sample.ID, "sample_name": m.sample.Name, "cells": m.sample.Cells, "genes": m.sample.Genes,
		"resolved_input": m.input, "form": nil, "estimated_bytes": m.sample.Bytes,
		"estimated_output_bytes": estimatedOutputBytes(body.Task, m.sample, body.classes, steps),
		"clamps":                 nil, "action": nil, "passed": report.Passed, "checks": findings,
	}
	if form != "" {
		item["form"] = form
	}
	return item, report.Passed
}

func (s *HTTPServer) handleCheckBatch(w http.ResponseWriter, r *http.Request) {
	body, err := s.readBatchRequest(r)
	if err != nil {
		writeAdmissionError(w, err)
		return
	}
	steps, _ := strconv.Atoi(fmt.Sprint(body.Arguments["num_steps"]))
	items := make([]map[string]any, 0, len(body.members))
	var cells, bodyRuns, uriRuns, blocked, warned int
	var requestBytes, outputBytes int64
	for _, m := range body.members {
		item, passed := checkBatchMember(body, m, steps)
		items = append(items, item)
		cells += m.sample.Cells
		requestBytes += m.sample.Bytes
		outputBytes += item["estimated_output_bytes"].(int64)
		switch item["form"] {
		case "body":
			bodyRuns++
		case "uri":
			uriRuns++
		}
		if !passed {
			blocked++
		} else if len(item["checks"].([]sanity.CheckItem)) > 0 {
			warned++
		}
	}
	used, err := s.store.TotalStorageBytes(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	checks := []sanity.CheckItem{}
	if used+outputBytes > s.cfg.MaxDataBytes {
		checks = append(checks, sanity.CheckItem{
			Name: "data_dir_too_small", Status: sanity.StatusFail,
			Message: fmt.Sprintf("the batch writes about %d bytes, and the storage budget has %d bytes free",
				outputBytes, max(0, s.cfg.MaxDataBytes-used)),
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"passed": blocked == 0 && len(checks) == 0,
		"items":  items,
		"totals": map[string]any{
			"samples": len(items), "cells": cells,
			"estimated_request_bytes": requestBytes, "estimated_output_bytes": outputBytes,
			"used_bytes": used, "max_data_bytes": s.cfg.MaxDataBytes,
			"body_runs": bodyRuns, "uri_runs": uriRuns,
			"blocked_samples": blocked, "warning_samples": warned, "checks": checks,
		},
	})
}

func (s *HTTPServer) handleGetBatch(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	out, err := s.queryBatches(r.Context(), `WHERE id = $1`, id)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if len(out) == 0 {
		writeJSONError(w, http.StatusNotFound, "unknown batch")
		return
	}
	writeJSON(w, http.StatusOK, out[0])
}

func (s *HTTPServer) handleBatchView(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	var gen string
	if err := s.store.Pool().QueryRow(r.Context(), `SELECT artifact_generation FROM batches WHERE id = $1`, id).Scan(&gen); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown batch")
		return
	}
	man, err := s.obj.ReadGenerationManifest(r.Context(), gen)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "batch manifest unavailable")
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

func (s *HTTPServer) handleBatchColumn(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	var gen string
	if err := s.store.Pool().QueryRow(r.Context(), `SELECT artifact_generation FROM batches WHERE id = $1`, id).Scan(&gen); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown batch")
		return
	}
	man, err := s.obj.ReadGenerationManifest(r.Context(), gen)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "batch manifest unavailable")
		return
	}
	name := r.PathValue("name")
	for _, cand := range []string{name + ".bin", "columns/" + name + ".bin", name, "columns/" + name} {
		if key := man.Files[cand]; key != "" {
			if raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), key); err == nil {
				w.Header().Set("Content-Type", "application/octet-stream")
				_, _ = w.Write(raw)
				return
			}
		}
	}
	writeJSONError(w, http.StatusNotFound, "column missing")
}

func (s *HTTPServer) handleBatchSummaryCSV(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid batch id")
		return
	}
	members, err := s.queryRuns(r.Context(), `WHERE r.batch_id = $1`, id)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	w.Header().Set("Content-Type", "text/csv; charset=utf-8")
	_, _ = fmt.Fprintln(w, "run_id,sample_id,sample_name,state,cells")
	for _, m := range members {
		_, _ = fmt.Fprintf(w, "%v,%v,%q,%v,%v\n", m["id"], m["sample_id"], m["sample_name"], m["state"], m["cells"])
	}
}

func (s *HTTPServer) handleBatchTableCSV(w http.ResponseWriter, r *http.Request) {
	s.handleBatchSummaryCSV(w, r)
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
		specBytes, err := s.store.DeriveBatchSpec(r.Context(), s.store.Pool(), id)
		if err != nil {
			writeStoreError(w, err)
			return
		}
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
	resolution, ok := readResolution(w, r)
	if !ok {
		return
	}
	specBytes, err := s.store.BatchReclusterSpec(r.Context(), id, resolution)
	if err != nil {
		writeStoreError(w, err)
		return
	}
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
		specBytes, err := s.store.BatchAnnotatedSpec(r.Context(), id, dedupe)
		if err != nil {
			writeStoreError(w, err)
			return
		}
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
