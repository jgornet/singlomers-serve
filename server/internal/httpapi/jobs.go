package httpapi

import (
	"encoding/json"
	"errors"
	"maps"
	"net/http"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
)

func (s *HTTPServer) handleGetJob(w http.ResponseWriter, r *http.Request) {
	jobID, err := uuid.Parse(r.PathValue("id"))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid job id")
		return
	}
	var kind, lane, state, errMsg string
	var attempt int
	var httpCode *int
	var resultRaw []byte
	var createdAt time.Time
	var finishedAt *time.Time
	err = s.store.Pool().QueryRow(r.Context(), `
		SELECT kind, lane, state, attempt, result, http_code, COALESCE(error, ''), created_at, finished_at
		FROM cpu_jobs WHERE id = $1`, jobID).Scan(
		&kind, &lane, &state, &attempt, &resultRaw, &httpCode, &errMsg, &createdAt, &finishedAt)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown job")
		return
	}

	resp := map[string]any{
		"job_id": jobID.String(), "kind": kind, "lane": lane, "state": state,
		"attempt": attempt, "created_at": createdAt, "finished_at": finishedAt,
	}
	if httpCode != nil {
		resp["http_code"] = *httpCode
	}
	if errMsg != "" {
		resp["error"] = errMsg
	}
	if len(resultRaw) > 0 {
		var parsed map[string]any
		if json.Unmarshal(resultRaw, &parsed) == nil {
			// If this is an annotated export with an object_key, mint a zero-egress Wasabi download URL.
			if key, ok := parsed["download_object_key"].(string); ok && key != "" && s.obj != nil {
				if u, err := s.obj.PresignDownload(r.Context(), key, 15*time.Minute); err == nil {
					parsed["download_url"] = u
				}
			}
			// The Sample of an upload or of Preprocess & QC: at the top level for the UI, and in "sample" for the MCP
			// tools. A deleted sample leaves the result of the worker.
			if id, _ := parsed["sample_id"].(string); id != "" && (kind == "ingest" || kind == "preprocess") {
				sample, err := s.readSample(r.Context(), id, true)
				if err != nil && !errors.Is(err, pgx.ErrNoRows) {
					writeJSONError(w, http.StatusInternalServerError, err.Error())
					return
				}
				maps.Copy(parsed, sample)
				if sample != nil {
					parsed["sample"] = sample
				}
			}
			resp["result"] = parsed
		}
	}
	writeJSON(w, http.StatusOK, resp)
}
