package httpapi

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"github.com/google/uuid"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

type SignRequest struct {
	Bucket     string `json:"bucket"`
	Op         string `json:"op"`
	Key        string `json:"key"`
	PartNumber int32  `json:"part_number,omitempty"`
	UploadID   string `json:"upload_id,omitempty"`
}

type CompleteMultipartRequest struct {
	Bucket   string                  `json:"bucket"`
	Key      string                  `json:"key"`
	UploadID string                  `json:"upload_id"`
	Parts    []storage.CompletedPart `json:"parts"`
}

// InternalRoutes serves cluster-only Job signing endpoints strictly on dedicated port :8081
// (singlomers-web-internal ClusterIP Service, never referenced by HTTPRoute and outside public AccessGuard).
func (s *HTTPServer) InternalRoutes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /internal/jobs/{id}/sign", s.handleSignJob)
	mux.HandleFunc("POST /internal/jobs/{id}/multipart/complete", s.handleCompleteMultipart)
	mux.HandleFunc("POST /internal/jobs/{id}/multipart/abort", s.handleAbortMultipart)
	return mux
}

func (s *HTTPServer) handleSignJob(w http.ResponseWriter, r *http.Request) {
	jobID, err := uuid.Parse(r.PathValue("id"))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid job id")
		return
	}
	token := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
	job, err := s.store.AuthenticateActiveJobToken(r.Context(), jobID, token)
	if err != nil {
		writeJSONError(w, http.StatusForbidden, "invalid or inactive job signer token")
		return
	}
	var req SignRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid sign request")
		return
	}
	signed, err := s.obj.SignJobKey(r.Context(), job, req.Bucket, req.Op, req.Key, req.PartNumber, req.UploadID)
	if err != nil {
		writeJSONError(w, http.StatusForbidden, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, signed)
}

func (s *HTTPServer) handleCompleteMultipart(w http.ResponseWriter, r *http.Request) {
	jobID, err := uuid.Parse(r.PathValue("id"))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid job id")
		return
	}
	token := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
	job, err := s.store.AuthenticateActiveJobToken(r.Context(), jobID, token)
	if err != nil {
		writeJSONError(w, http.StatusForbidden, "invalid or inactive job signer token")
		return
	}
	var req CompleteMultipartRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid multipart complete request")
		return
	}
	if err := s.obj.CompleteMultipart(r.Context(), job, req.Bucket, req.Key, req.UploadID, req.Parts); err != nil {
		writeJSONError(w, http.StatusForbidden, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *HTTPServer) handleAbortMultipart(w http.ResponseWriter, r *http.Request) {
	jobID, err := uuid.Parse(r.PathValue("id"))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid job id")
		return
	}
	token := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
	job, err := s.store.AuthenticateActiveJobToken(r.Context(), jobID, token)
	if err != nil {
		writeJSONError(w, http.StatusForbidden, "invalid or inactive job signer token")
		return
	}
	var req CompleteMultipartRequest // an abort sends no parts
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid multipart abort request")
		return
	}
	if err := s.obj.AbortMultipart(r.Context(), job, req.Bucket, req.Key, req.UploadID); err != nil {
		writeJSONError(w, http.StatusForbidden, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}
