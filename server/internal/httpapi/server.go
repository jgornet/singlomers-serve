package httpapi

import (
	"context"
	"crypto/hmac"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"path"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/auth"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/ui"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

// DefaultMaxPreprocessNnz is the most stored values of the matrix of a Preprocess & QC job, as
// Settings.max_preprocess_nnz of the worker.
const DefaultMaxPreprocessNnz = 240_000_000

type Config struct {
	AllowedHosts           []string
	PublicURL              string
	AuthRequired           bool
	SessionSecret          string
	MaxDataBytes           int64
	MaxUploadBytes         int64 // 0 is 4 GiB
	MaxPreprocessNnz       int64 // 0 is DefaultMaxPreprocessNnz
	MaxBatchEmbeddingCells int
	MaxCPUFitCells         int
	DatasetsPrefix         string
	SmokeAdminOnly         bool
	GoogleClientID         string
	GoogleClientSecret     string
	GitHubClientID         string
	GitHubClientSecret     string
	AdminEmails            []string
	AdminGitHubLogins      []string
	MCPKey                 string
	MCPHandler             http.Handler // optional mounted /mcp, /oauth/*, /transfer/* handler
}

type contextKey int

const userCtxKey contextKey = 1

type HTTPServer struct {
	cfg      Config
	store    *store.Store
	obj      *storage.ObjectStore
	upstream *upstream.Client
	auth     *auth.Authenticator
	uiFS     fs.FS
	allowed  map[string]struct{}
	reqCount atomic.Uint64
	onWake   func()
}

func New(cfg Config, st *store.Store, obj *storage.ObjectStore, up *upstream.Client) *HTTPServer {
	allowed := make(map[string]struct{})
	for _, h := range cfg.AllowedHosts {
		if s := strings.ToLower(strings.TrimSpace(h)); s != "" {
			allowed[s] = struct{}{}
		}
	}
	for _, local := range []string{"localhost", "127.0.0.1", "::1"} {
		allowed[local] = struct{}{}
	}
	if cfg.MaxDataBytes <= 0 {
		cfg.MaxDataBytes = 50 << 30
	}
	if cfg.MaxUploadBytes <= 0 {
		cfg.MaxUploadBytes = 4 << 30
	}
	if cfg.MaxPreprocessNnz <= 0 {
		cfg.MaxPreprocessNnz = DefaultMaxPreprocessNnz
	}
	return &HTTPServer{
		cfg:      cfg,
		store:    st,
		obj:      obj,
		upstream: up,
		auth: &auth.Authenticator{
			Store:         st,
			SessionSecret: cfg.SessionSecret,
			PublicURL:     cfg.PublicURL,
			Required:      cfg.AuthRequired,
		},
		uiFS:    ui.DistFS(),
		allowed: allowed,
	}
}

func (s *HTTPServer) SetWakeHook(fn func()) { s.onWake = fn }

func (s *HTTPServer) wake() {
	if s.onWake != nil {
		s.onWake()
	}
}

func (s *HTTPServer) isAllowedHost(hostHeader string) bool {
	if len(s.allowed) == 0 {
		return true
	}
	h := strings.ToLower(strings.TrimSpace(hostHeader))
	if idx := strings.LastIndex(h, ":"); idx != -1 && !strings.Contains(h[idx:], "]") {
		h = h[:idx]
	}
	h = strings.Trim(h, "[]")
	_, ok := s.allowed[h]
	return ok
}

func isStateChanging(method string) bool {
	return method == http.MethodPost || method == http.MethodPut || method == http.MethodPatch || method == http.MethodDelete
}

func hasSafeAPICSRF(r *http.Request) bool {
	if r.Header.Get("X-Singlomers-Web") == "1" {
		return true
	}
	ct := strings.ToLower(r.Header.Get("Content-Type"))
	return strings.HasPrefix(ct, "application/json") ||
		strings.HasPrefix(ct, "application/octet-stream") ||
		strings.HasPrefix(ct, "application/x-hdf5") ||
		strings.HasPrefix(ct, "application/zip") ||
		strings.HasPrefix(ct, "application/gzip") ||
		strings.HasPrefix(ct, "application/x-tar")
}

func userFromCtx(ctx context.Context) *store.User {
	u, _ := ctx.Value(userCtxKey).(*store.User)
	return u
}

func (s *HTTPServer) AccessGuard(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.reqCount.Add(1)
		if !s.isAllowedHost(r.Host) {
			writeJSONError(w, http.StatusMisdirectedRequest, "host not allowed")
			return
		}
		// Never expose /internal/* on the public :8080 listener.
		if strings.HasPrefix(r.URL.Path, "/internal/") {
			writeJSONError(w, http.StatusNotFound, "not found")
			return
		}
		// CSRF header/content-type rule applies strictly to /api/* (allowing form-urlencoded /oauth/*).
		if strings.HasPrefix(r.URL.Path, "/api/") && isStateChanging(r.Method) && !hasSafeAPICSRF(r) {
			writeJSONError(w, http.StatusUnsupportedMediaType, "missing X-Singlomers-Web header or allowed Content-Type")
			return
		}

		// Health endpoints bypass auth & DB entirely.
		if r.URL.Path == "/live" || r.URL.Path == "/ready" || r.URL.Path == "/metrics" {
			next.ServeHTTP(w, r)
			return
		}

		var resolved *store.User
		if mcpKey := r.Header.Get("X-Singlomers-MCP-Key"); mcpKey != "" {
			host, _, _ := net.SplitHostPort(r.RemoteAddr)
			isLoopback := host == "127.0.0.1" || host == "::1" || host == "localhost"
			if s.cfg.MCPKey == "" || !isLoopback || !hmac.Equal([]byte(mcpKey), []byte(s.cfg.MCPKey)) {
				writeJSONError(w, http.StatusForbidden, "the MCP key header is not accepted")
				return
			}
			uid, err := strconv.ParseInt(r.Header.Get("X-Singlomers-MCP-User"), 10, 64)
			if err != nil {
				writeJSONError(w, http.StatusForbidden, "the user of this agent does not exist")
				return
			}
			u, err := s.store.ResolveActiveUser(r.Context(), uid, "")
			if errors.Is(err, store.ErrUserRevoked) || errors.Is(err, store.ErrNotFound) {
				w.Header().Set("X-Singlomers-User", "revoked") // the agent server deletes all grants of the user
				message := "your account access has been revoked"
				if errors.Is(err, store.ErrNotFound) {
					message = "the user of this agent does not exist"
				}
				writeJSONError(w, http.StatusForbidden, message)
				return
			}
			if err != nil { // no header: a short fault of the database must not delete a grant
				writeJSONError(w, http.StatusServiceUnavailable, "the user of this agent cannot be read, try again")
				return
			}
			resolved = &u
		} else if s.auth != nil {
			u, err := s.auth.ResolveSession(r.Context(), r)
			if errors.Is(err, store.ErrUserRevoked) {
				writeJSONError(w, http.StatusForbidden, "your account access has been revoked")
				return
			}
			resolved = u
		}
		if resolved != nil {
			r = r.WithContext(context.WithValue(r.Context(), userCtxKey, resolved))
		}

		// --smoke-admin-only rejects non-admin state-changing requests across /api/*, /mcp, /oauth/*, /transfer/*.
		if s.cfg.SmokeAdminOnly && isStateChanging(r.Method) &&
			(strings.HasPrefix(r.URL.Path, "/api/") || strings.HasPrefix(r.URL.Path, "/mcp") ||
				strings.HasPrefix(r.URL.Path, "/oauth/") || strings.HasPrefix(r.URL.Path, "/transfer/")) {
			if resolved == nil || !resolved.IsAdmin {
				writeJSONError(w, http.StatusServiceUnavailable, "maintenance smoke test in progress")
				return
			}
		}

		if s.cfg.AuthRequired && strings.HasPrefix(r.URL.Path, "/api/") && r.URL.Path != "/api/auth/me" && resolved == nil {
			writeJSONError(w, http.StatusUnauthorized, "authentication required")
			return
		}

		next.ServeHTTP(w, r)
	})
}

func (s *HTTPServer) Routes() http.Handler {
	mux := http.NewServeMux()

	// Health & metrics.
	mux.HandleFunc("GET /live", s.handleLive)
	mux.HandleFunc("GET /ready", s.handleReady)
	mux.HandleFunc("GET /metrics", s.handleMetrics)

	// Auth & config & models & users.
	mux.HandleFunc("GET /api/config", s.handleConfig)
	mux.HandleFunc("GET /api/auth/me", s.handleAuthMe)
	mux.HandleFunc("POST /api/auth/logout", s.handleAuthLogout)
	mux.HandleFunc("POST /api/auth/mcp-grant", s.handleMCPGrant)
	mux.HandleFunc("GET /auth/{provider}", s.handleOAuthLogin)
	mux.HandleFunc("GET /auth/{provider}/login", s.handleOAuthLogin)
	mux.HandleFunc("GET /auth/{provider}/callback", s.handleOAuthCallback)
	mux.HandleFunc("GET /api/models", s.handleListModels)
	mux.HandleFunc("GET /api/users", s.handleListUsers)
	mux.HandleFunc("POST /api/users/{id}/revoke", s.handleRevokeUser)
	mux.HandleFunc("POST /api/users/{id}/unrevoke", s.handleUnrevokeUser)

	// Samples.
	mux.HandleFunc("GET /api/samples", s.handleListSamples)
	mux.HandleFunc("PUT /api/samples", s.handleUploadSample)
	mux.HandleFunc("GET /api/samples/{id}", s.handleGetSample)
	mux.HandleFunc("DELETE /api/samples/{id}", s.handleDeleteSample)
	mux.HandleFunc("GET /api/samples/{id}/file", s.handleDownloadSampleFile)
	mux.HandleFunc("GET /api/samples/{id}/columns/{name...}", s.handleSampleColumn)
	mux.HandleFunc("GET /api/samples/{id}/genes", s.handleSampleGenes)
	mux.HandleFunc("POST /api/samples/{id}/preprocess", s.handlePreprocessSample)

	// Runs.
	mux.HandleFunc("GET /api/runs", s.handleListRuns)
	mux.HandleFunc("POST /api/runs", s.handleCreateRun)
	mux.HandleFunc("POST /api/runs/check", s.handleCheckRun)
	mux.HandleFunc("GET /api/runs/{id}", s.handleGetRun)
	mux.HandleFunc("DELETE /api/runs/{id}", s.handleDeleteRun)
	mux.HandleFunc("POST /api/runs/{id}/cancel", s.handleCancelRun)
	mux.HandleFunc("POST /api/runs/{id}/retry", s.handleRetryRun)
	mux.HandleFunc("POST /api/runs/{id}/clusters", s.handleReclusterRun)
	mux.HandleFunc("GET /api/runs/{id}/download", s.handleDownloadRunAnnotated)
	mux.HandleFunc("GET /api/runs/{id}/output", s.handleDownloadRunOutput)
	mux.HandleFunc("GET /api/runs/{id}/table.csv", s.handleRunTableCSV)
	mux.HandleFunc("GET /api/runs/{id}/compare", s.handleRunCompare)
	mux.HandleFunc("GET /api/runs/{id}/records.jsonl", s.handleRunRecordsJSONL)
	mux.HandleFunc("GET /api/runs/{id}/report.md", s.handleRunReportMD)
	mux.HandleFunc("GET /api/runs/{id}/view", s.handleRunView)
	mux.HandleFunc("GET /api/runs/{id}/agent", s.handleRunAgent)
	mux.HandleFunc("GET /api/runs/{id}/columns/{name}", s.handleRunColumn)

	// Batches.
	mux.HandleFunc("GET /api/batches", s.handleListBatches)
	mux.HandleFunc("POST /api/batches", s.handleCreateBatch)
	mux.HandleFunc("POST /api/batches/check", s.handleCheckBatch)
	mux.HandleFunc("GET /api/batches/{id}", s.handleGetBatch)
	mux.HandleFunc("DELETE /api/batches/{id}", s.handleDeleteBatch)
	mux.HandleFunc("POST /api/batches/{id}/cancel", s.handleCancelBatch)
	mux.HandleFunc("POST /api/batches/{id}/retry", s.handleRetryBatch)
	mux.HandleFunc("POST /api/batches/{id}/clusters", s.handleReclusterBatch)
	mux.HandleFunc("GET /api/batches/{id}/view", s.handleBatchView)
	mux.HandleFunc("GET /api/batches/{id}/columns/{name}", s.handleBatchColumn)
	mux.HandleFunc("GET /api/batches/{id}/summary.csv", s.handleBatchSummaryCSV)
	mux.HandleFunc("GET /api/batches/{id}/table.csv", s.handleBatchTableCSV)
	mux.HandleFunc("GET /api/batches/{id}/compare", s.handleBatchCompare)
	mux.HandleFunc("GET /api/batches/{id}/archive.tar", s.handleBatchArchiveTar)

	// Datasets, classifiers, training.
	mux.HandleFunc("GET /api/datasets", s.handleListDatasets)
	mux.HandleFunc("POST /api/datasets", s.handleRegisterDataset)
	mux.HandleFunc("GET /api/classifiers", s.handleListClassifiers)
	mux.HandleFunc("PUT /api/classifiers", s.handleUploadClassifier)
	mux.HandleFunc("DELETE /api/classifiers/{id}", s.handleDeleteClassifier)
	mux.HandleFunc("GET /api/training", s.handleListTraining)
	mux.HandleFunc("POST /api/training", s.handleCreateTraining)
	mux.HandleFunc("POST /api/training/check", s.handleCheckTraining)
	mux.HandleFunc("GET /api/training/{id}", s.handleGetTraining)
	mux.HandleFunc("GET /api/training/{id}/agent", s.handleTrainingAgent)
	mux.HandleFunc("POST /api/training/{id}/cancel", s.handleCancelTraining)

	// Async CPU Jobs polling.
	mux.HandleFunc("GET /api/jobs/{id}", s.handleGetJob)

	// Unified MCP / OAuth 2.1 / Transfer routes when mounted.
	if s.cfg.MCPHandler != nil {
		for _, p := range []string{"/mcp", "/oauth/", "/transfer/", "/.well-known/"} {
			mux.Handle(p, s.cfg.MCPHandler)
		}
	}

	// Embedded Svelte 5 SPA static assets.
	mux.HandleFunc("/", s.handleSPA)

	return s.AccessGuard(mux)
}

func (s *HTTPServer) handleLive(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "live"})
}

func (s *HTTPServer) handleReady(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "store not configured")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), time.Second)
	defer cancel()
	if err := s.store.Ping(ctx); err != nil {
		writeJSONError(w, http.StatusServiceUnavailable, "database unavailable")
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
}

func (s *HTTPServer) handleMetrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	_, _ = fmt.Fprintf(w, "singlomers_http_requests_total %d\n", s.reqCount.Load())
}

// The types of the arguments of a run, as ARGUMENTS and TASK_ARGUMENTS of runs.py.
var (
	argumentTypes = map[string]string{
		"radius": "float", "knn": "int", "knn_radius": "int", "min_cells_per_sample": "int", "num_hops": "int",
		"cells_per_batch": "int",
	}
	taskArgumentTypes = map[string]map[string]string{
		"embedding": {"with_centre_cells": "bool"}, "simulation": {"num_steps": "int", "clamps": "str"}, "classification": {},
	}
)

func (s *HTTPServer) handleConfig(w http.ResponseWriter, r *http.Request) {
	var used int64
	if s.store != nil {
		used, _ = s.store.TotalStorageBytes(r.Context())
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"body_limit":                256 << 20,
		"max_upload_bytes":          s.cfg.MaxUploadBytes,
		"max_uri_bytes":             8 << 30,
		"max_data_bytes":            s.cfg.MaxDataBytes,
		"used_data_bytes":           used,
		"used_bytes":                used,
		"uri":                       s.obj != nil,
		"training_enabled":          true,
		"training_recipes":          trainingRecipes,
		"max_gpu_seconds_cap":       43200,
		"preempt_mode":              "graceful_sigterm",
		"tasks":                     []string{"embedding", "simulation", "classification"},
		"arguments":                 argumentTypes,
		"task_arguments":            taskArgumentTypes,
		"max_preprocess_nnz":        s.cfg.MaxPreprocessNnz,
		"max_batch_embedding_cells": s.cfg.MaxBatchEmbeddingCells,
		"max_cpu_fit_cells":         s.cfg.MaxCPUFitCells,
		"auth_enabled":              s.cfg.AuthRequired,
	})
}

func (s *HTTPServer) handleAuthMe(w http.ResponseWriter, r *http.Request) {
	if !s.cfg.AuthRequired {
		writeJSON(w, http.StatusOK, map[string]any{
			"auth_enabled":  false,
			"authenticated": true,
			"providers":     []string{},
			"user":          nil,
			"error":         nil,
		})
		return
	}
	u := userFromCtx(r.Context())
	if u == nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"auth_enabled":  true,
			"authenticated": false,
			"providers":     s.configuredProviders(),
			"user":          nil,
			"error":         nil,
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"auth_enabled":  true,
		"authenticated": true,
		"providers":     s.configuredProviders(),
		"user": map[string]any{
			"id": u.ID, "provider": u.Provider, "login": u.Login, "email": u.Email, "name": u.Name, "is_admin": u.IsAdmin,
		},
		"error": nil,
	})
}

func (s *HTTPServer) handleAuthLogout(w http.ResponseWriter, r *http.Request) {
	secure := auth.IsSecureRequest(r, s.cfg.PublicURL)
	if c, err := r.Cookie(auth.SessionCookieName(secure)); err == nil && c.Value != "" && s.store != nil {
		hash := auth.SessionTokenHash(s.cfg.SessionSecret, c.Value)
		_, _ = s.store.Pool().Exec(r.Context(), `DELETE FROM sessions WHERE id = $1`, hash)
	}
	auth.ClearCookie(w, auth.SessionCookieName(secure), secure)
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *HTTPServer) handleListModels(w http.ResponseWriter, r *http.Request) {
	if s.upstream == nil {
		writeJSON(w, http.StatusOK, map[string]any{"models": []any{}})
		return
	}
	models, err := s.upstream.ListModels(r.Context())
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"models": []any{}, "spoke_error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": models})
}

func (s *HTTPServer) handleListUsers(w http.ResponseWriter, r *http.Request) {
	rows, err := s.store.Pool().Query(r.Context(), `
		SELECT id, provider, login, COALESCE(email,''), name, is_admin, revoked, created_at, last_seen_at
		FROM users ORDER BY id ASC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id int64
		var prov, login, email, name string
		var admin, rev bool
		var ca, lsa time.Time
		if err := rows.Scan(&id, &prov, &login, &email, &name, &admin, &rev, &ca, &lsa); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		out = append(out, map[string]any{
			"id": id, "provider": prov, "login": login, "email": email, "name": name,
			"is_admin": admin, "revoked": rev, "created_at": ca, "last_seen_at": lsa,
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"users": out})
}

func (s *HTTPServer) handleRevokeUser(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid user id")
		return
	}
	var body struct {
		Reason string `json:"reason"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	if err := s.store.RevokeUserTx(r.Context(), id, body.Reason); err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"revoked": id})
}

func (s *HTTPServer) handleUnrevokeUser(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid user id")
		return
	}
	tag, err := s.store.Pool().Exec(r.Context(), `UPDATE users SET revoked = FALSE, revoked_reason = NULL, revoked_at = NULL WHERE id = $1`, id)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if tag.RowsAffected() == 0 {
		writeJSONError(w, http.StatusNotFound, "unknown user")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"unrevoked": id})
}

func (s *HTTPServer) handleSPA(w http.ResponseWriter, r *http.Request) {
	if strings.HasPrefix(r.URL.Path, "/api/") {
		writeJSONError(w, http.StatusNotFound, "not found")
		return
	}
	clean := strings.TrimPrefix(path.Clean(r.URL.Path), "/")
	if clean == "" || clean == "." {
		clean = "index.html"
	}
	if _, err := fs.Stat(s.uiFS, clean); err != nil {
		clean = "index.html"
	}
	http.ServeFileFS(w, r, s.uiFS, clean)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func writeStoreError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, store.ErrNotFound):
		writeJSONError(w, http.StatusNotFound, err.Error())
	case errors.Is(err, store.ErrConflict):
		writeJSONError(w, http.StatusConflict, err.Error())
	case errors.Is(err, store.ErrInvalid):
		writeJSONError(w, http.StatusBadRequest, err.Error())
	case errors.Is(err, store.ErrStorageFull):
		writeJSONError(w, http.StatusInsufficientStorage, err.Error())
	case errors.Is(err, store.ErrUserRevoked):
		writeJSONError(w, http.StatusForbidden, err.Error())
	default:
		writeJSONError(w, http.StatusInternalServerError, err.Error())
	}
}
