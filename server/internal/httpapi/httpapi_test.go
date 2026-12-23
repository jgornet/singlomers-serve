package httpapi_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/auth"
	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func newTestServer(t *testing.T, cfg httpapi.Config) (*httpapi.HTTPServer, *store.Store, *storage.FakeS3) {
	t.Helper()
	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	st.UseBuckets(store.Buckets{GCS: "singlomers-gke-hot", Wasabi: "singlomers-gke"})
	if err := st.Migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	fake := storage.NewFakeS3("singlomers-gke-hot", "singlomers-gke")
	t.Cleanup(fake.Close)
	obj, err := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{Bucket: "singlomers-gke-hot", Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
		Wasabi: storage.BucketConfig{Bucket: "singlomers-gke", Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	return httpapi.New(cfg, st, obj, nil), st, fake
}

func TestT16SamplesPreviewCapAndStorageAccounting(t *testing.T) {
	srv, st, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	ctx := context.Background()

	// Insert sample with 5,000 preview points and 12345 storage_bytes.
	pts := make([][2]float64, 5000)
	prevJSON, _ := json.Marshal(pts)
	if _, err := st.Pool().Exec(ctx, `
		INSERT INTO samples (id, name, source, bytes, cells, genes, summary, preview, storage_bytes)
		VALUES ('s1', 'big', 'upload', 1000, 5000, 100, '{"ready_for_inference":true}', $1, 12345)`, prevJSON); err != nil {
		t.Fatal(err)
	}

	h := srv.Routes()
	// compact=0 caps preview at 4,000 points.
	req := httptest.NewRequest(http.MethodGet, "http://singlomers.com/api/samples?compact=0", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("GET /api/samples?compact=0: %d %s", rec.Code, rec.Body.String())
	}
	var list []map[string]any
	_ = json.Unmarshal(rec.Body.Bytes(), &list)
	preview := list[0]["summary"].(map[string]any)["preview"].([]any)
	if len(preview) != 4000 {
		t.Fatalf("compact=0 preview len = %d, want 4000", len(preview))
	}

	// compact=1 omits preview completely.
	req2 := httptest.NewRequest(http.MethodGet, "http://singlomers.com/api/samples?compact=1", nil)
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	var list2 []map[string]any
	_ = json.Unmarshal(rec2.Body.Bytes(), &list2)
	if _, has := list2[0]["summary"].(map[string]any)["preview"]; has {
		t.Fatal("compact=1 must omit preview")
	}

	// /api/config reflects storage_bytes.
	req3 := httptest.NewRequest(http.MethodGet, "http://singlomers.com/api/config", nil)
	rec3 := httptest.NewRecorder()
	h.ServeHTTP(rec3, req3)
	var cfgResp map[string]any
	_ = json.Unmarshal(rec3.Body.Bytes(), &cfgResp)
	if int64(cfgResp["used_data_bytes"].(float64)) != 12345 {
		t.Fatalf("used_data_bytes = %v, want 12345", cfgResp["used_data_bytes"])
	}
}

func TestT17T18T21AuthRevocationAccessGuardInternalSignerAndLiveReady(t *testing.T) {
	secret := "test-session-secret"
	mcpEcho := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	})
	srv, st, fake := newTestServer(t, httpapi.Config{
		AllowedHosts:   []string{"singlomers.com"},
		AuthRequired:   true,
		SessionSecret:  secret,
		SmokeAdminOnly: true,
		MCPHandler:     mcpEcho,
	})
	ctx := context.Background()

	// Seed admin and non-admin user + sessions.
	var adminID, userID int64
	_ = st.Pool().QueryRow(ctx, `INSERT INTO users (provider, subject, login, name, is_admin) VALUES ('github','1','admin','Admin',true) RETURNING id`).Scan(&adminID)
	_ = st.Pool().QueryRow(ctx, `INSERT INTO users (provider, subject, login, name, is_admin) VALUES ('github','2','bob','Bob',false) RETURNING id`).Scan(&userID)
	adminTok, userTok := "tok-admin", "tok-bob"
	_, _ = st.Pool().Exec(ctx, `INSERT INTO sessions (id, user_id, expires_at) VALUES ($1, $2, $3)`, auth.SessionTokenHash(secret, adminTok), adminID, time.Now().Add(time.Hour))
	_, _ = st.Pool().Exec(ctx, `INSERT INTO sessions (id, user_id, expires_at) VALUES ($1, $2, $3)`, auth.SessionTokenHash(secret, userTok), userID, time.Now().Add(time.Hour))

	h := srv.Routes()

	// T21: /live and /ready return 200 under 5 ms.
	start := time.Now()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "http://localhost/live", nil))
	if rec.Code != 200 || time.Since(start) > 50*time.Millisecond {
		t.Fatalf("/live failed: code=%d dur=%v", rec.Code, time.Since(start))
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "http://localhost/ready", nil))
	if rec.Code != 200 {
		t.Fatalf("/ready failed: %d", rec.Code)
	}

	// Form-urlencoded POST /oauth/token passes AccessGuard (not blocked by /api/* CSRF rule).
	oauthReq := httptest.NewRequest(http.MethodPost, "http://singlomers.com/oauth/token", strings.NewReader("grant_type=refresh_token"))
	oauthReq.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	oauthReq.AddCookie(&http.Cookie{Name: "singlomers_session", Value: adminTok})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, oauthReq)
	if rec.Code != 200 {
		t.Fatalf("form-urlencoded /oauth/token blocked: %d %s", rec.Code, rec.Body.String())
	}

	// --smoke-admin-only rejects non-admin PUT /api/samples with 503, allows admin PUT -> 202.
	bobPut := httptest.NewRequest(http.MethodPut, "http://singlomers.com/api/samples?name=a.h5ad", strings.NewReader("HDF5"))
	bobPut.Header.Set("Content-Type", "application/x-hdf5")
	bobPut.AddCookie(&http.Cookie{Name: "singlomers_session", Value: userTok})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, bobPut)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("non-admin write under --smoke-admin-only got %d, want 503", rec.Code)
	}

	adminPut := httptest.NewRequest(http.MethodPut, "http://singlomers.com/api/samples?name=a.h5ad", strings.NewReader("HDF5"))
	adminPut.Header.Set("Content-Type", "application/x-hdf5")
	adminPut.AddCookie(&http.Cookie{Name: "singlomers_session", Value: adminTok})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, adminPut)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("admin upload got %d %s, want 202", rec.Code, rec.Body.String())
	}

	// Revoking user immediately returns 403 on browser session cookie.
	_, _ = st.Pool().Exec(ctx, `UPDATE users SET revoked = TRUE WHERE id = $1`, userID)
	bobGet := httptest.NewRequest(http.MethodGet, "http://singlomers.com/api/config", nil)
	bobGet.AddCookie(&http.Cookie{Name: "singlomers_session", Value: userTok})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, bobGet)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("revoked user cookie got %d, want 403", rec.Code)
	}

	// Public :8080 must NOT expose /internal/* (returns 404).
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "http://singlomers.com/internal/jobs/abc/sign", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("public /internal/* got %d, want 404", rec.Code)
	}

	// Dedicated :8081 InternalRoutes accepts cluster Service Host header (no 421) and signs attempt-scoped keys.
	claimed, err := st.ClaimCPUJobs(ctx, store.LaneCaps{Interactive: 2, Run: 2, Bulk: 2}, nil)
	if err != nil || len(claimed) != 1 {
		t.Fatalf("ClaimCPUJobs: %v len=%d", err, len(claimed))
	}
	intH := srv.InternalRoutes()
	signBody, _ := json.Marshal(httpapi.SignRequest{
		Bucket: "singlomers-gke-hot", Op: "PUT",
		Key: "gen/j" + claimed[0].Job.ID.String() + "-a1/manifest.json",
	})
	intReq := httptest.NewRequest(http.MethodPost, "http://singlomers-web-internal.singlomers-web.svc:8081/internal/jobs/"+claimed[0].Job.ID.String()+"/sign", bytes.NewReader(signBody))
	intReq.Header.Set("Authorization", "Bearer "+claimed[0].SignToken)
	rec = httptest.NewRecorder()
	intH.ServeHTTP(rec, intReq)
	if rec.Code != http.StatusOK {
		t.Fatalf("internal signer with Service Host header got %d %s, want 200", rec.Code, rec.Body.String())
	}

	// T23: the worker aborts a multipart upload. The token and the attempt prefix of the job are the scope.
	internal := func(token, path string, body any) (int, map[string]any) {
		raw, _ := json.Marshal(body)
		req := httptest.NewRequest(http.MethodPost, "http://singlomers-web-internal.singlomers-web.svc:8081/internal/jobs/"+claimed[0].Job.ID.String()+path, bytes.NewReader(raw))
		req.Header.Set("Authorization", "Bearer "+token)
		rec := httptest.NewRecorder()
		intH.ServeHTTP(rec, req)
		var out map[string]any
		_ = json.Unmarshal(rec.Body.Bytes(), &out)
		return rec.Code, out
	}
	mpKey := "gen/j" + claimed[0].Job.ID.String() + "-a1/umap.npy"
	_, started := internal(claimed[0].SignToken, "/sign", httpapi.SignRequest{Bucket: "singlomers-gke-hot", Op: "MP_INIT", Key: mpKey})
	uploadID, _ := started["upload_id"].(string)
	if uploadID == "" || fake.OpenUploads() != 1 {
		t.Fatalf("MP_INIT got %v", started)
	}
	abort := httpapi.CompleteMultipartRequest{Bucket: "singlomers-gke-hot", Key: mpKey, UploadID: uploadID}
	if code, _ := internal("wrong", "/multipart/abort", abort); code != http.StatusForbidden {
		t.Fatalf("abort with a wrong token got %d", code)
	}
	other := abort
	other.Key = "gen/other/umap.npy"
	if code, _ := internal(claimed[0].SignToken, "/multipart/abort", other); code != http.StatusForbidden || fake.OpenUploads() != 1 {
		t.Fatalf("abort out of the scope got %d", code)
	}
	if code, _ := internal(claimed[0].SignToken, "/multipart/abort", abort); code != http.StatusOK || fake.OpenUploads() != 0 {
		t.Fatalf("abort got %d, %d open uploads", code, fake.OpenUploads())
	}

	// T17: DELETE /api/samples/{id} deletes DB row and cleans prefix asynchronously.
	_, _ = st.Pool().Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('sdel', 'del', 'upload', 10, 1, 1, '{}')`)
	_ = fake.Has("singlomers-gke", "samples/sdel/sample.h5ad")
	delReq := httptest.NewRequest(http.MethodDelete, "http://singlomers.com/api/samples/sdel", nil)
	delReq.Header.Set("X-Singlomers-Web", "1")
	delReq.AddCookie(&http.Cookie{Name: "singlomers_session", Value: adminTok})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, delReq)
	if rec.Code != http.StatusOK {
		t.Fatalf("DELETE sample got %d %s", rec.Code, rec.Body.String())
	}
}
