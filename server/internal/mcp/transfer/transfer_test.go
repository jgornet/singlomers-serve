package transfer_test

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/transfer"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webtest"
)

func hash(raw string) []byte { s := sha256.Sum256([]byte(raw)); return s[:] }

type env struct {
	fake    *webtest.Fake
	store   *oauth.Store
	tickets *transfer.Tickets
	srv     *httptest.Server
	sem     chan struct{}
}

func newEnv(t *testing.T, upstream string, client *http.Client) *env {
	t.Helper()
	st, err := oauth.Open(context.Background(), filepath.Join(t.TempDir(), "oauth.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	web := &webclient.Client{BaseURL: upstream, PublicHost: "singlomers.com", MCPKey: webtest.Key, HTTP: client, OnRevoked: st.RevokeUser}
	e := &env{store: st, tickets: &transfer.Tickets{Store: st, Hash: hash, PublicURL: "https://singlomers.com"}, sem: make(chan struct{}, 2)}
	h := &transfer.Handler{Store: st, Web: web, StreamHTTP: client, UploadSem: e.sem, Hash: hash}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /transfer/up/{ticket}", h.ServeUploadGet)
	mux.HandleFunc("PUT /transfer/up/{ticket}", h.ServeUploadPut)
	mux.HandleFunc("GET /transfer/down/{ticket}", h.ServeDownloadGet)
	e.srv = httptest.NewServer(mux)
	t.Cleanup(e.srv.Close)
	return e
}

func withFake(t *testing.T) *env {
	fake := webtest.New()
	t.Cleanup(fake.Close)
	fake.Routes["PUT /api/samples"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		webtest.JSON(w, http.StatusCreated, map[string]any{"id": "s1", "needs_preprocess": true})
	}
	fake.Routes["PUT /api/classifiers"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		webtest.JSON(w, http.StatusBadRequest, map[string]any{"error": "not a skops file"})
	}
	fake.Routes["GET /api/runs/3/download"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		w.Header().Set("Content-Disposition", `attachment; filename="run-3.h5ad"`)
		_, _ = w.Write([]byte("HDF5-bytes"))
	}
	e := newEnv(t, fake.URL, fake.Client())
	e.fake = fake
	return e
}

func put(t *testing.T, url, body string) (*http.Response, map[string]any) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPut, url, strings.NewReader(body))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&out)
	return resp, out
}

func (e *env) local(v transfer.View) string {
	return e.srv.URL + strings.TrimPrefix(v.URL, "https://singlomers.com")
}

// T11: the format, the headers and the user of the ticket reach singlomers-web, and a ticket is single-use.
func TestUploadAndReplay(t *testing.T) {
	e := withFake(t)
	name := "tumour 1.h5ad"
	spec, err := transfer.BuildUploadSpec("sample", "/tmp/x.h5ad", &name, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	v, err := e.tickets.Create(context.Background(), 7, spec, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	page, err := http.Get(e.local(v))
	if err != nil || page.StatusCode != http.StatusOK || !strings.Contains(page.Header.Get("Content-Security-Policy"), "nonce-") {
		t.Fatalf("upload page: %v %v", page, err)
	}
	html, _ := io.ReadAll(page.Body)
	page.Body.Close()
	if !strings.Contains(string(html), "tumour 1.h5ad") {
		t.Fatalf("the page does not show the bound name")
	}
	resp, out := put(t, e.local(v), "HDF5")
	if resp.StatusCode != http.StatusCreated || out["id"] != "s1" {
		t.Fatalf("upload: %d %v", resp.StatusCode, out)
	}
	calls := e.fake.Recorded()
	last := calls[len(calls)-1]
	if last.ContentType != "application/x-hdf5" || last.User != "7" || last.Key != webtest.Key || last.Host != "singlomers.com" ||
		!strings.Contains(last.Query, "compact=1") || !strings.Contains(last.Query, "name=tumour+1.h5ad") || last.Bytes != 4 {
		t.Fatalf("upstream call: %+v", last)
	}
	if _, result, _ := e.store.TicketByID(context.Background(), v.ID, 7); result != "s1" {
		t.Fatalf("result of the ticket: %q", result)
	}
	if resp, _ := put(t, e.local(v), "HDF5"); resp.StatusCode != http.StatusGone {
		t.Fatalf("replay: %d", resp.StatusCode)
	}
}

// T11: an answer of singlomers-web with an error keeps the ticket used (open question 31).
func TestUpstreamErrorKeepsTheTicketUsed(t *testing.T) {
	e := withFake(t)
	spec, _ := transfer.BuildUploadSpec("classifier", "head.skops", nil, nil, nil)
	v, _ := e.tickets.Create(context.Background(), 7, spec, time.Hour)
	if resp, out := put(t, e.local(v), "x"); resp.StatusCode != http.StatusBadRequest || out["error"] != "not a skops file" {
		t.Fatalf("upstream 400: %d %v", resp.StatusCode, out)
	}
	if resp, _ := put(t, e.local(v), "x"); resp.StatusCode != http.StatusGone {
		t.Fatalf("second put after an answer: %d", resp.StatusCode)
	}
}

// T27: an upstream that closes the connection before an answer releases the ticket.
func TestStoppedUploadReleasesTheTicket(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			c.Close()
		}
	}()
	e := newEnv(t, "http://"+ln.Addr().String(), &http.Client{})
	spec, _ := transfer.BuildUploadSpec("sample", "x.h5ad", nil, nil, nil)
	v, _ := e.tickets.Create(context.Background(), 7, spec, time.Hour)
	if resp, _ := put(t, e.local(v), "HDF5"); resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("stopped upload: %d", resp.StatusCode)
	}
	if _, err := e.store.PeekTicket(context.Background(), hash(v.RawTicket), "up", time.Now()); err != nil {
		t.Fatalf("the ticket was not released: %v", err)
	}
}

// T11: the third parallel upload gets 429 with Retry-After: 10.
func TestThirdUploadGets429(t *testing.T) {
	e := withFake(t)
	e.sem <- struct{}{}
	e.sem <- struct{}{}
	spec, _ := transfer.BuildUploadSpec("sample", "x.h5ad", nil, nil, nil)
	v, _ := e.tickets.Create(context.Background(), 7, spec, time.Hour)
	resp, _ := put(t, e.local(v), "x")
	if resp.StatusCode != http.StatusTooManyRequests || resp.Header.Get("Retry-After") != "10" {
		t.Fatalf("third upload: %d", resp.StatusCode)
	}
	if _, err := e.store.PeekTicket(context.Background(), hash(v.RawTicket), "up", time.Now()); err != nil {
		t.Fatal("a refused upload used the ticket")
	}
}

// T11: a download streams the file with its name, as the user of the ticket, 1 time.
func TestDownload(t *testing.T) {
	e := withFake(t)
	spec, err := transfer.BuildDownloadSpec("run", "3", "annotated_h5ad")
	if err != nil {
		t.Fatal(err)
	}
	v, _ := e.tickets.Create(context.Background(), 7, spec, time.Hour)
	resp, err := http.Get(e.local(v))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if string(body) != "HDF5-bytes" || !strings.Contains(resp.Header.Get("Content-Disposition"), "run-3.h5ad") {
		t.Fatalf("download: %d %q %v", resp.StatusCode, body, resp.Header)
	}
	if again, _ := http.Get(e.local(v)); again.StatusCode != http.StatusGone {
		t.Fatalf("second download: %d", again.StatusCode)
	}
}

// T11: a revoked user loses the upload and each ticket.
func TestRevokedUserUpload(t *testing.T) {
	e := withFake(t)
	spec, _ := transfer.BuildUploadSpec("sample", "x.h5ad", nil, nil, nil)
	v, _ := e.tickets.Create(context.Background(), 9, spec, time.Hour)
	other, _ := e.tickets.Create(context.Background(), 9, spec, time.Hour)
	if resp, _ := put(t, e.local(v), "x"); resp.StatusCode != http.StatusForbidden {
		t.Fatalf("revoked upload: %d", resp.StatusCode)
	}
	if _, err := e.store.PeekTicket(context.Background(), hash(other.RawTicket), "up", time.Now()); err == nil {
		t.Fatal("the other ticket of a revoked user stays")
	}
}

func TestSpecs(t *testing.T) {
	for file, format := range map[string]string{"a.h5ad": "h5ad", "a.zip": "xenium-zip", "a.tar.gz": "xenium-tgz", "a.tgz": "xenium-tgz", "a.tar": "xenium-tar"} {
		if got, err := transfer.UploadFormat("sample", file); err != nil || got != format {
			t.Errorf("%s: %s %v", file, got, err)
		}
	}
	if _, err := transfer.UploadFormat("sample", "a.csv"); err == nil {
		t.Error("a .csv sample was accepted")
	}
	spec, _ := transfer.BuildUploadSpec("sample", "a.zip", nil, nil, nil)
	if !strings.Contains(spec.UpstreamPath, "min_counts=20") || spec.MaxBytes != transfer.MaxSampleBytes {
		t.Errorf("xenium spec: %+v", spec)
	}
	if _, err := transfer.BuildDownloadSpec("run", "../1", "output"); err == nil {
		t.Error("a path in an ID was accepted")
	}
	if _, err := transfer.BuildDownloadSpec("run", "1", "secrets"); err == nil {
		t.Error("an unknown artifact was accepted")
	}
}
