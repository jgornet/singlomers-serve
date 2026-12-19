package tools_test

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth"
	mcpserver "github.com/jgornet/singlomers-serve/server/internal/mcp/server"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/tools"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/transfer"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webtest"
)

var updateGolden = flag.Bool("update", false, "rewrite testdata/tools.golden.json")

func TestT18UnifiedToolsGoldenAndAsyncTickets(t *testing.T) {
	ctx := context.Background()
	fake := webtest.New()
	defer fake.Close()

	st, err := oauth.Open(ctx, filepath.Join(t.TempDir(), "oauth.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	web := &webclient.Client{BaseURL: fake.URL, PublicHost: "singlomers.com", MCPKey: webtest.Key, HTTP: http.DefaultClient}
	key := []byte(strings.Repeat("k", 32))
	hash := func(raw string) []byte {
		m := hmac.New(sha256.New, key)
		m.Write([]byte(raw))
		return m.Sum(nil)
	}
	tickets := &transfer.Tickets{Store: st, Hash: hash, PublicURL: "https://singlomers.com"}
	handler := &transfer.Handler{Store: st, Hash: hash, Web: web, StreamHTTP: http.DefaultClient, UploadSem: make(chan struct{}, 2)}
	deps := &mcpserver.Deps{Web: web, Tickets: tickets}

	fullSrv, err := mcpserver.New(mcpserver.Options{Name: "singlomers-mcp", Version: "test", ReadOnly: false}, deps, tools.All())
	if err != nil {
		t.Fatal(err)
	}
	readSrv, err := mcpserver.New(mcpserver.Options{Name: "singlomers-mcp", Version: "test", ReadOnly: true}, deps, tools.All())
	if err != nil {
		t.Fatal(err)
	}

	connect := func(srv *mcp.Server) *mcp.ClientSession {
		t1, t2 := mcp.NewInMemoryTransports()
		if _, err := srv.Connect(ctx, t1, nil); err != nil {
			t.Fatal(err)
		}
		cli := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "1"}, nil)
		cs, err := cli.Connect(ctx, t2, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { cs.Close() })
		return cs
	}

	fullList, err := connect(fullSrv).ListTools(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	readList, err := connect(readSrv).ListTools(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(fullList.Tools) != 19 || len(readList.Tools) != 11 {
		t.Fatalf("tools count: full=%d read=%d, want 19/11", len(fullList.Tools), len(readList.Tools))
	}
	var readNames []string
	for _, tl := range readList.Tools {
		readNames = append(readNames, tl.Name)
	}
	if !slices.Contains(readNames, "singlomers_get_job") {
		t.Fatalf("singlomers_get_job missing from read tools: %v", readNames)
	}

	got, _ := json.MarshalIndent(fullList.Tools, "", "  ")
	goldenPath := filepath.Join("testdata", "tools.golden.json")
	if *updateGolden {
		if err := os.WriteFile(goldenPath, append(got, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(bytes.TrimSpace(got), bytes.TrimSpace(want)) {
		t.Fatal("tools.golden.json mismatch; run with -update")
	}

	// Verify 202 upload ticket job_id resolution.
	fake.Routes["PUT /api/samples"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		webtest.JSON(w, http.StatusAccepted, map[string]any{"job_id": "job-123", "state": "queued"})
	}
	mux := http.NewServeMux()
	mux.HandleFunc("PUT /transfer/up/{ticket}", handler.ServeUploadPut)
	ts := httptest.NewServer(mux)
	defer ts.Close()
	tickets.PublicURL = ts.URL

	spec, _ := transfer.BuildUploadSpec("sample", "a.h5ad", nil, nil, nil)
	view, err := tickets.Create(ctx, 7, spec, transfer.UploadTTL)
	if err != nil {
		t.Fatal(err)
	}
	req, _ := http.NewRequest(http.MethodPut, view.URL, strings.NewReader("HDF5"))
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusAccepted {
		t.Fatalf("upload 202 failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()
	_, stored, err := st.TicketByID(ctx, view.ID, 7)
	if err != nil || stored != "job:job-123" {
		t.Fatalf("expected ticket result job:job-123, got %q err=%v", stored, err)
	}
}
