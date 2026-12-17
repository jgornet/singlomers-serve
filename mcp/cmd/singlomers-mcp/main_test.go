package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"flag"
	"io"
	"log/slog"
	"net/http"
	"net/http/cookiejar"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/jgornet/singlomers-serve/mcp/internal/config"
	"github.com/jgornet/singlomers-serve/mcp/internal/tools"
	"github.com/jgornet/singlomers-serve/mcp/internal/webtest"
)

var update = flag.Bool("update", false, "write testdata/tools.golden.json again")

type env struct {
	t    *testing.T
	fake *webtest.Fake
	srv  *httptest.Server
	logs *bytes.Buffer
}

func newEnv(t *testing.T) *env {
	t.Helper()
	fake := webtest.New()
	t.Cleanup(fake.Close)
	e := &env{t: t, fake: fake, logs: &bytes.Buffer{}}
	var h http.Handler
	e.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { h.ServeHTTP(w, r) }))
	t.Cleanup(e.srv.Close)
	cfg := config.Config{PublicURL: e.srv.URL, PublicHost: "singlomers.com", UpstreamURL: fake.URL, DataDir: t.TempDir(),
		ServerKey: []byte(strings.Repeat("s", 32)), MCPKey: webtest.Key}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	var closeStore func() error
	var err error
	h, closeStore, err = handler(ctx, cfg, slog.New(slog.NewTextHandler(e.logs, nil)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { closeStore() })
	return e
}

const verifier = "verifier-verifier-verifier-verifier-verifier-0123"

var hidden = regexp.MustCompile(`name="(request_id|csrf)" value="([^"]+)"`)

// token runs the OAuth flow for alice in a browser with the cookie sess=alice and returns an access token.
func (e *env) token(write bool) string {
	t := e.t
	resp, err := http.Post(e.srv.URL+"/oauth/register", "application/json", strings.NewReader(`{"redirect_uris":["http://127.0.0.1:9/cb"],"client_name":"Claude Code"}`))
	if err != nil {
		t.Fatal(err)
	}
	var reg struct {
		ClientID string `json:"client_id"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&reg)
	resp.Body.Close()
	jar, _ := cookiejar.New(nil)
	u, _ := url.Parse(e.srv.URL)
	jar.SetCookies(u, []*http.Cookie{{Name: "sess", Value: "alice"}})
	browser := &http.Client{Jar: jar, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	sum := sha256.Sum256([]byte(verifier))
	q := url.Values{"client_id": {reg.ClientID}, "redirect_uri": {"http://127.0.0.1:9/cb"}, "response_type": {"code"},
		"code_challenge": {base64.RawURLEncoding.EncodeToString(sum[:])}, "code_challenge_method": {"S256"}, "scope": {"read write"}}
	page, err := browser.Get(e.srv.URL + "/oauth/authorize?" + q.Encode())
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(page.Body)
	page.Body.Close()
	form := url.Values{"decision": {"approve"}}
	for _, m := range hidden.FindAllStringSubmatch(string(body), -1) {
		form.Set(m[1], m[2])
	}
	if write {
		form.Set("write", "on")
	}
	done, err := browser.PostForm(e.srv.URL+"/oauth/consent", form)
	if err != nil || done.StatusCode != http.StatusFound {
		t.Fatalf("consent: %v %v", done, err)
	}
	loc, _ := url.Parse(done.Header.Get("Location"))
	tok, err := http.PostForm(e.srv.URL+"/oauth/token", url.Values{"grant_type": {"authorization_code"}, "client_id": {reg.ClientID},
		"code": {loc.Query().Get("code")}, "code_verifier": {verifier}})
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	_ = json.NewDecoder(tok.Body).Decode(&out)
	tok.Body.Close()
	at, _ := out["access_token"].(string)
	if at == "" {
		t.Fatalf("token: %v", out)
	}
	return at
}

type bearer struct{ token string }

func (b bearer) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("Authorization", "Bearer "+b.token)
	return http.DefaultTransport.RoundTrip(r)
}

func (e *env) session(token string) *mcp.ClientSession {
	client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "1"}, nil)
	cs, err := client.Connect(context.Background(), &mcp.StreamableClientTransport{
		Endpoint: e.srv.URL + "/mcp", HTTPClient: &http.Client{Transport: bearer{token}}, DisableStandaloneSSE: true,
	}, nil)
	if err != nil {
		e.t.Fatal(err)
	}
	e.t.Cleanup(func() { cs.Close() })
	return cs
}

func call(t *testing.T, cs *mcp.ClientSession, name string, args map[string]any) (*mcp.CallToolResult, map[string]any) {
	t.Helper()
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: name, Arguments: args})
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	text := res.Content[0].(*mcp.TextContent).Text
	var out map[string]any
	_ = json.Unmarshal([]byte(text), &out)
	return res, out
}

// T13: the golden list of the tools, their annotations, and the read and full servers.
func TestToolsGolden(t *testing.T) {
	e := newEnv(t)
	full, err := e.session(e.token(true)).ListTools(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	read, _ := e.session(e.token(false)).ListTools(context.Background(), nil)
	if len(full.Tools) != 18 || len(read.Tools) != 10 {
		t.Fatalf("tools: full %d, read %d", len(full.Tools), len(read.Tools))
	}
	var readNames []string
	for _, tool := range read.Tools {
		readNames = append(readNames, tool.Name)
	}
	if !slices.Contains(readNames, "singlomers_prepare_download") || slices.Contains(readNames, "singlomers_prepare_upload") {
		t.Fatalf("read tools: %v", readNames)
	}
	got, _ := json.MarshalIndent(full.Tools, "", "  ")
	path := filepath.Join("..", "..", "internal", "tools", "testdata", "tools.golden.json")
	if *update {
		if err := os.WriteFile(path, append(got, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(bytes.TrimSpace(got), bytes.TrimSpace(want)) {
		t.Fatal("the tools changed: run go test ./cmd/singlomers-mcp -run TestToolsGolden -update, and check the diff")
	}
	for _, tool := range full.Tools {
		destructive := tool.Annotations.DestructiveHint != nil && *tool.Annotations.DestructiveHint
		if want := slices.Contains([]string{"singlomers_delete_sample", "singlomers_cancel_run", "singlomers_manage_training"}, tool.Name); destructive != want {
			t.Errorf("%s: destructive %v", tool.Name, destructive)
		}
	}
	if len(tools.All()) != 18 {
		t.Fatal("tools.All")
	}
}

// T14: 401 with WWW-Authenticate, 405, 413, and a read token cannot call a write tool.
func TestMCPEndpoint(t *testing.T) {
	e := newEnv(t)
	resp, _ := http.Post(e.srv.URL+"/mcp", "application/json", strings.NewReader(`{}`))
	if resp.StatusCode != http.StatusUnauthorized || !strings.Contains(resp.Header.Get("WWW-Authenticate"), "resource_metadata") {
		t.Fatalf("no token: %d %v", resp.StatusCode, resp.Header)
	}
	if resp, _ := http.Get(e.srv.URL + "/mcp"); resp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET /mcp: %d", resp.StatusCode)
	}
	big := strings.Repeat("x", 1<<20+1)
	if resp, _ := http.Post(e.srv.URL+"/mcp", "application/json", strings.NewReader(big)); resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("1 MiB: %d", resp.StatusCode)
	}
	cs := e.session(e.token(false))
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: "singlomers_delete_sample", Arguments: map[string]any{"sampleId": "s1"}})
	if err == nil && !res.IsError {
		t.Fatal("a read token deleted a sample")
	}
	if resp, _ := http.Get(e.srv.URL + "/api/samples"); resp.StatusCode != http.StatusNotFound {
		t.Fatalf("a path of singlomers-web: %d", resp.StatusCode)
	}
	if resp, _ := http.Get(e.srv.URL + "/healthz"); resp.StatusCode != http.StatusOK {
		t.Fatalf("T10 healthz: %d", resp.StatusCode)
	}
}

// T15, T24: run tools against the fake: the user of the token, compact text, digestError, and pages.
func TestRunTools(t *testing.T) {
	e := newEnv(t)
	e.fake.Routes["GET /api/runs/5"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		webtest.JSON(w, 200, map[string]any{"id": 5, "state": "done", "task": "embedding"})
	}
	e.fake.Routes["GET /api/runs/5/agent"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		webtest.JSON(w, 500, map[string]any{"error": "boom"})
	}
	e.fake.Routes["GET /api/runs"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		rows := []map[string]any{}
		for i := range 30 {
			rows = append(rows, map[string]any{"id": i, "task": []string{"embedding", "simulation"}[i%2], "arguments": map[string]any{"big": true}})
		}
		webtest.JSON(w, 200, rows)
	}
	e.fake.Routes["GET /api/runs/5/records.jsonl"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		if r.URL.Query().Get("cluster") != "2" || r.URL.Query().Get("genes") != "SYM1,SYM2" {
			webtest.JSON(w, 400, map[string]any{"error": "bad query " + r.URL.RawQuery})
			return
		}
		_, _ = w.Write([]byte("{\"_meta\":{\"total_matching\":2}}\n{\"index\":1}\n{\"index\":2}\n"))
	}
	cs := e.session(e.token(true))
	res, out := call(t, cs, "singlomers_get_run", map[string]any{"runId": 5, "waitSeconds": 0})
	text := res.Content[0].(*mcp.TextContent).Text
	if res.IsError || out["digestError"] == nil || strings.Contains(text, "\n  ") {
		t.Fatalf("get_run: %s", text)
	}
	_, out = call(t, cs, "singlomers_list_runs", map[string]any{"task": "simulation", "limit": 5, "offset": 2})
	runs := out["runs"].([]any)
	if out["total"] != float64(15) || len(runs) != 5 || runs[0].(map[string]any)["arguments"] != nil {
		t.Fatalf("list_runs: %v", out)
	}
	if res, _ := call(t, cs, "singlomers_list_runs", map[string]any{"limit": 101}); !res.IsError {
		t.Fatal("limit 101 was accepted")
	}
	_, out = call(t, cs, "singlomers_query_run_records", map[string]any{"runId": 5, "cluster": 2, "genes": []string{"SYM1", "SYM2"}})
	if len(out["records"].([]any)) != 2 || out["meta"].(map[string]any)["total_matching"] != float64(2) {
		t.Fatalf("records: %v", out)
	}
	for _, c := range e.fake.Recorded() {
		if strings.HasPrefix(c.Path, "/api/") && c.Path != "/api/auth/me" && c.User != "7" {
			t.Fatalf("a call without the user of the token: %+v", c)
		}
	}
}

// T15, T17, T24: an upload and a download through the tools, with a quoted curl command and no ticket in the log.
func TestTransferTools(t *testing.T) {
	e := newEnv(t)
	e.fake.Routes["PUT /api/samples"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		webtest.JSON(w, 201, map[string]any{"id": "s9", "needs_preprocess": true})
	}
	e.fake.Routes["GET /api/samples/s9"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		webtest.JSON(w, 200, map[string]any{"id": "s9", "needs_preprocess": true})
	}
	e.fake.Routes["GET /api/runs/3/report.md"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		_, _ = w.Write([]byte("# Run 3"))
	}
	cs := e.session(e.token(true))
	_, up := call(t, cs, "singlomers_prepare_upload", map[string]any{"kind": "sample", "filename": "my tissue's $x.h5ad"})
	if !strings.Contains(up["curlCommand"].(string), `'my tissue'\''s $x.h5ad'`) || !strings.Contains(up["curlCommand"].(string), "--fail-with-body") {
		t.Fatalf("curl: %v", up["curlCommand"])
	}
	req, _ := http.NewRequest(http.MethodPut, up["uploadUrl"].(string), strings.NewReader("HDF5"))
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != 201 {
		t.Fatalf("upload: %v %v", resp, err)
	}
	_, sample := call(t, cs, "singlomers_get_sample", map[string]any{"ticketId": up["ticketId"]})
	if sample["sample"].(map[string]any)["id"] != "s9" || sample["hint"] == nil {
		t.Fatalf("get_sample by ticket: %v", sample)
	}
	readCS := e.session(e.token(false))
	_, down := call(t, readCS, "singlomers_prepare_download", map[string]any{"kind": "run", "id": "3", "artifact": "report_md"})
	got, err := http.Get(down["downloadUrl"].(string))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(got.Body)
	got.Body.Close()
	if string(body) != "# Run 3" {
		t.Fatalf("download: %q", body)
	}
	ticket := strings.TrimPrefix(down["downloadUrl"].(string), e.srv.URL+"/transfer/down/")
	if strings.Contains(e.logs.String(), ticket) || !strings.Contains(e.logs.String(), "/transfer/down/<ticket>") {
		t.Fatalf("the log has the ticket or no transfer line:\n%s", e.logs)
	}
}

// T16: training tools: a preempted job is active, and the actions reach their routes.
func TestTrainingTools(t *testing.T) {
	e := newEnv(t)
	e.fake.Routes["GET /api/training/4/agent"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		webtest.JSON(w, 200, map[string]any{"id": 4, "state": "preempted"})
	}
	e.fake.Routes["POST /api/training/4/deploy"] = func(w http.ResponseWriter, r *http.Request, u *webtest.User) {
		var b map[string]any
		_ = json.NewDecoder(r.Body).Decode(&b)
		webtest.JSON(w, 200, map[string]any{"deployed_model": "ft-" + b["alias"].(string)})
	}
	cs := e.session(e.token(true))
	_, out := call(t, cs, "singlomers_get_training", map[string]any{"jobId": 4, "waitSeconds": 0})
	if out["stillActive"] != true || out["job"].(map[string]any)["state"] != "preempted" {
		t.Fatalf("get_training: %v", out)
	}
	_, out = call(t, cs, "singlomers_manage_training", map[string]any{"action": "deploy", "jobId": 4, "alias": "breast"})
	if out["deployed_model"] != "ft-breast" {
		t.Fatalf("deploy: %v", out)
	}
	if res, _ := call(t, cs, "singlomers_manage_training", map[string]any{"action": "delete_classifier"}); !res.IsError {
		t.Fatal("delete_classifier without an ID")
	}
}

// T12: a revoked user gets an error, and the next call with the old token gets 401.
func TestRevokedUserLosesTheToken(t *testing.T) {
	e := newEnv(t)
	token := e.token(true)
	cs := e.session(token)
	e.fake.SetRevoked(7, true)
	if res, _ := call(t, cs, "singlomers_status", map[string]any{}); !res.IsError {
		t.Fatal("a revoked user called a tool")
	}
	req, _ := http.NewRequest(http.MethodPost, e.srv.URL+"/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`))
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("old token: %v %v", resp, err)
	}
}
