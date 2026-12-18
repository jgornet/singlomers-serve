package oauth_test

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webtest"
)

const issuer = "https://singlomers.com"

type env struct {
	t     *testing.T
	fake  *webtest.Fake
	store *oauth.Store
	srv   *oauth.Server
	mux   *http.ServeMux
	now   time.Time
}

func newEnv(t *testing.T) *env {
	t.Helper()
	fake := webtest.New()
	t.Cleanup(fake.Close)
	st, err := oauth.Open(context.Background(), filepath.Join(t.TempDir(), "oauth.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	web := &webclient.Client{BaseURL: fake.URL, PublicHost: "singlomers.com", MCPKey: webtest.Key, HTTP: fake.Client(), OnRevoked: st.RevokeUser}
	e := &env{t: t, fake: fake, store: st, now: time.Unix(1_800_000_000, 0)}
	e.srv, err = oauth.New(oauth.Config{Issuer: issuer, ServerKey: []byte(strings.Repeat("x", 32)), Store: st, Web: web, Now: func() time.Time { return e.now }})
	if err != nil {
		t.Fatal(err)
	}
	e.mux = http.NewServeMux()
	e.srv.Register(e.mux)
	return e
}

func (e *env) do(req *http.Request) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	e.mux.ServeHTTP(rec, req)
	return rec
}

func (e *env) register() string {
	body := `{"redirect_uris":["http://127.0.0.1:54120/callback"],"client_name":"Claude Code"}`
	rec := e.do(httptest.NewRequest(http.MethodPost, "/oauth/register", strings.NewReader(body)))
	if rec.Code != http.StatusCreated {
		e.t.Fatalf("register: %d %s", rec.Code, rec.Body)
	}
	var out struct {
		ClientID string `json:"client_id"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &out)
	return out.ClientID
}

const verifier = "verifier-verifier-verifier-verifier-verifier-0123"

func challenge() string {
	sum := sha256.Sum256([]byte(verifier))
	return base64.RawURLEncoding.EncodeToString(sum[:])
}

func authorizeURL(client string) string {
	q := url.Values{"client_id": {client}, "redirect_uri": {"http://127.0.0.1:54120/callback"}, "response_type": {"code"},
		"code_challenge": {challenge()}, "code_challenge_method": {"S256"}, "state": {"st"}, "scope": {"read write"}}
	return "/oauth/authorize?" + q.Encode()
}

var hidden = regexp.MustCompile(`name="(request_id|csrf)" value="([^"]+)"`)

// consent opens the consent page as a browser with the session cookie of sess, and returns the form fields
// and the request cookie.
func (e *env) consentPage(client, sess string) (url.Values, *http.Cookie) {
	req := httptest.NewRequest(http.MethodGet, authorizeURL(client), nil)
	req.AddCookie(&http.Cookie{Name: "sess", Value: sess})
	rec := e.do(req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "Signed in as") {
		e.t.Fatalf("authorize: %d %s", rec.Code, rec.Body)
	}
	form := url.Values{}
	for _, m := range hidden.FindAllStringSubmatch(rec.Body.String(), -1) {
		form.Set(m[1], m[2])
	}
	return form, rec.Result().Cookies()[0]
}

func (e *env) postConsent(form url.Values, reqCookie *http.Cookie, sess string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, "/oauth/consent", strings.NewReader(form.Encode()))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.AddCookie(reqCookie)
	req.AddCookie(&http.Cookie{Name: "sess", Value: sess})
	return e.do(req)
}

func (e *env) token(form url.Values) (int, map[string]any) {
	req := httptest.NewRequest(http.MethodPost, "/oauth/token", strings.NewReader(form.Encode()))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	rec := e.do(req)
	var out map[string]any
	_ = json.Unmarshal(rec.Body.Bytes(), &out)
	return rec.Code, out
}

// grant runs the whole flow for alice and returns the client and the tokens.
func (e *env) grant(write bool) (string, map[string]any) {
	client := e.register()
	form, ck := e.consentPage(client, "alice")
	form.Set("decision", "approve")
	if write {
		form.Set("write", "on")
	}
	rec := e.postConsent(form, ck, "alice")
	if rec.Code != http.StatusFound {
		e.t.Fatalf("consent: %d %s", rec.Code, rec.Body)
	}
	loc, _ := url.Parse(rec.Header().Get("Location"))
	if loc.Query().Get("state") != "st" || loc.Query().Get("iss") != issuer {
		e.t.Fatalf("redirect: %s", loc)
	}
	code, tok := e.token(url.Values{"grant_type": {"authorization_code"}, "client_id": {client}, "code": {loc.Query().Get("code")},
		"code_verifier": {verifier}, "redirect_uri": {"http://127.0.0.1:54120/callback"}})
	if code != http.StatusOK {
		e.t.Fatalf("token: %d %v", code, tok)
	}
	return client, tok
}

// T9: with no session the page has the links to the sign-in of singlomers-web and stores no row.
func TestSignInPageForABrowserWithNoSession(t *testing.T) {
	e := newEnv(t)
	client := e.register()
	rec := e.do(httptest.NewRequest(http.MethodGet, authorizeURL(client), nil))
	body := rec.Body.String()
	if rec.Code != http.StatusOK || !strings.Contains(body, "Continue with Google") || !strings.Contains(body, "Continue with GitHub") {
		t.Fatalf("sign-in page: %d %s", rec.Code, body)
	}
	if !strings.Contains(body, `href="/auth/github?return_to=%2Foauth%2Fauthorize%3F`) {
		t.Fatalf("no link back to the authorize URL: %s", body)
	}
	if len(rec.Result().Cookies()) != 0 {
		t.Fatal("a request cookie for a browser that singlomers-web does not know")
	}
}

// T9: consent with read and write, the audit row, token exchange, refresh, and code reuse.
func TestConsentTokenAndRefresh(t *testing.T) {
	e := newEnv(t)
	client, tok := e.grant(true)
	if tok["scope"] != "read write" || !strings.HasPrefix(tok["access_token"].(string), "sm_at_") {
		t.Fatalf("tokens: %v", tok)
	}
	info, err := e.srv.Verify(context.Background(), tok["access_token"].(string), nil)
	if err != nil || info.UserID != "7" {
		t.Fatalf("verify: %v %v", info, err)
	}
	var audits int
	for _, c := range e.fake.Recorded() {
		if c.Path == "/api/auth/mcp-grant" && c.User == "7" && strings.Contains(string(c.Body), "Claude Code") {
			audits++
		}
	}
	if audits != 1 {
		t.Fatalf("audit calls: %d", audits)
	}
	code, next := e.token(url.Values{"grant_type": {"refresh_token"}, "client_id": {client}, "refresh_token": {tok["refresh_token"].(string)}})
	if code != http.StatusOK || next["access_token"] == tok["access_token"] {
		t.Fatalf("refresh: %d %v", code, next)
	}
	// the old refresh token again: someone holds a copy, and the grant goes
	code, _ = e.token(url.Values{"grant_type": {"refresh_token"}, "client_id": {client}, "refresh_token": {tok["refresh_token"].(string)}})
	if code != http.StatusBadRequest {
		t.Fatalf("reuse: %d", code)
	}
	if _, err := e.srv.Verify(context.Background(), next["access_token"].(string), nil); err == nil {
		t.Fatal("the grant of a reused refresh token is still active")
	}
}

// T9: an unchecked Write gives a read grant, and a deny goes back with access_denied.
func TestReadOnlyAndDeny(t *testing.T) {
	e := newEnv(t)
	_, tok := e.grant(false)
	if tok["scope"] != "read" {
		t.Fatalf("scope: %v", tok["scope"])
	}
	client := e.register()
	form, ck := e.consentPage(client, "alice")
	form.Set("decision", "deny")
	rec := e.postConsent(form, ck, "alice")
	if !strings.Contains(rec.Header().Get("Location"), "error=access_denied") {
		t.Fatalf("deny: %s", rec.Header().Get("Location"))
	}
}

// T9: the consent form of user A with the cookie of user B gets 403.
func TestConsentOfAnotherUser(t *testing.T) {
	e := newEnv(t)
	e.fake.Sessions["carol"] = 11
	e.fake.Users[11] = &webtest.User{ID: 11, Provider: "github", Login: "carol"}
	client := e.register()
	form, ck := e.consentPage(client, "alice")
	form.Set("decision", "approve")
	if rec := e.postConsent(form, ck, "carol"); rec.Code != http.StatusForbidden {
		t.Fatalf("other user: %d", rec.Code)
	}
}

// T9: singlomers-web that does not answer gives 502 and no row.
func TestAuthorizeWhenWebIsDown(t *testing.T) {
	e := newEnv(t)
	client := e.register()
	e.fake.Close()
	req := httptest.NewRequest(http.MethodGet, authorizeURL(client), nil)
	req.AddCookie(&http.Cookie{Name: "sess", Value: "alice"})
	if rec := e.do(req); rec.Code != http.StatusBadGateway {
		t.Fatalf("down: %d", rec.Code)
	}
}

// T12, open question 42: a refresh for a revoked user fails, and each grant of the user goes.
func TestRefreshOfARevokedUser(t *testing.T) {
	e := newEnv(t)
	client, tok := e.grant(true)
	e.fake.SetRevoked(7, true)
	code, out := e.token(url.Values{"grant_type": {"refresh_token"}, "client_id": {client}, "refresh_token": {tok["refresh_token"].(string)}})
	if code != http.StatusBadRequest || out["error"] != "invalid_grant" {
		t.Fatalf("refresh of a revoked user: %d %v", code, out)
	}
	if _, err := e.srv.Verify(context.Background(), tok["access_token"].(string), nil); err == nil {
		t.Fatal("the access token of a revoked user still works")
	}
	e.fake.SetRevoked(7, false)
	code, _ = e.token(url.Values{"grant_type": {"refresh_token"}, "client_id": {client}, "refresh_token": {tok["refresh_token"].(string)}})
	if code == http.StatusOK {
		t.Fatal("an unrevoke brought the old grant back")
	}
}

// T7: metadata of RFC 9728 and RFC 8414.
func TestMetadata(t *testing.T) {
	e := newEnv(t)
	for _, path := range []string{"/.well-known/oauth-authorization-server", "/.well-known/openid-configuration", "/.well-known/oauth-protected-resource/mcp"} {
		rec := e.do(httptest.NewRequest(http.MethodGet, path, nil))
		var out map[string]any
		_ = json.Unmarshal(rec.Body.Bytes(), &out)
		if rec.Code != http.StatusOK || (out["issuer"] != issuer && out["resource"] != issuer+"/mcp") {
			t.Fatalf("%s: %d %v", path, rec.Code, out)
		}
	}
}

// T7, T27: the store keeps tickets single-use, releases them, and caps the active ones.
func TestTickets(t *testing.T) {
	e := newEnv(t)
	ctx, now := context.Background(), time.Now()
	tk := oauth.Ticket{ID: "t1", UserID: 7, Direction: "up", TargetKind: "sample", Format: "h5ad", UpstreamPath: "/api/samples", ParamsJSON: "{}", MaxBytes: 10, ExpiresAt: now.Add(time.Hour)}
	if err := e.store.CreateTicket(ctx, []byte("h1"), tk, now); err != nil {
		t.Fatal(err)
	}
	results := make(chan error, 2)
	for range 2 {
		go func() { _, err := e.store.ConsumeTicket(ctx, []byte("h1"), "up", now); results <- err }()
	}
	if a, b := <-results, <-results; (a == nil) == (b == nil) {
		t.Fatalf("2 parallel consumes: %v %v", a, b)
	}
	if err := e.store.ReleaseTicket(ctx, "t1"); err != nil {
		t.Fatal(err)
	}
	if _, err := e.store.ConsumeTicket(ctx, []byte("h1"), "up", now); err != nil {
		t.Fatalf("after a release: %v", err)
	}
	_ = e.store.RecordTicketResultID(ctx, "t1", "s1")
	_ = e.store.ReleaseTicket(ctx, "t1")
	if _, err := e.store.ConsumeTicket(ctx, []byte("h1"), "up", now); !errors.Is(err, oauth.ErrTicketGone) {
		t.Fatalf("a ticket with a result was released: %v", err)
	}
	for i := range oauth.MaxActiveTickets {
		tk.ID = "c" + string(rune('A'+i))
		if err := e.store.CreateTicket(ctx, []byte(tk.ID), tk, now); err != nil {
			t.Fatalf("ticket %d: %v", i+1, err)
		}
	}
	tk.ID = "over"
	if err := e.store.CreateTicket(ctx, []byte("over"), tk, now); !errors.Is(err, oauth.ErrTooManyTickets) {
		t.Fatalf("ticket 33: %v", err)
	}
	if err := e.store.RevokeUser(ctx, 7); err != nil {
		t.Fatal(err)
	}
	if _, err := e.store.PeekTicket(ctx, []byte("cA"), "up", now); !errors.Is(err, oauth.ErrTicketGone) {
		t.Fatal("RevokeUser left a ticket")
	}
}

// RFC 8252: Claude Code registers http://localhost/callback and signs in on a port that it picks.
func TestLoopbackRedirectWithAPort(t *testing.T) {
	e := newEnv(t)
	body := `{"redirect_uris":["http://localhost/callback","http://127.0.0.1/callback"],"client_name":"Claude Code"}`
	rec := e.do(httptest.NewRequest(http.MethodPost, "/oauth/register", strings.NewReader(body)))
	var reg struct {
		ClientID string `json:"client_id"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &reg)
	q := url.Values{"client_id": {reg.ClientID}, "redirect_uri": {"http://localhost:51234/callback"}, "response_type": {"code"},
		"code_challenge": {challenge()}, "code_challenge_method": {"S256"}, "state": {"st"}}
	req := httptest.NewRequest(http.MethodGet, "/oauth/authorize?"+q.Encode(), nil)
	req.AddCookie(&http.Cookie{Name: "sess", Value: "alice"})
	page := e.do(req)
	if page.Code != http.StatusOK || !strings.Contains(page.Body.String(), "Signed in as") {
		t.Fatalf("authorize with a port: %d %s", page.Code, page.Body)
	}
	// Chrome applies form-action to the redirect after the post: the origin of the redirect must be in it.
	if csp := page.Header().Get("Content-Security-Policy"); !strings.Contains(csp, "form-action 'self' http://localhost:51234;") {
		t.Fatalf("CSP: %s", csp)
	}
	form := url.Values{"decision": {"approve"}}
	for _, m := range hidden.FindAllStringSubmatch(page.Body.String(), -1) {
		form.Set(m[1], m[2])
	}
	done := e.postConsent(form, page.Result().Cookies()[0], "alice")
	loc, _ := url.Parse(done.Header().Get("Location"))
	if loc.Host != "localhost:51234" || loc.Query().Get("code") == "" {
		t.Fatalf("redirect: %s", loc)
	}
	code, tok := e.token(url.Values{"grant_type": {"authorization_code"}, "client_id": {reg.ClientID}, "code": {loc.Query().Get("code")},
		"code_verifier": {verifier}, "redirect_uri": {"http://localhost:51234/callback"}})
	if code != http.StatusOK || tok["access_token"] == nil {
		t.Fatalf("token: %d %v", code, tok)
	}
	q.Set("redirect_uri", "http://localhost:51234/elsewhere")
	if rec := e.do(httptest.NewRequest(http.MethodGet, "/oauth/authorize?"+q.Encode(), nil)); rec.Code != http.StatusBadRequest {
		t.Fatalf("another path: %d", rec.Code)
	}
}

// A code pasted 9 minutes after the consent still works; after 10 minutes it does not.
func TestCodeLifetimeForPasteBack(t *testing.T) {
	for _, tc := range []struct {
		wait time.Duration
		want int
	}{{9 * time.Minute, http.StatusOK}, {oauth.CodeTTL + time.Second, http.StatusBadRequest}} {
		e := newEnv(t)
		client := e.register()
		form, ck := e.consentPage(client, "alice")
		form.Set("decision", "approve")
		loc, _ := url.Parse(e.postConsent(form, ck, "alice").Header().Get("Location"))
		e.now = e.now.Add(tc.wait)
		code, out := e.token(url.Values{"grant_type": {"authorization_code"}, "client_id": {client}, "code": {loc.Query().Get("code")},
			"code_verifier": {verifier}})
		if code != tc.want {
			t.Errorf("after %s: %d %v", tc.wait, code, out)
		}
	}
}
