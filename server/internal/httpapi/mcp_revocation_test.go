package httpapi_test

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

	"github.com/jgornet/singlomers-serve/server/internal/auth"
	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
)

// T12: the real access guard and the real client of the agent server. An SQL statement revokes or deletes the user,
// so nothing else removes the grants.
func TestRevocationReachesTheAgentServer(t *testing.T) {
	const key, secret, callback = "mcp-key", "session-secret", "http://127.0.0.1:54120/callback"
	ctx := context.Background()
	srv, st, _ := newTestServer(t, httpapi.Config{
		AllowedHosts: []string{"singlomers.com"}, AuthRequired: true, MCPKey: key, SessionSecret: secret,
	})
	web := httptest.NewServer(srv.Routes())
	t.Cleanup(web.Close)
	grants, err := oauth.Open(ctx, filepath.Join(t.TempDir(), "oauth.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { grants.Close() })
	var revoked []int64
	client := &webclient.Client{
		BaseURL: web.URL, PublicHost: "singlomers.com", MCPKey: key, HTTP: web.Client(),
		OnRevoked: func(ctx context.Context, id int64) error {
			revoked = append(revoked, id)
			return grants.RevokeUser(ctx, id)
		},
	}
	agent, err := oauth.New(oauth.Config{Issuer: "https://singlomers.com", ServerKey: []byte(strings.Repeat("x", 32)), Store: grants, Web: client})
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	agent.Register(mux)
	send := func(method, path string, form url.Values, cookies ...*http.Cookie) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, strings.NewReader(form.Encode()))
		req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
		for _, c := range cookies {
			req.AddCookie(c)
		}
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		return rec
	}
	token := func(form url.Values) (int, map[string]any) {
		rec, out := send("POST", "/oauth/token", form), map[string]any{}
		_ = json.Unmarshal(rec.Body.Bytes(), &out)
		return rec.Code, out
	}

	// signIn makes a user with a session and gives an agent a grant of that user.
	hidden := regexp.MustCompile(`name="(request_id|csrf)" value="([^"]+)"`)
	signIn := func(login string) (id int64, refresh func() (int, map[string]any)) {
		t.Helper()
		if err := st.Pool().QueryRow(ctx, `INSERT INTO users (provider, subject, login, name) VALUES ('github', $1, $1, $1) RETURNING id`, login).Scan(&id); err != nil {
			t.Fatal(err)
		}
		if _, err := st.Pool().Exec(ctx, `INSERT INTO sessions (id, user_id, expires_at) VALUES ($1, $2, now() + interval '1 hour')`,
			auth.SessionTokenHash(secret, login), id); err != nil {
			t.Fatal(err)
		}
		session := &http.Cookie{Name: auth.SessionCookieName(false), Value: login}
		rec := httptest.NewRecorder()
		register := httptest.NewRequest("POST", "/oauth/register", strings.NewReader(`{"redirect_uris":["`+callback+`"],"client_name":"Agent"}`))
		mux.ServeHTTP(rec, register)
		var made struct {
			ClientID string `json:"client_id"`
		}
		_ = json.Unmarshal(rec.Body.Bytes(), &made)
		const verifier = "verifier-verifier-verifier-verifier-verifier-0123"
		sum := sha256.Sum256([]byte(verifier))
		page := send("GET", "/oauth/authorize?"+url.Values{
			"client_id": {made.ClientID}, "redirect_uri": {callback}, "response_type": {"code"}, "state": {"st"}, "scope": {"read"},
			"code_challenge": {base64.RawURLEncoding.EncodeToString(sum[:])}, "code_challenge_method": {"S256"},
		}.Encode(), nil, session)
		form := url.Values{"decision": {"approve"}}
		for _, m := range hidden.FindAllStringSubmatch(page.Body.String(), -1) {
			form.Set(m[1], m[2])
		}
		if len(page.Result().Cookies()) == 0 {
			t.Fatalf("consent page: %d %s", page.Code, page.Body)
		}
		consent := send("POST", "/oauth/consent", form, page.Result().Cookies()[0], session)
		location, _ := url.Parse(consent.Header().Get("Location"))
		code, tokens := token(url.Values{"grant_type": {"authorization_code"}, "client_id": {made.ClientID},
			"code": {location.Query().Get("code")}, "code_verifier": {verifier}, "redirect_uri": {callback}})
		if code != 200 {
			t.Fatalf("token: %d %v, consent %d %s", code, tokens, consent.Code, consent.Body)
		}
		return id, func() (int, map[string]any) {
			code, out := token(url.Values{"grant_type": {"refresh_token"}, "client_id": {made.ClientID}, "refresh_token": {tokens["refresh_token"].(string)}})
			if code == 200 {
				tokens = out
			}
			return code, out
		}
	}

	exec := func(sql string, args ...any) {
		t.Helper()
		if _, err := st.Pool().Exec(ctx, sql, args...); err != nil {
			t.Fatal(err)
		}
	}
	alice, refreshAlice := signIn("alice")
	bob, refreshBob := signIn("bob")
	if code, out := refreshAlice(); code != 200 {
		t.Fatalf("refresh of an active user: %d %v", code, out)
	}

	exec(`ALTER TABLE users RENAME TO users_away`)
	if err := client.CheckUser(ctx, alice); err == nil || errors.Is(err, webclient.ErrRevoked) {
		t.Errorf("a database fault gives %v", err)
	}
	if code, out := refreshAlice(); code != 503 || len(revoked) != 0 {
		t.Errorf("refresh with a database fault: %d %v, revoked %v", code, out, revoked)
	}
	exec(`ALTER TABLE users_away RENAME TO users`)
	for name, header := range map[string][2]string{"a wrong key": {"other", "1"}, "a bad user": {key, "x"}} {
		req, _ := http.NewRequest("GET", web.URL+"/api/config", nil)
		req.Host = "singlomers.com"
		req.Header.Set("X-Singlomers-Mcp-Key", header[0])
		req.Header.Set("X-Singlomers-Mcp-User", header[1])
		resp, err := web.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != 403 || resp.Header.Get("X-Singlomers-User") != "" {
			t.Errorf("%s: %d with the header %q", name, resp.StatusCode, resp.Header.Get("X-Singlomers-User"))
		}
	}
	if code, _ := refreshAlice(); code != 200 {
		t.Fatalf("the grant is lost after the faults: %d", code)
	}

	exec(`UPDATE users SET revoked = TRUE WHERE id = $1`, alice)
	exec(`DELETE FROM users WHERE id = $1`, bob)
	for _, tc := range []struct {
		id      int64
		refresh func() (int, map[string]any)
	}{{alice, refreshAlice}, {bob, refreshBob}} {
		revoked = nil
		if code, out := tc.refresh(); code != 400 || out["error"] != "invalid_grant" || len(revoked) != 1 || revoked[0] != tc.id {
			t.Errorf("refresh of user %d: %d %v, revoked %v", tc.id, code, out, revoked)
		}
		if err := client.CheckUser(ctx, tc.id); !errors.Is(err, webclient.ErrRevoked) {
			t.Errorf("user %d: %v", tc.id, err)
		}
	}
}
