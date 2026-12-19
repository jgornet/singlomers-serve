// Package webtest is a fake singlomers-web for the tests of singlomers-mcp. It checks the key and the user
// of each call as require_user does, and it records each request.
package webtest

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
)

// Key is the MCP_KEY of the fake.
const Key = "kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk"

// User is a user of the fake.
type User struct {
	ID       int64
	Provider string
	Login    string
	Revoked  bool
}

// Call is 1 recorded request.
type Call struct {
	Method, Path, Query, ContentType, User, Key, Forwarded, Host string
	Bytes                                                        int
	Body                                                         []byte
}

// Fake is the fake server.
type Fake struct {
	*httptest.Server
	mu       sync.Mutex
	Users    map[int64]*User
	Sessions map[string]int64 // session cookie value -> user
	Calls    []Call
	// Routes answer a "METHOD /path" with a JSON body. A missing route answers 404.
	Routes map[string]func(w http.ResponseWriter, r *http.Request, user *User)
}

// New starts a fake with alice (7, signed in by the cookie "sess=alice") and bob (9, revoked).
func New() *Fake {
	f := &Fake{
		Users:    map[int64]*User{7: {ID: 7, Provider: "github", Login: "alice"}, 9: {ID: 9, Provider: "google", Login: "bob", Revoked: true}},
		Sessions: map[string]int64{"alice": 7, "bob": 9},
		Routes:   map[string]func(http.ResponseWriter, *http.Request, *User){},
	}
	f.Server = httptest.NewServer(http.HandlerFunc(f.serve))
	return f
}

// JSON answers a JSON body.
func JSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// Recorded returns a copy of the calls.
func (f *Fake) Recorded() []Call {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]Call(nil), f.Calls...)
}

// SetRevoked revokes or restores a user.
func (f *Fake) SetRevoked(id int64, revoked bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Users[id].Revoked = revoked
}

func (f *Fake) serve(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	f.mu.Lock()
	f.Calls = append(f.Calls, Call{
		Method: r.Method, Path: r.URL.Path, Query: r.URL.RawQuery, ContentType: r.Header.Get("Content-Type"),
		User: r.Header.Get("X-Singlomers-Mcp-User"), Key: r.Header.Get("X-Singlomers-Mcp-Key"),
		Forwarded: r.Header.Get("X-Forwarded-For"), Host: r.Host, Bytes: len(body), Body: body,
	})
	f.mu.Unlock()
	if r.URL.Path == "/api/auth/me" {
		f.me(w, r)
		return
	}
	if !strings.HasPrefix(r.URL.Path, "/api/") {
		JSON(w, http.StatusNotFound, map[string]string{"error": "not found"})
		return
	}
	if r.Header.Get("X-Singlomers-Mcp-Key") != Key {
		JSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}
	id, _ := strconv.ParseInt(r.Header.Get("X-Singlomers-Mcp-User"), 10, 64)
	f.mu.Lock()
	u := f.Users[id]
	revoked := u == nil || u.Revoked
	f.mu.Unlock()
	if revoked {
		w.Header().Set("X-Singlomers-User", "revoked")
		JSON(w, http.StatusForbidden, map[string]string{"error": "Your access to singlomers.com has been revoked."})
		return
	}
	if h, ok := f.Routes[r.Method+" "+r.URL.Path]; ok {
		r.Body = io.NopCloser(strings.NewReader(string(body)))
		h(w, r, u)
		return
	}
	switch r.Method + " " + r.URL.Path {
	case "GET /api/config":
		JSON(w, http.StatusOK, map[string]any{"training_enabled": true})
	case "POST /api/auth/mcp-grant":
		JSON(w, http.StatusOK, map[string]any{"recorded": true})
	default:
		JSON(w, http.StatusNotFound, map[string]string{"error": "no route " + r.URL.Path})
	}
}

func (f *Fake) me(w http.ResponseWriter, r *http.Request) {
	ck, err := r.Cookie("sess")
	f.mu.Lock()
	defer f.mu.Unlock()
	out := map[string]any{"auth_enabled": true, "authenticated": false, "providers": []string{"google", "github"}, "user": nil}
	if err == nil {
		if id, ok := f.Sessions[ck.Value]; ok && !f.Users[id].Revoked {
			u := f.Users[id]
			out["authenticated"] = true
			out["user"] = map[string]any{"id": u.ID, "provider": u.Provider, "login": u.Login, "name": u.Login}
		}
	}
	JSON(w, http.StatusOK, out)
}
