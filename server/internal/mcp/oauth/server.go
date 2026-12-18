// Package oauth is the OAuth 2.1 authorization server of singlomers-mcp for agents
// (designs/agent-mcp.org, Design, Go sidecar topology and OAuth 2.1 for agents). It has no sign-in of
// its own: singlomers-web signs users in, and this server asks it who the browser is (open question 34).
// The routes of metadata, registration, token and revocation come from ynab-mcp.
package oauth

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/auth"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
)

// Scopes of a grant (open question 16).
const (
	ScopeRead  = "read"
	ScopeWrite = "write"
)

// Token prefixes.
const (
	accessPrefix  = "sm_at_"
	refreshPrefix = "sm_rt_"
)

// Config configures the authorization server.
type Config struct {
	Issuer     string // https://singlomers.com
	ServerKey  []byte
	Store      *Store
	Web        *webclient.Client
	AccessTTL  time.Duration
	RefreshTTL time.Duration
	Now        func() time.Time
	Log        *slog.Logger
	// MetadataClient fetches client ID metadata documents. Nil means a client that refuses private addresses.
	MetadataClient *http.Client
}

// Server is the authorization server.
type Server struct {
	cfg       Config
	tokenKey  []byte
	cookieKey []byte
	secure    bool
	cookie    string
	limiter   *limiter
}

// New returns a Server.
func New(cfg Config) (*Server, error) {
	if cfg.Issuer == "" || cfg.Store == nil || cfg.Web == nil || len(cfg.ServerKey) < 32 {
		return nil, errors.New("oauth: Issuer, Store, Web and a 32-byte ServerKey are required")
	}
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.Log == nil {
		cfg.Log = slog.New(slog.DiscardHandler)
	}
	if cfg.AccessTTL == 0 {
		cfg.AccessTTL = time.Hour
	}
	if cfg.RefreshTTL == 0 {
		cfg.RefreshTTL = 90 * 24 * time.Hour
	}
	if cfg.MetadataClient == nil {
		cfg.MetadataClient = safeClient()
	}
	cfg.Issuer = strings.TrimRight(cfg.Issuer, "/")
	s := &Server{cfg: cfg, tokenKey: Derive(cfg.ServerKey, "token"), cookieKey: Derive(cfg.ServerKey, "cookie"), limiter: newLimiter(10, time.Hour)}
	// A __Host- cookie needs https. A local http issuer is for tests and development only.
	s.secure = strings.HasPrefix(cfg.Issuer, "https://")
	s.cookie = "singlomers_mcp_req"
	if s.secure {
		s.cookie = "__Host-singlomers_mcp_req"
	}
	return s, nil
}

// Resource is the URL of the MCP endpoint.
func (s *Server) Resource() string { return s.cfg.Issuer + "/mcp" }

// ResourceMetadataURL is the URL in WWW-Authenticate.
func (s *Server) ResourceMetadataURL() string {
	return s.cfg.Issuer + "/.well-known/oauth-protected-resource/mcp"
}

// Register adds the routes of the authorization server to mux.
func (s *Server) Register(mux *http.ServeMux) {
	mux.HandleFunc("GET /.well-known/oauth-protected-resource", s.protectedResource)
	mux.HandleFunc("GET /.well-known/oauth-protected-resource/mcp", s.protectedResource)
	mux.HandleFunc("GET /.well-known/oauth-authorization-server", s.authorizationServer)
	mux.HandleFunc("GET /.well-known/openid-configuration", s.authorizationServer)
	mux.HandleFunc("POST /oauth/register", s.register)
	mux.HandleFunc("POST /oauth/token", s.token)
	mux.HandleFunc("POST /oauth/revoke", s.revoke)
	mux.HandleFunc("GET /oauth/authorize", s.authorize)
	mux.HandleFunc("POST /oauth/consent", s.consent)
}

// Derive gives a subkey of the server key for 1 use: token, cookie or ticket.
func Derive(key []byte, label string) []byte {
	m := hmac.New(sha256.New, key)
	m.Write([]byte("singlomers-mcp/" + label))
	return m.Sum(nil)
}

func (s *Server) hash(v string) []byte {
	m := hmac.New(sha256.New, s.tokenKey)
	m.Write([]byte(v))
	return m.Sum(nil)
}

func (s *Server) mac(parts ...string) string {
	m := hmac.New(sha256.New, s.cookieKey)
	m.Write([]byte(strings.Join(parts, "\x00")))
	return base64.RawURLEncoding.EncodeToString(m.Sum(nil))
}

func random(n int) string {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return base64.RawURLEncoding.EncodeToString(b)
}

func equalString(a, b string) bool { return subtle.ConstantTimeCompare([]byte(a), []byte(b)) == 1 }

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// oauthError writes an error of RFC 6749.
func oauthError(w http.ResponseWriter, status int, code, desc string) {
	writeJSON(w, status, map[string]string{"error": code, "error_description": desc})
}

func scopes(s string) []string { return strings.Fields(s) }

// Verify checks a bearer token for /mcp. TokenInfo.UserID is the users.id of singlomers-web as a decimal
// string. It does not check revocation: the loopback call of each tool does, through require_user.
func (s *Server) Verify(ctx context.Context, token string, _ *http.Request) (*auth.TokenInfo, error) {
	now := s.cfg.Now()
	if !strings.HasPrefix(token, accessPrefix) {
		return nil, auth.ErrInvalidToken
	}
	t, g, err := s.cfg.Store.Token(ctx, s.hash(token))
	if errors.Is(err, ErrNotFound) {
		return nil, auth.ErrInvalidToken
	}
	if err != nil {
		return nil, err
	}
	if t.Kind != "access" || !g.Active() || !t.ExpiresAt.After(now) {
		return nil, auth.ErrInvalidToken
	}
	if err := s.cfg.Store.Touch(ctx, g.ID, now); err != nil {
		s.cfg.Log.Warn("touch grant", "grant", g.ID, "err", err)
	}
	return &auth.TokenInfo{Scopes: scopes(g.Scope), Expiration: t.ExpiresAt, UserID: strconv.FormatInt(g.UserID, 10)}, nil
}

// limiter allows n events in a window for each key.
type limiter struct {
	mu     sync.Mutex
	n      int
	window time.Duration
	seen   map[string][]time.Time
}

func newLimiter(n int, window time.Duration) *limiter {
	return &limiter{n: n, window: window, seen: map[string][]time.Time{}}
}

func (l *limiter) allow(key string, now time.Time) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	var kept []time.Time
	for _, t := range l.seen[key] {
		if now.Sub(t) < l.window {
			kept = append(kept, t)
		}
	}
	if len(kept) >= l.n {
		l.seen[key] = kept
		return false
	}
	l.seen[key] = append(kept, now)
	return true
}
