// The routes of the OAuth 2.1 server that come from ynab-mcp/internal/oauth/endpoints.go: metadata,
// dynamic client registration, client ID metadata documents, token and revocation.

package oauth

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
)

func (s *Server) protectedResource(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	writeJSON(w, http.StatusOK, map[string]any{
		"resource":                 s.Resource(),
		"authorization_servers":    []string{s.cfg.Issuer},
		"scopes_supported":         []string{ScopeRead, ScopeWrite},
		"bearer_methods_supported": []string{"header"},
		"resource_name":            "singlomers.com",
	})
}

func (s *Server) authorizationServer(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	i := s.cfg.Issuer
	writeJSON(w, http.StatusOK, map[string]any{
		"issuer":                                         i,
		"authorization_endpoint":                         i + "/oauth/authorize",
		"token_endpoint":                                 i + "/oauth/token",
		"registration_endpoint":                          i + "/oauth/register",
		"revocation_endpoint":                            i + "/oauth/revoke",
		"response_types_supported":                       []string{"code"},
		"grant_types_supported":                          []string{"authorization_code", "refresh_token"},
		"code_challenge_methods_supported":               []string{"S256"},
		"token_endpoint_auth_methods_supported":          []string{"none", "client_secret_basic", "client_secret_post"},
		"revocation_endpoint_auth_methods_supported":     []string{"none", "client_secret_basic", "client_secret_post"},
		"scopes_supported":                               []string{ScopeRead, ScopeWrite},
		"client_id_metadata_document_supported":          true,
		"authorization_response_iss_parameter_supported": true,
	})
}

// validRedirect accepts an https URI, or http on a loopback host with any
// port for a client in a terminal. No fragment.
func validRedirect(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil || u.Fragment != "" || u.Host == "" {
		return false
	}
	switch u.Scheme {
	case "https":
		return true
	case "http":
		h := u.Hostname()
		return h == "localhost" || h == "127.0.0.1" || h == "::1"
	}
	// A native app's private-use scheme, such as com.example.app:/callback.
	return false
}

func isLoopback(host string) bool {
	return host == "localhost" || host == "127.0.0.1" || host == "::1"
}

// redirectAllowed reports whether a redirect URI of a request matches a registered one. A loopback http
// URI matches with any port (RFC 8252, section 7.3): a native client, such as Claude Code, registers
// http://localhost/callback and listens on a port that it picks for each sign-in.
func redirectAllowed(registered []string, got string) bool {
	if slices.Contains(registered, got) {
		return true
	}
	g, err := url.Parse(got)
	if err != nil || g.Scheme != "http" || g.Fragment != "" || g.User != nil || !isLoopback(g.Hostname()) {
		return false
	}
	for _, raw := range registered {
		r, err := url.Parse(raw)
		if err != nil || r.Scheme != "http" || !isLoopback(r.Hostname()) {
			continue
		}
		if r.Hostname() == g.Hostname() && r.EscapedPath() == g.EscapedPath() && r.RawQuery == g.RawQuery {
			return true
		}
	}
	return false
}

func clientIP(r *http.Request) string {
	// The ingress sets X-Forwarded-For. Its first address is the client.
	if f := r.Header.Get("X-Forwarded-For"); f != "" {
		return strings.TrimSpace(strings.Split(f, ",")[0])
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

func (s *Server) register(w http.ResponseWriter, r *http.Request) {
	if !s.limiter.allow(clientIP(r), s.cfg.Now()) {
		oauthError(w, http.StatusTooManyRequests, "slow_down", "at most 10 registrations in one hour")
		return
	}
	var in struct {
		RedirectURIs []string `json:"redirect_uris"`
		ClientName   string   `json:"client_name"`
		AuthMethod   string   `json:"token_endpoint_auth_method"`
		GrantTypes   []string `json:"grant_types"`
		ResponseType []string `json:"response_types"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&in); err != nil {
		oauthError(w, http.StatusBadRequest, "invalid_client_metadata", "the body is not JSON")
		return
	}
	if len(in.RedirectURIs) == 0 || len(in.RedirectURIs) > 10 {
		oauthError(w, http.StatusBadRequest, "invalid_redirect_uri", "give 1 to 10 redirect_uris")
		return
	}
	for _, u := range in.RedirectURIs {
		if !validRedirect(u) {
			oauthError(w, http.StatusBadRequest, "invalid_redirect_uri", fmt.Sprintf("%q must be https, or http on a loopback address", u))
			return
		}
	}
	method := in.AuthMethod
	if method == "" {
		method = "none"
	}
	if method != "none" && method != "client_secret_basic" && method != "client_secret_post" {
		oauthError(w, http.StatusBadRequest, "invalid_client_metadata", "token_endpoint_auth_method must be none, client_secret_basic or client_secret_post")
		return
	}
	name := strings.TrimSpace(in.ClientName)
	if name == "" {
		name = "Unnamed client"
	}
	if len(name) > 100 {
		name = name[:100]
	}
	now := s.cfg.Now()
	c := Client{ID: "sm_c_" + random(16), Kind: "dcr", Name: name, RedirectURIs: in.RedirectURIs, CreatedAt: now}
	out := map[string]any{
		"client_id": c.ID, "client_id_issued_at": now.Unix(), "client_name": name, "redirect_uris": in.RedirectURIs,
		"token_endpoint_auth_method": method, "grant_types": []string{"authorization_code", "refresh_token"}, "response_types": []string{"code"},
	}
	if method != "none" {
		secret := random(32)
		c.SecretHash = s.hash(secret)
		out["client_secret"], out["client_secret_expires_at"] = secret, 0
	}
	if err := s.cfg.Store.PutClient(r.Context(), c); err != nil {
		s.cfg.Log.Error("register client", "err", err)
		oauthError(w, http.StatusInternalServerError, "server_error", "could not save the client")
		return
	}
	s.cfg.Log.Info("client registered", "client", c.ID, "name", name)
	writeJSON(w, http.StatusCreated, out)
}

// isMetadataURL reports whether a client_id is a client ID metadata document.
func isMetadataURL(id string) bool {
	u, err := url.Parse(id)
	return err == nil && u.Scheme == "https" && u.Host != "" && u.Path != "" && u.Path != "/"
}

// loadClient returns a registered client, or fetches and caches a client ID
// metadata document.
func (s *Server) loadClient(ctx context.Context, id string) (Client, error) {
	c, err := s.cfg.Store.Client(ctx, id)
	if err == nil && (c.Kind != "cimd" || s.cfg.Now().Sub(c.FetchedAt) < 24*time.Hour) {
		return c, nil
	}
	if !isMetadataURL(id) {
		if err == nil {
			return c, nil
		}
		return c, err
	}
	doc, ferr := s.fetchMetadata(ctx, id)
	if ferr != nil {
		return Client{}, ferr
	}
	now := s.cfg.Now()
	c = Client{ID: id, Kind: "cimd", Name: doc.Name, RedirectURIs: doc.RedirectURIs, CreatedAt: now, FetchedAt: now}
	if err := s.cfg.Store.PutClient(ctx, c); err != nil {
		return c, err
	}
	return c, nil
}

type metadataDoc struct {
	ClientID     string   `json:"client_id"`
	Name         string   `json:"client_name"`
	RedirectURIs []string `json:"redirect_uris"`
}

func (s *Server) fetchMetadata(ctx context.Context, id string) (metadataDoc, error) {
	var doc metadataDoc
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, id, nil)
	if err != nil {
		return doc, err
	}
	req.Header.Set("Accept", "application/json")
	resp, err := s.cfg.MetadataClient.Do(req)
	if err != nil {
		return doc, fmt.Errorf("fetch client metadata: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return doc, fmt.Errorf("fetch client metadata: HTTP %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 64<<10+1))
	if err != nil || len(body) > 64<<10 {
		return doc, errors.New("client metadata is larger than 64 KB")
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return doc, errors.New("client metadata is not JSON")
	}
	if doc.ClientID != id {
		return doc, errors.New("client metadata names another client_id")
	}
	if len(doc.RedirectURIs) == 0 {
		return doc, errors.New("client metadata has no redirect_uris")
	}
	for _, u := range doc.RedirectURIs {
		if !validRedirect(u) {
			return doc, fmt.Errorf("client metadata redirect %q is not allowed", u)
		}
	}
	if strings.TrimSpace(doc.Name) == "" {
		doc.Name = id
	}
	return doc, nil
}

// safeClient refuses to connect to a loopback, private or link-local
// address, so a metadata URL cannot reach the cluster's own services.
func safeClient() *http.Client {
	d := &net.Dialer{Timeout: 5 * time.Second, Control: func(_, address string, _ syscall.RawConn) error {
		host, _, err := net.SplitHostPort(address)
		if err != nil {
			return err
		}
		ip := net.ParseIP(host)
		if ip == nil || ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsUnspecified() || ip.IsMulticast() {
			return fmt.Errorf("address %s is not allowed", host)
		}
		return nil
	}}
	return &http.Client{
		Timeout:       5 * time.Second,
		Transport:     &http.Transport{DialContext: d.DialContext, TLSHandshakeTimeout: 5 * time.Second},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
}

// clientAuth checks the client of a token or revoke request.
func (s *Server) clientAuth(r *http.Request) (Client, bool) {
	id, secret, basic := r.BasicAuth()
	if !basic {
		id, secret = r.PostForm.Get("client_id"), r.PostForm.Get("client_secret")
	}
	if id == "" {
		return Client{}, false
	}
	c, err := s.loadClient(r.Context(), id)
	if err != nil {
		return Client{}, false
	}
	if c.SecretHash != nil {
		return c, secret != "" && equalString(string(s.hash(secret)), string(c.SecretHash))
	}
	return c, true
}

func s256(verifier string) string {
	sum := sha256.Sum256([]byte(verifier))
	return base64.RawURLEncoding.EncodeToString(sum[:])
}

func (s *Server) issue(ctx context.Context, w http.ResponseWriter, g Grant, refreshOld []byte) {
	now := s.cfg.Now()
	at, rt := accessPrefix+random(32), refreshPrefix+random(32)
	tokens := []Token{
		{Hash: s.hash(at), GrantID: g.ID, Kind: "access", ExpiresAt: now.Add(s.cfg.AccessTTL)},
		{Hash: s.hash(rt), GrantID: g.ID, Kind: "refresh", ExpiresAt: now.Add(s.cfg.RefreshTTL)},
	}
	var err error
	if refreshOld != nil {
		_, err = s.cfg.Store.Rotate(ctx, refreshOld, now, tokens...)
	} else {
		err = s.cfg.Store.AddTokens(ctx, tokens...)
	}
	switch {
	case errors.Is(err, ErrTokenReused):
		s.cfg.Log.Warn("refresh token used again: grant revoked", "grant", g.ID)
		oauthError(w, http.StatusBadRequest, "invalid_grant", "the refresh token was used before; the grant is revoked")
		return
	case errors.Is(err, ErrNotFound):
		oauthError(w, http.StatusBadRequest, "invalid_grant", "the refresh token is not valid")
		return
	case err != nil:
		s.cfg.Log.Error("issue tokens", "err", err)
		oauthError(w, http.StatusInternalServerError, "server_error", "could not issue tokens")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"access_token": at, "token_type": "Bearer", "expires_in": int(s.cfg.AccessTTL.Seconds()),
		"refresh_token": rt, "scope": g.Scope,
	})
}

func (s *Server) token(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 64<<10)
	if err := r.ParseForm(); err != nil {
		oauthError(w, http.StatusBadRequest, "invalid_request", "the body is not a form")
		return
	}
	c, ok := s.clientAuth(r)
	if !ok {
		w.Header().Set("WWW-Authenticate", `Basic realm="singlomers-mcp"`)
		oauthError(w, http.StatusUnauthorized, "invalid_client", "unknown client or wrong secret")
		return
	}
	ctx, now := r.Context(), s.cfg.Now()
	switch r.PostForm.Get("grant_type") {
	case "authorization_code":
		req, err := s.cfg.Store.TakeCode(ctx, s.hash(r.PostForm.Get("code")), now)
		if errors.Is(err, ErrCodeReused) {
			_ = s.cfg.Store.Revoke(ctx, req.GrantID, now)
			s.cfg.Log.Warn("authorization code used again: grant revoked", "grant", req.GrantID)
			oauthError(w, http.StatusBadRequest, "invalid_grant", "the code was used before; the grant is revoked")
			return
		}
		if err != nil || req.ClientID != c.ID || !req.ExpiresAt.After(now) {
			oauthError(w, http.StatusBadRequest, "invalid_grant", "the code is not valid or has expired")
			return
		}
		if r.PostForm.Get("redirect_uri") != "" && r.PostForm.Get("redirect_uri") != req.RedirectURI {
			oauthError(w, http.StatusBadRequest, "invalid_grant", "redirect_uri does not match")
			return
		}
		if v := r.PostForm.Get("code_verifier"); v == "" || !equalString(s256(v), req.CodeChallenge) {
			oauthError(w, http.StatusBadRequest, "invalid_grant", "code_verifier does not match the code_challenge")
			return
		}
		if res := r.PostForm.Get("resource"); res != "" && res != s.Resource() {
			oauthError(w, http.StatusBadRequest, "invalid_target", "the resource must be "+s.Resource())
			return
		}
		g, err := s.cfg.Store.Grant(ctx, req.GrantID)
		if err != nil || !g.Active() {
			oauthError(w, http.StatusBadRequest, "invalid_grant", "the grant is not active")
			return
		}
		s.issue(ctx, w, g, nil)
	case "refresh_token":
		rt := r.PostForm.Get("refresh_token")
		t, g, err := s.cfg.Store.Token(ctx, s.hash(rt))
		if err != nil || t.Kind != "refresh" || g.ClientID != c.ID {
			oauthError(w, http.StatusBadRequest, "invalid_grant", "the refresh token is not valid")
			return
		}
		// A revoked user gets no new token: singlomers-web checks the user (open question 42).
		if err := s.cfg.Web.CheckUser(ctx, g.UserID); err != nil {
			if errors.Is(err, webclient.ErrRevoked) {
				oauthError(w, http.StatusBadRequest, "invalid_grant", "the user of this grant is revoked")
				return
			}
			s.cfg.Log.Warn("refresh: user check failed", "grant", g.ID, "err", err)
			oauthError(w, http.StatusServiceUnavailable, "temporarily_unavailable", "singlomers.com did not answer: try again")
			return
		}
		s.issue(ctx, w, g, s.hash(rt))
	default:
		oauthError(w, http.StatusBadRequest, "unsupported_grant_type", "grant_type must be authorization_code or refresh_token")
	}
}

func (s *Server) revoke(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 64<<10)
	if err := r.ParseForm(); err != nil {
		oauthError(w, http.StatusBadRequest, "invalid_request", "the body is not a form")
		return
	}
	c, ok := s.clientAuth(r)
	if !ok {
		oauthError(w, http.StatusUnauthorized, "invalid_client", "unknown client or wrong secret")
		return
	}
	// RFC 7009: an unknown token is not an error.
	if _, g, err := s.cfg.Store.Token(r.Context(), s.hash(r.PostForm.Get("token"))); err == nil && g.ClientID == c.ID {
		if err := s.cfg.Store.Revoke(r.Context(), g.ID, s.cfg.Now()); err != nil {
			oauthError(w, http.StatusInternalServerError, "server_error", "could not revoke")
			return
		}
		s.cfg.Log.Info("grant revoked by its client", "grant", g.ID)
	}
	w.WriteHeader(http.StatusOK)
}

// grantScope is the scope a grant gets: read, plus write when the client asked for it and the user left
// it checked (open question 16).
func (s *Server) grantScope(asked string, writeChecked bool) string {
	if writeChecked && slices.Contains(scopes(asked), ScopeWrite) {
		return ScopeRead + " " + ScopeWrite
	}
	return ScopeRead
}
