package oauth

import (
	"errors"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth/pages"
)

func (s *Server) host() string {
	u, err := url.Parse(s.cfg.Issuer)
	if err != nil {
		return s.cfg.Issuer
	}
	return u.Host
}

// refused shows a plain error page. No grant is made.
func (s *Server) refused(w http.ResponseWriter, status int, reason string) {
	_ = pages.WriteRefused(w, status, pages.Refused{Host: s.host(), Reason: reason})
}

// back redirects to the checked redirect URI of the client with params, state and iss (RFC 9207).
func (s *Server) back(w http.ResponseWriter, r *http.Request, redirect, state string, params url.Values) {
	u, err := url.Parse(redirect)
	if err != nil {
		s.refused(w, http.StatusBadRequest, "The redirect address is not valid")
		return
	}
	q := u.Query()
	for k, v := range params {
		q[k] = v
	}
	if state != "" {
		q.Set("state", state)
	}
	q.Set("iss", s.cfg.Issuer)
	u.RawQuery = q.Encode()
	http.Redirect(w, r, u.String(), http.StatusFound)
}

func (s *Server) setCookie(w http.ResponseWriter, value string, maxAge int) {
	http.SetCookie(w, &http.Cookie{Name: s.cookie, Value: value, Path: "/", MaxAge: maxAge, HttpOnly: true, Secure: s.secure, SameSite: http.SameSiteLaxMode})
}

// originOf is scheme://host[:port] of a checked redirect URI.
func originOf(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	return u.Scheme + "://" + u.Host
}

func hostOf(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	return u.Host
}

// authorize checks the request of a client. A browser with no session of singlomers-web gets Views, Sign in,
// with links to the sign-in of singlomers-web that come back here. A signed-in user gets Views, Consent.
func (s *Server) authorize(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	ctx, now := r.Context(), s.cfg.Now()
	c, err := s.loadClient(ctx, q.Get("client_id"))
	if err != nil {
		s.cfg.Log.Warn("authorize: unknown client", "client", q.Get("client_id"), "err", err)
		s.refused(w, http.StatusBadRequest, "Unknown client")
		return
	}
	redirect := q.Get("redirect_uri")
	if redirect == "" && len(c.RedirectURIs) == 1 {
		redirect = c.RedirectURIs[0]
	}
	if !redirectAllowed(c.RedirectURIs, redirect) {
		s.refused(w, http.StatusBadRequest, "A redirect address that the client did not register")
		return
	}
	// From here an error goes back to the client.
	state := q.Get("state")
	fail := func(code, desc string) {
		s.back(w, r, redirect, state, url.Values{"error": {code}, "error_description": {desc}})
	}
	if q.Get("response_type") != "code" {
		fail("unsupported_response_type", "response_type must be code")
		return
	}
	if q.Get("code_challenge") == "" || q.Get("code_challenge_method") != "S256" {
		fail("invalid_request", "PKCE with code_challenge_method S256 is required")
		return
	}
	if res := q.Get("resource"); res != "" && res != s.Resource() {
		fail("invalid_target", "the resource must be "+s.Resource())
		return
	}
	var asked []string
	for _, sc := range scopes(q.Get("scope")) {
		if (sc == ScopeRead || sc == ScopeWrite) && !slices.Contains(asked, sc) {
			asked = append(asked, sc)
		}
	}
	if len(asked) == 0 {
		asked = []string{ScopeRead, ScopeWrite}
	}
	if !slices.Contains(asked, ScopeRead) {
		asked = append([]string{ScopeRead}, asked...)
	}
	me, err := s.cfg.Web.WhoIs(ctx, r)
	if err != nil {
		s.cfg.Log.Warn("authorize: /api/auth/me failed", "err", err)
		s.refused(w, http.StatusBadGateway, "singlomers.com did not answer: try again")
		return
	}
	if !me.Authenticated || me.User == nil {
		// Views, Sign in. No row is stored for a browser that singlomers-web does not know.
		back := "/oauth/authorize?" + r.URL.RawQuery
		links := make([]pages.Provider, 0, len(me.Providers))
		for _, p := range me.Providers {
			links = append(links, pages.Provider{Name: providerName(p), URL: "/auth/" + url.PathEscape(p) + "?return_to=" + url.QueryEscape(back)})
		}
		_ = pages.WriteSignIn(w, pages.SignIn{Host: s.host(), ClientName: c.Name, Providers: links})
		return
	}
	browser := random(32)
	req := Request{
		ID: "sm_r_" + random(16), ClientID: c.ID, RedirectURI: redirect, ClientState: state, CodeChallenge: q.Get("code_challenge"),
		Scope: strings.Join(asked, " "), Resource: s.Resource(), BrowserHash: s.hash(browser), UserID: me.User.ID,
		ExpiresAt: now.Add(10 * time.Minute),
	}
	if err := s.cfg.Store.PutRequest(ctx, req); err != nil {
		s.cfg.Log.Error("authorize: save request", "err", err)
		fail("server_error", "could not start the authorization")
		return
	}
	s.setCookie(w, browser, 600)
	d := pages.Consent{
		Host: s.host(), ClientName: c.Name, RedirectHost: hostOf(redirect), RedirectURI: redirect, RedirectOrigin: originOf(redirect),
		ShowWrite: slices.Contains(asked, ScopeWrite), WriteChecked: true,
		UserLogin: me.User.Login, UserProvider: providerName(me.User.Provider),
		RequestID: req.ID, CSRF: s.mac("csrf", req.ID, browser),
	}
	if c.Kind == "cimd" {
		d.Verified, d.VerifiedHost = true, hostOf(c.ID)
	}
	_ = pages.WriteConsent(w, d)
}

// CodeTTL is the lifetime of an authorization code: 10 minutes, the longest that RFC 6749 recommends.
// A client on a machine with no browser (Claude Code over SSH) gets its code by a paste of the
// redirect URL, which takes longer than a redirect. The code stays single-use and bound to PKCE.
const CodeTTL = 10 * time.Minute

func providerName(p string) string {
	switch p {
	case "github":
		return "GitHub"
	case "google":
		return "Google"
	}
	return p
}

// pending loads the request of a consent form and checks its cookie.
func (s *Server) pending(w http.ResponseWriter, r *http.Request, id string) (Request, string, bool) {
	req, err := s.cfg.Store.Request(r.Context(), id)
	if err != nil || !req.ExpiresAt.After(s.cfg.Now()) || req.CodeHash != nil {
		s.refused(w, http.StatusBadRequest, "The authorization has expired or was used. Start again from the client.")
		return req, "", false
	}
	ck, err := r.Cookie(s.cookie)
	if err != nil || !equalString(string(s.hash(ck.Value)), string(req.BrowserHash)) {
		s.refused(w, http.StatusBadRequest, "The authorization started in a different browser. Start again from the client in this browser.")
		return req, "", false
	}
	return req, ck.Value, true
}

// consent takes the decision of the consent page. It asks singlomers-web again who the browser is, and
// refuses a user that is not the user of the request.
func (s *Server) consent(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 16<<10)
	if err := r.ParseForm(); err != nil {
		s.refused(w, http.StatusBadRequest, "The form is not valid")
		return
	}
	req, browser, ok := s.pending(w, r, r.PostForm.Get("request_id"))
	if !ok {
		return
	}
	if !equalString(r.PostForm.Get("csrf"), s.mac("csrf", req.ID, browser)) {
		s.refused(w, http.StatusForbidden, "The form did not come from this authorization")
		return
	}
	ctx, now := r.Context(), s.cfg.Now()
	me, err := s.cfg.Web.WhoIs(ctx, r)
	if err != nil || !me.Authenticated || me.User == nil || me.User.ID != req.UserID {
		s.refused(w, http.StatusForbidden, "Sign in again as the user who opened this page")
		return
	}
	if r.PostForm.Get("decision") != "approve" {
		s.setCookie(w, "", -1)
		s.back(w, r, req.RedirectURI, req.ClientState, url.Values{"error": {"access_denied"}, "error_description": {"the user denied the request"}})
		return
	}
	scope := s.grantScope(req.Scope, r.PostForm.Get("write") == "on")
	g := Grant{ID: "sm_g_" + random(12), ClientID: req.ClientID, Scope: scope, UserID: req.UserID,
		UserLabel: me.User.Provider + ":" + me.User.Login, CreatedAt: now}
	code := random(32)
	if err := s.cfg.Store.CreateGrant(ctx, req.ID, g, s.hash(code), now.Add(CodeTTL)); err != nil {
		if errors.Is(err, ErrNotFound) {
			s.refused(w, http.StatusBadRequest, "The authorization has expired or was used. Start again from the client.")
			return
		}
		s.cfg.Log.Error("create grant", "err", err)
		s.refused(w, http.StatusInternalServerError, "The server could not save the grant")
		return
	}
	clientName := req.ClientID
	if c, err := s.cfg.Store.Client(ctx, req.ClientID); err == nil {
		clientName = c.Name
	}
	if err := s.cfg.Web.RecordGrant(ctx, req.UserID, clientName, scope); err != nil {
		s.cfg.Log.Warn("the audit row of a grant was not written", "user", req.UserID, "err", err)
	}
	s.setCookie(w, "", -1)
	s.cfg.Log.Info("grant approved", "grant", g.ID, "client", req.ClientID, "scope", scope, "user", req.UserID)
	s.back(w, r, req.RedirectURI, req.ClientState, url.Values{"code": {code}})
}
