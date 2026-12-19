package httpapi

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/auth"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

const (
	sessionTTLSeconds = 7 * 86400
	flowTTLSeconds    = 600

	googleAuthURL     = "https://accounts.google.com/o/oauth2/v2/auth"
	googleTokenURL    = "https://oauth2.googleapis.com/token"
	googleUserinfoURL = "https://openidconnect.googleapis.com/v1/userinfo"

	githubAuthURL   = "https://github.com/login/oauth/authorize"
	githubTokenURL  = "https://github.com/login/oauth/access_token"
	githubUserURL   = "https://api.github.com/user"
	githubEmailsURL = "https://api.github.com/user/emails"
)

func randomURLToken(n int) string {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return base64.RawURLEncoding.EncodeToString(b)
}

func pkceChallenge(verifier string) string {
	sum := sha256.Sum256([]byte(verifier))
	return base64.RawURLEncoding.EncodeToString(sum[:])
}

func (s *HTTPServer) configuredProviders() []string {
	out := []string{}
	if s.cfg.GoogleClientID != "" && s.cfg.GoogleClientSecret != "" {
		out = append(out, "google")
	}
	if s.cfg.GitHubClientID != "" && s.cfg.GitHubClientSecret != "" {
		out = append(out, "github")
	}
	return out
}

func (s *HTTPServer) hasProvider(provider string) bool {
	for _, p := range s.configuredProviders() {
		if p == provider {
			return true
		}
	}
	return false
}

func (s *HTTPServer) publicBaseURL(r *http.Request) string {
	if s.cfg.PublicURL != "" {
		return strings.TrimRight(s.cfg.PublicURL, "/")
	}
	scheme := "http"
	if auth.IsSecureRequest(r, s.cfg.PublicURL) {
		scheme = "https"
	}
	return scheme + "://" + r.Host
}

func (s *HTTPServer) isConfiguredAdmin(provider, login, email string) bool {
	if email != "" {
		le := strings.ToLower(strings.TrimSpace(email))
		for _, a := range s.cfg.AdminEmails {
			if strings.ToLower(strings.TrimSpace(a)) == le {
				return true
			}
		}
	}
	if provider == "github" && login != "" {
		ll := strings.ToLower(strings.TrimSpace(login))
		for _, a := range s.cfg.AdminGitHubLogins {
			if strings.ToLower(strings.TrimSpace(a)) == ll {
				return true
			}
		}
	}
	return false
}

func oauthErrorRedirect(w http.ResponseWriter, r *http.Request, code string, secure bool) {
	auth.ClearCookie(w, auth.FlowCookieName(secure), secure)
	http.Redirect(w, r, "/?auth_error="+url.QueryEscape(code), http.StatusFound)
}

func (s *HTTPServer) handleOAuthLogin(w http.ResponseWriter, r *http.Request) {
	provider := r.PathValue("provider")
	if !s.hasProvider(provider) || s.cfg.SessionSecret == "" {
		writeJSONError(w, http.StatusNotFound, fmt.Sprintf("OAuth provider %q is not configured", provider))
		return
	}
	secure := auth.IsSecureRequest(r, s.cfg.PublicURL)
	state := randomURLToken(24)
	verifier := randomURLToken(48)
	returnTo := auth.SafeReturnTo(r.URL.Query().Get("return_to"))
	redirectURI := s.publicBaseURL(r) + "/auth/" + provider + "/callback"

	flowVal, err := auth.SealFlow(s.cfg.SessionSecret, map[string]any{
		"p": provider,
		"s": state,
		"v": verifier,
		"r": returnTo,
		"e": float64(time.Now().Unix() + flowTTLSeconds),
	})
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "seal oauth flow")
		return
	}
	q := url.Values{}
	q.Set("redirect_uri", redirectURI)
	q.Set("state", state)
	q.Set("code_challenge", pkceChallenge(verifier))
	q.Set("code_challenge_method", "S256")
	var authURL string
	if provider == "google" {
		q.Set("client_id", s.cfg.GoogleClientID)
		q.Set("response_type", "code")
		q.Set("scope", "openid email profile")
		q.Set("prompt", "select_account")
		authURL = googleAuthURL + "?" + q.Encode()
	} else {
		q.Set("client_id", s.cfg.GitHubClientID)
		q.Set("scope", "read:user user:email")
		authURL = githubAuthURL + "?" + q.Encode()
	}
	auth.SetCookie(w, auth.FlowCookieName(secure), flowVal, flowTTLSeconds, secure)
	http.Redirect(w, r, authURL, http.StatusFound)
}

type oauthIdentity struct {
	Provider  string
	Subject   string
	Login     string
	Email     string
	Name      string
	AvatarURL string
}

var errUnverifiedEmail = errors.New("unverified_email")

func (s *HTTPServer) exchangeGoogle(ctx context.Context, code, verifier, redirectURI string) (oauthIdentity, error) {
	hc := &http.Client{Timeout: 15 * time.Second}
	form := url.Values{
		"code":          {code},
		"client_id":     {s.cfg.GoogleClientID},
		"client_secret": {s.cfg.GoogleClientSecret},
		"redirect_uri":  {redirectURI},
		"grant_type":    {"authorization_code"},
		"code_verifier": {verifier},
	}
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, googleTokenURL, strings.NewReader(form.Encode()))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	resp, err := hc.Do(req)
	if err != nil || resp.StatusCode != http.StatusOK {
		if resp != nil {
			resp.Body.Close()
		}
		return oauthIdentity{}, errors.New("token_exchange_failed")
	}
	var tok struct {
		AccessToken string `json:"access_token"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&tok)
	resp.Body.Close()
	if tok.AccessToken == "" {
		return oauthIdentity{}, errors.New("token_exchange_failed")
	}

	ireq, _ := http.NewRequestWithContext(ctx, http.MethodGet, googleUserinfoURL, nil)
	ireq.Header.Set("Authorization", "Bearer "+tok.AccessToken)
	iresp, err := hc.Do(ireq)
	if err != nil || iresp.StatusCode != http.StatusOK {
		if iresp != nil {
			iresp.Body.Close()
		}
		return oauthIdentity{}, errors.New("userinfo_failed")
	}
	var info struct {
		Sub           string `json:"sub"`
		Email         string `json:"email"`
		EmailVerified bool   `json:"email_verified"`
		Name          string `json:"name"`
		Picture       string `json:"picture"`
	}
	_ = json.NewDecoder(iresp.Body).Decode(&info)
	iresp.Body.Close()
	email := strings.ToLower(strings.TrimSpace(info.Email))
	if strings.TrimSpace(info.Sub) == "" || email == "" || !info.EmailVerified {
		return oauthIdentity{}, errUnverifiedEmail
	}
	name := strings.TrimSpace(info.Name)
	if name == "" {
		name = email
	}
	return oauthIdentity{
		Provider: "google", Subject: strings.TrimSpace(info.Sub), Login: email,
		Email: email, Name: name, AvatarURL: strings.TrimSpace(info.Picture),
	}, nil
}

func (s *HTTPServer) exchangeGitHub(ctx context.Context, code, verifier, redirectURI string) (oauthIdentity, error) {
	hc := &http.Client{Timeout: 15 * time.Second}
	form := url.Values{
		"code":          {code},
		"client_id":     {s.cfg.GitHubClientID},
		"client_secret": {s.cfg.GitHubClientSecret},
		"redirect_uri":  {redirectURI},
		"code_verifier": {verifier},
	}
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, githubTokenURL, strings.NewReader(form.Encode()))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	resp, err := hc.Do(req)
	if err != nil || resp.StatusCode != http.StatusOK {
		if resp != nil {
			resp.Body.Close()
		}
		return oauthIdentity{}, errors.New("token_exchange_failed")
	}
	var tok struct {
		AccessToken string `json:"access_token"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&tok)
	resp.Body.Close()
	if tok.AccessToken == "" {
		return oauthIdentity{}, errors.New("token_exchange_failed")
	}

	ureq, _ := http.NewRequestWithContext(ctx, http.MethodGet, githubUserURL, nil)
	ureq.Header.Set("Authorization", "Bearer "+tok.AccessToken)
	ureq.Header.Set("Accept", "application/vnd.github+json")
	uresp, err := hc.Do(ureq)
	if err != nil || uresp.StatusCode != http.StatusOK {
		if uresp != nil {
			uresp.Body.Close()
		}
		return oauthIdentity{}, errors.New("userinfo_failed")
	}
	var prof struct {
		ID        int64  `json:"id"`
		Login     string `json:"login"`
		Name      string `json:"name"`
		AvatarURL string `json:"avatar_url"`
	}
	_ = json.NewDecoder(uresp.Body).Decode(&prof)
	uresp.Body.Close()
	if prof.ID == 0 || strings.TrimSpace(prof.Login) == "" {
		return oauthIdentity{}, errors.New("userinfo_failed")
	}

	var email string
	ereq, _ := http.NewRequestWithContext(ctx, http.MethodGet, githubEmailsURL, nil)
	ereq.Header.Set("Authorization", "Bearer "+tok.AccessToken)
	ereq.Header.Set("Accept", "application/vnd.github+json")
	if eresp, err := hc.Do(ereq); err == nil {
		if eresp.StatusCode == http.StatusOK {
			var emails []struct {
				Email    string `json:"email"`
				Verified bool   `json:"verified"`
				Primary  bool   `json:"primary"`
			}
			_ = json.NewDecoder(eresp.Body).Decode(&emails)
			for _, e := range emails {
				if e.Verified && e.Primary && e.Email != "" {
					email = strings.ToLower(strings.TrimSpace(e.Email))
					break
				}
			}
			if email == "" {
				for _, e := range emails {
					if e.Verified && e.Email != "" {
						email = strings.ToLower(strings.TrimSpace(e.Email))
						break
					}
				}
			}
		}
		eresp.Body.Close()
	}
	name := strings.TrimSpace(prof.Name)
	if name == "" {
		name = strings.TrimSpace(prof.Login)
	}
	return oauthIdentity{
		Provider: "github", Subject: fmt.Sprintf("%d", prof.ID), Login: strings.TrimSpace(prof.Login),
		Email: email, Name: name, AvatarURL: strings.TrimSpace(prof.AvatarURL),
	}, nil
}

func (s *HTTPServer) handleOAuthCallback(w http.ResponseWriter, r *http.Request) {
	provider := r.PathValue("provider")
	if !s.hasProvider(provider) || s.cfg.SessionSecret == "" {
		writeJSONError(w, http.StatusNotFound, fmt.Sprintf("OAuth provider %q is not configured", provider))
		return
	}
	secure := auth.IsSecureRequest(r, s.cfg.PublicURL)
	if r.URL.Query().Get("error") != "" {
		oauthErrorRedirect(w, r, "cancelled", secure)
		return
	}
	c, err := r.Cookie(auth.FlowCookieName(secure))
	if err != nil {
		oauthErrorRedirect(w, r, "expired", secure)
		return
	}
	flow, ok := auth.UnsealFlow(s.cfg.SessionSecret, c.Value)
	code := r.URL.Query().Get("code")
	state := r.URL.Query().Get("state")
	exp, _ := flow["e"].(float64)
	flowState, _ := flow["s"].(string)
	flowProv, _ := flow["p"].(string)
	if !ok || flowProv != provider || int64(exp) < time.Now().Unix() || state == "" || code == "" ||
		!hmac.Equal([]byte(flowState), []byte(state)) {
		oauthErrorRedirect(w, r, "expired", secure)
		return
	}
	verifier, _ := flow["v"].(string)
	redirectURI := s.publicBaseURL(r) + "/auth/" + provider + "/callback"

	var ident oauthIdentity
	if provider == "google" {
		ident, err = s.exchangeGoogle(r.Context(), code, verifier, redirectURI)
	} else {
		ident, err = s.exchangeGitHub(r.Context(), code, verifier, redirectURI)
	}
	if errors.Is(err, errUnverifiedEmail) {
		oauthErrorRedirect(w, r, "unverified_email", secure)
		return
	}
	if err != nil {
		oauthErrorRedirect(w, r, "provider_error", secure)
		return
	}

	isAdmin := s.isConfiguredAdmin(ident.Provider, ident.Login, ident.Email)
	var emailPtr, avatarPtr *string
	if ident.Email != "" {
		emailPtr = &ident.Email
	}
	if ident.AvatarURL != "" {
		avatarPtr = &ident.AvatarURL
	}
	var userID int64
	err = s.store.Pool().QueryRow(r.Context(), `
		INSERT INTO users (provider, subject, login, email, name, avatar_url, is_admin, last_seen_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, now())
		ON CONFLICT (provider, subject) DO UPDATE SET
			login = EXCLUDED.login,
			email = EXCLUDED.email,
			name = EXCLUDED.name,
			avatar_url = EXCLUDED.avatar_url,
			is_admin = users.is_admin OR EXCLUDED.is_admin,
			last_seen_at = now()
		RETURNING id`,
		ident.Provider, ident.Subject, ident.Login, emailPtr, ident.Name, avatarPtr, isAdmin).Scan(&userID)
	if err != nil {
		oauthErrorRedirect(w, r, "provider_error", secure)
		return
	}
	if _, err := s.store.ResolveActiveUser(r.Context(), userID, ""); errors.Is(err, store.ErrUserRevoked) {
		auth.ClearCookie(w, auth.SessionCookieName(secure), secure)
		oauthErrorRedirect(w, r, "revoked", secure)
		return
	}

	rawSession := "sm_s_" + randomURLToken(32)
	tokenHash := auth.SessionTokenHash(s.cfg.SessionSecret, rawSession)
	_, err = s.store.Pool().Exec(r.Context(), `
		INSERT INTO sessions (id, user_id, expires_at)
		VALUES ($1, $2, now() + ($3 || ' seconds')::interval)`, tokenHash, userID, fmt.Sprintf("%d", sessionTTLSeconds))
	if err != nil {
		oauthErrorRedirect(w, r, "provider_error", secure)
		return
	}
	_, _ = s.store.Pool().Exec(r.Context(), `INSERT INTO audit_events (user_id, action, target) VALUES ($1, 'sign_in', $2)`, userID, provider)

	returnTo, _ := flow["r"].(string)
	auth.ClearCookie(w, auth.FlowCookieName(secure), secure)
	auth.SetCookie(w, auth.SessionCookieName(secure), rawSession, sessionTTLSeconds, secure)
	http.Redirect(w, r, auth.SafeReturnTo(returnTo), http.StatusFound)
}

func (s *HTTPServer) handleMCPGrant(w http.ResponseWriter, r *http.Request) {
	u := userFromCtx(r.Context())
	if u == nil {
		writeJSONError(w, http.StatusForbidden, "only singlomers-mcp calls this route")
		return
	}
	var body struct {
		ClientName string `json:"client_name"`
		Scope      string `json:"scope"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "the body is a JSON object")
		return
	}
	name := body.ClientName
	if name == "" {
		name = "client"
	}
	if len(name) > 80 {
		name = name[:80]
	}
	scope := body.Scope
	if len(scope) > 40 {
		scope = scope[:40]
	}
	_, _ = s.store.Pool().Exec(r.Context(), `INSERT INTO audit_events (user_id, action, target) VALUES ($1, 'mcp_authorize', $2)`,
		u.ID, fmt.Sprintf("%s (%s)", name, scope))
	writeJSON(w, http.StatusOK, map[string]bool{"recorded": true})
}
