package auth

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// Parity with web/src/singlomers_web/auth.py:61-137.

func b64urlEncode(raw []byte) string {
	return base64.RawURLEncoding.EncodeToString(raw)
}

func b64urlDecode(val string) ([]byte, error) {
	return base64.RawURLEncoding.DecodeString(strings.TrimRight(val, "="))
}

func macDigest(secret, domain, payload string) string {
	h := hmac.New(sha256.New, []byte(secret))
	h.Write([]byte(domain + "|" + payload))
	return b64urlEncode(h.Sum(nil))
}

func SessionTokenHash(secret, token string) string {
	h := hmac.New(sha256.New, []byte(secret))
	h.Write([]byte("session|" + token))
	return hex.EncodeToString(h.Sum(nil))
}

func SealFlow(secret string, data map[string]any) (string, error) {
	raw, err := json.Marshal(data)
	if err != nil {
		return "", err
	}
	body := b64urlEncode(raw)
	return body + "." + macDigest(secret, "oauth_flow", body), nil
}

func UnsealFlow(secret, raw string) (map[string]any, bool) {
	body, sig, ok := strings.Cut(raw, ".")
	if !ok || body == "" || sig == "" {
		return nil, false
	}
	expected := macDigest(secret, "oauth_flow", body)
	if !hmac.Equal([]byte(sig), []byte(expected)) {
		return nil, false
	}
	dec, err := b64urlDecode(body)
	if err != nil {
		return nil, false
	}
	var out map[string]any
	if err := json.Unmarshal(dec, &out); err != nil {
		return nil, false
	}
	return out, true
}

func SafeReturnTo(target string) string {
	if target == "" || !strings.HasPrefix(target, "/") || strings.HasPrefix(target, "//") {
		return "/"
	}
	if strings.ContainsAny(target, "\\\r\n\x00") {
		return "/"
	}
	return target
}

func IsSecureRequest(r *http.Request, publicURL string) bool {
	if publicURL != "" {
		if u, err := url.Parse(publicURL); err == nil {
			return u.Scheme == "https"
		}
	}
	if r.TLS != nil {
		return true
	}
	host := strings.ToLower(strings.Trim(strings.Split(r.Host, ":")[0], "[]"))
	proto := strings.ToLower(strings.TrimSpace(strings.Split(r.Header.Get("X-Forwarded-Proto"), ",")[0]))
	return proto == "https" && host != "localhost" && host != "127.0.0.1" && host != "::1"
}

func SessionCookieName(secure bool) string {
	if secure {
		return "__Host-singlomers_session"
	}
	return "singlomers_session"
}

func FlowCookieName(secure bool) string {
	if secure {
		return "__Host-singlomers_oauth"
	}
	return "singlomers_oauth"
}

func SetCookie(w http.ResponseWriter, name, value string, maxAge int, secure bool) {
	http.SetCookie(w, &http.Cookie{
		Name:     name,
		Value:    value,
		Path:     "/",
		MaxAge:   maxAge,
		Secure:   secure,
		HttpOnly: true,
		SameSite: http.SameSiteLaxMode,
	})
}

func ClearCookie(w http.ResponseWriter, name string, secure bool) {
	SetCookie(w, name, "", -1, secure)
}

type Authenticator struct {
	Store         *store.Store
	SessionSecret string
	PublicURL     string
	Required      bool
}

func (a *Authenticator) ResolveSession(ctx context.Context, r *http.Request) (*store.User, error) {
	if a.Store == nil {
		return nil, nil
	}
	secure := IsSecureRequest(r, a.PublicURL)
	cookie, err := r.Cookie(SessionCookieName(secure))
	if err != nil {
		// Fall back to alternate cookie name if proxied over HTTP in dev/test.
		alt := SessionCookieName(!secure)
		cookie, err = r.Cookie(alt)
		if err != nil {
			return nil, nil
		}
	}
	if cookie.Value == "" {
		return nil, nil
	}
	hash := SessionTokenHash(a.SessionSecret, cookie.Value)
	var userID int64
	var expiresAt time.Time
	err = a.Store.Pool().QueryRow(ctx, `SELECT user_id, expires_at FROM sessions WHERE id = $1`, hash).Scan(&userID, &expiresAt)
	if err != nil {
		return nil, nil
	}
	if time.Now().UTC().After(expiresAt) {
		return nil, nil
	}
	u, err := a.Store.ResolveActiveUser(ctx, userID, hash)
	if errors.Is(err, store.ErrUserRevoked) {
		return nil, store.ErrUserRevoked
	}
	if err != nil {
		return nil, nil
	}
	return &u, nil
}
