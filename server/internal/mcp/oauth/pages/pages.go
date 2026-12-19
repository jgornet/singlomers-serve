// Package pages renders the browser pages of the OAuth server of singlomers-mcp (designs/agent-mcp.org,
// Views): Sign in, Consent and a plain error page. They are server-rendered HTML with no JavaScript.
package pages

import (
	"embed"
	"html/template"
	"net/http"
	"regexp"
)

//go:embed *.html
var files embed.FS

var tmpl = template.Must(template.ParseFS(files, "*.html"))

// Consent is the data of the consent page.
type Consent struct {
	Host         string
	ClientName   string
	Verified     bool   // the name comes from a client ID metadata document
	VerifiedHost string // the host of that document
	RedirectHost string
	RedirectURI  string
	// RedirectOrigin is the origin of RedirectURI. The form may redirect there: Chrome applies form-action to
	// the redirect after a form post, so 'self' alone blocks the code on its way to the client.
	RedirectOrigin string
	ShowWrite      bool // the client asked for write
	WriteChecked   bool
	UserLogin      string
	UserProvider   string
	RequestID      string
	CSRF           string
}

// Provider is 1 link to the sign-in of singlomers-web.
type Provider struct {
	Name string // Google or GitHub
	URL  string // /auth/<provider>?return_to=<the authorize URL>
}

// SignIn is the data of the page for a browser with no session of singlomers-web.
type SignIn struct {
	Host       string
	ClientName string
	Providers  []Provider
}

// Refused is the data of the error page.
type Refused struct {
	Title  string
	Host   string
	Reason string
}

// originPattern is an origin that a CSP source list can hold: no space, semicolon or comma.
var originPattern = regexp.MustCompile(`^https?://[A-Za-z0-9.\-]+(:[0-9]{1,5})?$|^http://\[::1\](:[0-9]{1,5})?$`)

func headers(w http.ResponseWriter, formOrigin string) {
	formAction := "'self'"
	if originPattern.MatchString(formOrigin) {
		formAction += " " + formOrigin
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Frame-Options", "DENY")
	w.Header().Set("Referrer-Policy", "no-referrer")
	w.Header().Set("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action "+formAction+"; frame-ancestors 'none'")
}

// WriteConsent renders the consent page.
func WriteConsent(w http.ResponseWriter, d Consent) error {
	headers(w, d.RedirectOrigin)
	w.WriteHeader(http.StatusOK)
	return tmpl.ExecuteTemplate(w, "consent.html", d)
}

// WriteSignIn renders the sign-in page.
func WriteSignIn(w http.ResponseWriter, d SignIn) error {
	headers(w, "")
	w.WriteHeader(http.StatusOK)
	return tmpl.ExecuteTemplate(w, "signin.html", d)
}

// WriteRefused renders the error page with status.
func WriteRefused(w http.ResponseWriter, status int, d Refused) error {
	if d.Title == "" {
		d.Title = "This connection cannot continue"
	}
	headers(w, "")
	w.WriteHeader(status)
	return tmpl.ExecuteTemplate(w, "refused.html", d)
}
