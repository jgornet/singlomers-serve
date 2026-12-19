package pages

import (
	"net/http/httptest"
	"strings"
	"testing"
)

// The form-action of the consent page names the redirect origin, and nothing that could add a directive.
func TestConsentFormAction(t *testing.T) {
	for origin, want := range map[string]string{
		"http://localhost:64082":           "form-action 'self' http://localhost:64082;",
		"https://claude.ai":                "form-action 'self' https://claude.ai;",
		"http://[::1]:5000":                "form-action 'self' http://[::1]:5000;",
		"https://x.example; script-src *":  "form-action 'self';",
		"https://a.example https://b.test": "form-action 'self';",
		"":                                 "form-action 'self';",
	} {
		rec := httptest.NewRecorder()
		if err := WriteConsent(rec, Consent{RedirectOrigin: origin}); err != nil {
			t.Fatal(err)
		}
		if csp := rec.Header().Get("Content-Security-Policy"); !strings.Contains(csp, want) {
			t.Errorf("%q: %s", origin, csp)
		}
	}
	rec := httptest.NewRecorder()
	_ = WriteSignIn(rec, SignIn{})
	if !strings.Contains(rec.Header().Get("Content-Security-Policy"), "form-action 'self';") {
		t.Error("sign-in page")
	}
}
