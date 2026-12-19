package oauth

import "testing"

// A loopback redirect matches with any port (RFC 8252, section 7.3); every other part must match.
func TestRedirectAllowed(t *testing.T) {
	claudeCode := []string{"http://localhost/callback", "http://127.0.0.1/callback"}
	for got, want := range map[string]bool{
		"http://localhost:54120/callback":     true,
		"http://127.0.0.1:61001/callback":     true,
		"http://localhost/callback":           true,
		"http://localhost:54120/other":        false,
		"http://localhost:54120/callback?x=1": false,
		"http://localhost:54120/callback#f":   false,
		"https://localhost:54120/callback":    false,
		"http://evil.example:54120/callback":  false,
		"http://user@localhost:5/callback":    false,
		"http://[::1]:5000/callback":          false, // ::1 is not registered by this client
	} {
		if redirectAllowed(claudeCode, got) != want {
			t.Errorf("%s: want %v", got, want)
		}
	}
	https := []string{"https://claude.ai/api/mcp/auth_callback"}
	if !redirectAllowed(https, "https://claude.ai/api/mcp/auth_callback") || redirectAllowed(https, "https://claude.ai:8443/api/mcp/auth_callback") {
		t.Error("an https redirect must match exactly")
	}
}
