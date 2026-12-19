package config

import (
	"encoding/base64"
	"strings"
	"testing"
)

// T7: the required variables and their defaults.
func TestLoad(t *testing.T) {
	env := map[string]string{
		"SERVER_KEY": base64.StdEncoding.EncodeToString([]byte(strings.Repeat("k", 32))),
		"MCP_KEY":    strings.Repeat("m", 32),
	}
	get := func(k string) string { return env[k] }
	cfg, err := Load(get)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.PublicURL != "https://singlomers.com" || cfg.PublicHost != "singlomers.com" || cfg.UpstreamURL != "http://127.0.0.1:8080" || cfg.DataDir != "/data/singlomers-web/mcp" {
		t.Fatalf("defaults: %+v", cfg)
	}
	for key, value := range map[string]string{"PUBLIC_URL": "http://singlomers.com", "MCP_KEY": "short", "SERVER_KEY": "bm90IGxvbmc="} {
		old := env[key]
		env[key] = value
		if _, err := Load(get); err == nil {
			t.Errorf("%s=%q was accepted", key, value)
		}
		env[key] = old
	}
	env["PUBLIC_URL"] = "http://localhost:8081"
	if _, err := Load(get); err != nil {
		t.Errorf("a local http URL: %v", err)
	}
}
