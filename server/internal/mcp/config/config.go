// Package config reads the environment of singlomers-mcp (designs/agent-mcp.org, Design, Go sidecar
// topology and OAuth 2.1 for agents).
package config

import (
	"encoding/base64"
	"fmt"
	"net/url"
	"strings"
	"time"
)

// Config is the environment of the sidecar.
type Config struct {
	PublicURL   string
	PublicHost  string
	UpstreamURL string
	DataDir     string
	ServerKey   []byte
	MCPKey      string
	AccessTTL   time.Duration
	RefreshTTL  time.Duration
}

// Load reads the configuration with getenv, such as os.Getenv.
func Load(getenv func(string) string) (Config, error) {
	pub := strings.TrimRight(getenv("PUBLIC_URL"), "/")
	if pub == "" {
		pub = "https://singlomers.com"
	}
	u, err := url.Parse(pub)
	if err != nil || u.Host == "" || (u.Scheme != "https" && u.Hostname() != "localhost" && u.Hostname() != "127.0.0.1") {
		return Config{}, fmt.Errorf("PUBLIC_URL must be https:// (or localhost http://), got %q", pub)
	}
	key, err := base64.StdEncoding.DecodeString(getenv("SERVER_KEY"))
	if err != nil || len(key) < 32 {
		return Config{}, fmt.Errorf("SERVER_KEY must be >= 32 base64-encoded bytes")
	}
	mcpKey := getenv("MCP_KEY")
	if len(mcpKey) < 32 {
		return Config{}, fmt.Errorf("MCP_KEY must have 32 characters or more: it is the key that singlomers-web also reads")
	}
	up := strings.TrimRight(getenv("UPSTREAM_URL"), "/")
	if up == "" {
		up = "http://127.0.0.1:8080"
	}
	dir := getenv("MCP_DATA_DIR")
	if dir == "" {
		dir = "/data/singlomers-web/mcp"
	}
	return Config{
		PublicURL: pub, PublicHost: u.Host, UpstreamURL: up, DataDir: dir, ServerKey: key, MCPKey: mcpKey,
		AccessTTL: time.Hour, RefreshTTL: 90 * 24 * time.Hour,
	}, nil
}
