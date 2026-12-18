// Package transfer serves the single-use transfer URLs /transfer/up/{ticket} and /transfer/down/{ticket}
// (designs/agent-mcp.org, Design, Single-use capability transfer URLs). A file never goes through MCP
// JSON-RPC, and a URL carries no bearer token: the ticket names the user and the upstream path.
package transfer

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"maps"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth"
)

// Limits of an upload (open question 27).
const (
	MaxSampleBytes     = 4 << 30
	MaxClassifierBytes = 100 << 20
	UploadTTL          = 30 * time.Minute
	DownloadTTL        = 15 * time.Minute
)

// formatContentTypes is the Content-Type that singlomers-web dispatches on, for each format of a ticket.
var formatContentTypes = map[string]string{
	"h5ad":       "application/x-hdf5",
	"xenium-zip": "application/zip",
	"xenium-tar": "application/x-tar",
	"xenium-tgz": "application/gzip",
	"skops":      "application/octet-stream",
	"download":   "",
}

// Spec is what a ticket allows.
type Spec struct {
	Direction    string // up or down
	TargetKind   string // sample, classifier, run, training
	Format       string
	UpstreamPath string
	Params       map[string]any // shown on the upload page
	MaxBytes     int64
}

// UploadFormat gives the format of a file name for a kind of upload.
func UploadFormat(kind, filename string) (string, error) {
	name := strings.ToLower(filename)
	switch kind {
	case "sample":
		switch {
		case strings.HasSuffix(name, ".h5ad"):
			return "h5ad", nil
		case strings.HasSuffix(name, ".zip"):
			return "xenium-zip", nil
		case strings.HasSuffix(name, ".tar.gz"), strings.HasSuffix(name, ".tgz"):
			return "xenium-tgz", nil
		case strings.HasSuffix(name, ".tar"):
			return "xenium-tar", nil
		}
		return "", fmt.Errorf("a sample is a .h5ad file or a Xenium archive (.zip, .tar, .tar.gz or .tgz), got %q", filename)
	case "classifier":
		if strings.HasSuffix(name, ".skops") {
			return "skops", nil
		}
		return "", fmt.Errorf("a classifier is a .skops file, got %q", filename)
	}
	return "", fmt.Errorf("kind is 'sample' or 'classifier', got %q", kind)
}

// BuildUploadSpec makes the spec of an upload ticket. The parameters are bound in the ticket (open question 21).
func BuildUploadSpec(kind, filename string, name *string, minCounts *int, baseModel *string) (Spec, error) {
	format, err := UploadFormat(kind, filename)
	if err != nil {
		return Spec{}, err
	}
	display := filename
	if i := strings.LastIndexAny(display, `/\`); i >= 0 {
		display = display[i+1:]
	}
	if name != nil && strings.TrimSpace(*name) != "" {
		display = strings.TrimSpace(*name)
	}
	if len(display) > 200 {
		return Spec{}, fmt.Errorf("name has more than 200 characters")
	}
	q := url.Values{"name": {display}}
	params := map[string]any{"name": display}
	if kind == "classifier" {
		if baseModel != nil && *baseModel != "" {
			q.Set("base_model", *baseModel)
			params["base_model"] = *baseModel
		}
		return Spec{Direction: "up", TargetKind: kind, Format: format, UpstreamPath: "/api/classifiers?" + q.Encode(), Params: params, MaxBytes: MaxClassifierBytes}, nil
	}
	q.Set("compact", "1")
	if format != "h5ad" {
		n := 20
		if minCounts != nil {
			n = *minCounts
		}
		if n < 0 || n > 1_000_000 {
			return Spec{}, fmt.Errorf("minCounts is 0..1,000,000")
		}
		q.Set("min_counts", strconv.Itoa(n))
		params["min_counts"] = n
	}
	return Spec{Direction: "up", TargetKind: kind, Format: format, UpstreamPath: "/api/samples?" + q.Encode(), Params: params, MaxBytes: MaxSampleBytes}, nil
}

// downloadPaths are the artifacts of a download ticket (open question 24).
var downloadPaths = map[string]map[string]string{
	"run": {
		"output": "/api/runs/%s/output", "annotated_h5ad": "/api/runs/%s/download", "table_csv": "/api/runs/%s/table.csv",
		"view": "/api/runs/%s/view", "agent_json": "/api/runs/%s/agent", "report_md": "/api/runs/%s/report.md",
	},
	"sample":   {"file": "/api/samples/%s/file"},
	"training": {"model": "/api/training/%s/download"},
}

// DownloadArtifacts lists the artifacts of a kind, for an error message and the schema text.
func DownloadArtifacts(kind string) []string {
	return slices.Sorted(maps.Keys(downloadPaths[kind]))
}

// BuildDownloadSpec makes the spec of a download ticket.
func BuildDownloadSpec(kind, id, artifact string) (Spec, error) {
	paths, ok := downloadPaths[kind]
	if !ok {
		return Spec{}, fmt.Errorf("kind is 'run', 'sample' or 'training', got %q", kind)
	}
	pattern, ok := paths[artifact]
	if !ok {
		return Spec{}, fmt.Errorf("the artifacts of a %s are %s, got %q", kind, strings.Join(DownloadArtifacts(kind), ", "), artifact)
	}
	if id == "" || strings.ContainsAny(id, "/?#%") {
		return Spec{}, fmt.Errorf("id %q is not valid", id)
	}
	return Spec{Direction: "down", TargetKind: kind, Format: "download", UpstreamPath: fmt.Sprintf(pattern, url.PathEscape(id)),
		Params: map[string]any{"artifact": artifact}}, nil
}

// Tickets mints tickets. Only the HMAC of a ticket is stored.
type Tickets struct {
	Store     *oauth.Store
	Hash      func(raw string) []byte
	PublicURL string
	Now       func() time.Time
}

// View is a new ticket as its creator sees it.
type View struct {
	ID        string
	RawTicket string
	URL       string
	ExpiresAt time.Time
}

func randomToken(n int) string {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return base64.RawURLEncoding.EncodeToString(b)
}

// Create stores a ticket of a user for a spec.
func (t *Tickets) Create(ctx context.Context, userID int64, spec Spec, ttl time.Duration) (View, error) {
	now := time.Now()
	if t.Now != nil {
		now = t.Now()
	}
	params, err := json.Marshal(spec.Params)
	if err != nil {
		return View{}, err
	}
	raw := "tkt_" + randomToken(32)
	tk := oauth.Ticket{
		ID: "t_" + randomToken(9), Direction: spec.Direction, TargetKind: spec.TargetKind, Format: spec.Format,
		UpstreamPath: spec.UpstreamPath, ParamsJSON: string(params), UserID: userID, MaxBytes: spec.MaxBytes,
		ExpiresAt: now.Add(ttl),
	}
	if err := t.Store.CreateTicket(ctx, t.Hash(raw), tk, now); err != nil {
		return View{}, err
	}
	return View{ID: tk.ID, RawTicket: raw, URL: t.PublicURL + "/transfer/" + spec.Direction + "/" + raw, ExpiresAt: tk.ExpiresAt}, nil
}
