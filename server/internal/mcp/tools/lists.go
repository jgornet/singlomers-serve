package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/server"
)

// getList reads a list route that answers {"<key>": [...]}, or a bare array from a server of an older release. Each
// other answer is an error that names the route, so that a tool does not show an empty list for a broken contract.
func getList(ctx context.Context, d *server.Deps, path, key string) ([]map[string]any, error) {
	var raw json.RawMessage
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, path, nil, &raw); err != nil {
		return nil, fmt.Errorf("GET %s: %w", path, err)
	}
	list := raw
	if !bytes.HasPrefix(bytes.TrimSpace(raw), []byte("[")) {
		var envelope map[string]json.RawMessage
		if err := json.Unmarshal(raw, &envelope); err != nil {
			return nil, fmt.Errorf("GET %s: the answer is not a list: %w", path, err)
		}
		var ok bool
		if list, ok = envelope[key]; !ok {
			return nil, fmt.Errorf("GET %s: the answer has no key %q", path, key)
		}
	}
	rows := []map[string]any{}
	if err := json.Unmarshal(list, &rows); err != nil {
		return nil, fmt.Errorf("GET %s: %q is not a list of objects: %w", path, key, err)
	}
	return rows, nil
}
