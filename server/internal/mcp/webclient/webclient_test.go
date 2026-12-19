package webclient_test

import (
	"context"
	"errors"
	"net/http"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webtest"
)

// T12: each call has the key, the user of the context and the public Host, and no X-Forwarded-For.
func TestCallsCarryTheUser(t *testing.T) {
	fake := webtest.New()
	defer fake.Close()
	var revoked []int64
	c := &webclient.Client{BaseURL: fake.URL, PublicHost: "singlomers.com", MCPKey: webtest.Key, HTTP: fake.Client(),
		OnRevoked: func(_ context.Context, id int64) error { revoked = append(revoked, id); return nil }}
	if _, err := c.DoJSON(context.Background(), http.MethodGet, "/api/config", nil, nil); err == nil {
		t.Fatal("a call with no user in its context was sent")
	}
	if len(fake.Recorded()) != 0 {
		t.Fatal("a request went out")
	}
	ctx := webclient.WithUser(context.Background(), 7)
	var out map[string]any
	if _, err := c.DoJSON(ctx, http.MethodGet, "/api/config", nil, &out); err != nil || out["training_enabled"] != true {
		t.Fatalf("call: %v %v", out, err)
	}
	call := fake.Recorded()[0]
	if call.User != "7" || call.Key != webtest.Key || call.Host != "singlomers.com" || call.Forwarded != "" {
		t.Fatalf("headers: %+v", call)
	}
	_, err := c.DoJSON(webclient.WithUser(context.Background(), 9), http.MethodGet, "/api/config", nil, nil)
	if !errors.Is(err, webclient.ErrRevoked) || len(revoked) != 1 || revoked[0] != 9 {
		t.Fatalf("revoked: %v %v", err, revoked)
	}
	var apiErr *webclient.APIError
	if _, err := c.DoJSON(ctx, http.MethodGet, "/api/nothing", nil, nil); !errors.As(err, &apiErr) || apiErr.Status != 404 {
		t.Fatalf("404: %v", err)
	}
}
