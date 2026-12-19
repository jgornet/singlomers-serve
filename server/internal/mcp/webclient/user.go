package webclient

import (
	"context"
	"errors"
	"net/http"
	"strconv"
)

type userKey struct{}

// WithUser puts the users.id of singlomers-web in a context. The tool registry and the OAuth server call it.
func WithUser(ctx context.Context, userID int64) context.Context {
	return context.WithValue(ctx, userKey{}, userID)
}

// UserFrom returns the user of a context.
func UserFrom(ctx context.Context) (int64, bool) {
	id, ok := ctx.Value(userKey{}).(int64)
	return id, ok
}

// ErrRevoked is the error of a call for a user that singlomers-web reports as revoked or deleted.
var ErrRevoked = errors.New("the access of this user to singlomers.com is revoked: ask an administrator, then connect again")

// Sign marks a request as a call of singlomers-mcp for 1 user. It removes X-Forwarded-For: uvicorn trusts
// that header from a loopback peer, the peer address then changes, and require_user refuses the call.
func (c *Client) Sign(req *http.Request, userID int64) {
	req.Host = c.PublicHost
	req.Header.Set("X-Singlomers-Mcp-Key", c.MCPKey)
	req.Header.Set("X-Singlomers-Mcp-User", strconv.FormatInt(userID, 10))
	req.Header.Del("X-Forwarded-For")
}

// Revoked reports the answer of singlomers-web for a revoked or deleted user. It then deletes each grant,
// token, code and ticket of the user, also when the caller went away.
func (c *Client) Revoked(ctx context.Context, resp *http.Response, userID int64) bool {
	if resp.Header.Get("X-Singlomers-User") != "revoked" {
		return false
	}
	if c.OnRevoked != nil {
		_ = c.OnRevoked(context.WithoutCancel(ctx), userID)
	}
	return true
}
