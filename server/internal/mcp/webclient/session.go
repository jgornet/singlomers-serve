package webclient

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
)

// Me is the answer of GET /api/auth/me of singlomers-web.
type Me struct {
	Authenticated bool     `json:"authenticated"`
	Providers     []string `json:"providers"`
	User          *struct {
		ID       int64  `json:"id"`
		Provider string `json:"provider"`
		Login    string `json:"login"`
		Name     string `json:"name"`
	} `json:"user"`
}

// WhoIs asks singlomers-web which user the cookies of a browser request belong to. It sends the Cookie
// header and no key header, so singlomers-web answers as it answers the browser.
func (c *Client) WhoIs(ctx context.Context, browser *http.Request) (Me, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+"/api/auth/me", nil)
	if err != nil {
		return Me{}, err
	}
	req.Host = c.PublicHost
	if cookies := browser.Header.Get("Cookie"); cookies != "" {
		req.Header.Set("Cookie", cookies)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return Me{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return Me{}, fmt.Errorf("singlomers-web answered %d to /api/auth/me", resp.StatusCode)
	}
	var me Me
	return me, json.NewDecoder(resp.Body).Decode(&me)
}

// CheckUser calls a route behind require_user, so a revoked user fails here with ErrRevoked.
// POST /oauth/token calls it before it issues a token for a refresh token.
func (c *Client) CheckUser(ctx context.Context, userID int64) error {
	_, err := c.DoJSON(WithUser(ctx, userID), http.MethodGet, "/api/config", nil, nil)
	return err
}

// RecordGrant makes singlomers-web write the audit row of a consent.
func (c *Client) RecordGrant(ctx context.Context, userID int64, clientName, scope string) error {
	body := map[string]string{"client_name": clientName, "scope": scope}
	_, err := c.DoJSON(WithUser(ctx, userID), http.MethodPost, "/api/auth/mcp-grant", body, nil)
	return err
}
