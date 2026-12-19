// Package webclient calls singlomers-web on loopback as 1 user (designs/agent-mcp.org, open question 33).
package webclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Client calls singlomers-web. Each call carries the key and the user of its context.
type Client struct {
	BaseURL    string
	PublicHost string
	MCPKey     string
	HTTP       *http.Client
	OnRevoked  func(ctx context.Context, userID int64) error // oauth.Store.RevokeUser
}

// APIError is an answer of singlomers-web with a status of 400 or more.
type APIError struct {
	Status  int
	Message string
}

func (e *APIError) Error() string {
	return fmt.Sprintf("singlomers.com answered %d: %s", e.Status, e.Message)
}

func decodeAPIError(status int, body io.Reader) error {
	raw, _ := io.ReadAll(io.LimitReader(body, 64<<10))
	var parsed struct {
		Error  string `json:"error"`
		Detail any    `json:"detail"`
	}
	msg := strings.TrimSpace(string(raw))
	if json.Unmarshal(raw, &parsed) == nil {
		switch {
		case parsed.Error != "":
			msg = parsed.Error
		case parsed.Detail != nil:
			b, _ := json.Marshal(parsed.Detail)
			msg = string(b)
		}
	}
	if len(msg) > 2000 {
		msg = msg[:2000]
	}
	return &APIError{Status: status, Message: msg}
}

// DoJSON calls singlomers-web as the user of the context. A call with no user fails before a request.
func (c *Client) DoJSON(ctx context.Context, method, path string, body any, out any) (int, error) {
	userID, ok := UserFrom(ctx)
	if !ok {
		return 0, errors.New("a loopback call needs the user of the token in its context")
	}
	var rdr io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return 0, err
		}
		rdr = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, rdr)
	if err != nil {
		return 0, err
	}
	c.Sign(req, userID)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if method != http.MethodGet && method != http.MethodHead {
		req.Header.Set("X-Singlomers-Web", "1")
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if c.Revoked(ctx, resp, userID) {
		return resp.StatusCode, ErrRevoked
	}
	if resp.StatusCode >= 400 {
		return resp.StatusCode, decodeAPIError(resp.StatusCode, resp.Body)
	}
	if out != nil && resp.StatusCode != http.StatusNoContent {
		return resp.StatusCode, json.NewDecoder(resp.Body).Decode(out)
	}
	return resp.StatusCode, nil
}

// GetText reads a text answer, such as report.md, of 1 MiB or less as the user of the context.
func (c *Client) GetText(ctx context.Context, path string) (string, error) {
	userID, ok := UserFrom(ctx)
	if !ok {
		return "", errors.New("a loopback call needs the user of the token in its context")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+path, nil)
	if err != nil {
		return "", err
	}
	c.Sign(req, userID)
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if c.Revoked(ctx, resp, userID) {
		return "", ErrRevoked
	}
	if resp.StatusCode >= 400 {
		return "", decodeAPIError(resp.StatusCode, resp.Body)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return string(raw), err
}

// MaxWaitSeconds is the longest hold of a get tool: 55 s, under the 65 s timeout of /mcp (open question 17).
const MaxWaitSeconds = 55

// WaitUntilTerminal calls fetch until isDone or until waitSec ends. The bool is true when the item is still active.
func WaitUntilTerminal[T any](ctx context.Context, waitSec int, isDone func(T) bool, fetch func(context.Context) (T, error)) (T, bool, error) {
	waitSec = min(max(waitSec, 0), MaxWaitSeconds)
	deadline := time.Now().Add(time.Duration(waitSec) * time.Second)
	start := time.Now()
	for {
		item, err := fetch(ctx)
		if err != nil || isDone(item) || time.Now().After(deadline) {
			return item, err == nil && !isDone(item), err
		}
		step := 2 * time.Second
		if time.Since(start) >= 20*time.Second {
			step = 5 * time.Second
		}
		select {
		case <-ctx.Done():
			return item, true, ctx.Err()
		case <-time.After(min(step, time.Until(deadline))):
		}
	}
}
