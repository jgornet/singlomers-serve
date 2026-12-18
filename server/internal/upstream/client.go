package upstream

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

type Config struct {
	SwitchyardURL  string
	InferenceKey   string
	SpokeURL       string
	SpokeTokenFile string
	HTTPClient     *http.Client
}

type Client struct {
	cfg  Config
	http *http.Client
}

func New(cfg Config) *Client {
	cli := cfg.HTTPClient
	if cli == nil {
		cli = &http.Client{Timeout: 3600 * time.Second}
	}
	return &Client{cfg: cfg, http: cli}
}

type GPUCallResult struct {
	Body        []byte
	ContentType string
	StatusCode  int
	Cells       *int
	Elapsed     time.Duration
}

func (c *Client) CallGPU(ctx context.Context, model, task string, query url.Values, body []byte, contentType string) (GPUCallResult, error) {
	if c.cfg.SwitchyardURL == "" {
		return GPUCallResult{}, fmt.Errorf("switchyard URL not configured")
	}
	start := time.Now()
	endpoint := fmt.Sprintf("%s/v1/models/%s/%s", strings.TrimRight(c.cfg.SwitchyardURL, "/"), url.PathEscape(model), url.PathEscape(task))
	if encoded := query.Encode(); encoded != "" {
		endpoint += "?" + encoded
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return GPUCallResult{}, err
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if c.cfg.InferenceKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.cfg.InferenceKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return GPUCallResult{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return GPUCallResult{}, err
	}
	out := GPUCallResult{
		Body:        raw,
		ContentType: resp.Header.Get("Content-Type"),
		StatusCode:  resp.StatusCode,
		Elapsed:     time.Since(start),
	}
	if strings.Contains(out.ContentType, "application/json") {
		var parsed struct {
			Cells *int `json:"cells"`
		}
		if json.Unmarshal(raw, &parsed) == nil {
			out.Cells = parsed.Cells
		}
	}
	if resp.StatusCode >= 400 {
		return out, fmt.Errorf("upstream status %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return out, nil
}

func (c *Client) spokeToken() string {
	if c.cfg.SpokeTokenFile == "" {
		return ""
	}
	b, err := os.ReadFile(c.cfg.SpokeTokenFile)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func (c *Client) ListModels(ctx context.Context) ([]map[string]any, error) {
	if c.cfg.SpokeURL == "" {
		return nil, nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(c.cfg.SpokeURL, "/")+"/v1/models", nil)
	if err != nil {
		return nil, err
	}
	if tok := c.spokeToken(); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	cli := &http.Client{Timeout: 10 * time.Second}
	if c.cfg.HTTPClient != nil {
		cli = c.cfg.HTTPClient
	}
	resp, err := cli.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("spoke /v1/models status %d", resp.StatusCode)
	}
	var out struct {
		Models []map[string]any `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	return out.Models, nil
}

func (c *Client) CreateScavenger(ctx context.Context, payload map[string]any) (string, error) {
	if c.cfg.SpokeURL == "" {
		return "", fmt.Errorf("spoke URL not configured")
	}
	raw, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(c.cfg.SpokeURL, "/")+"/v1/scavengers", bytes.NewReader(raw))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if tok := c.spokeToken(); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return "", fmt.Errorf("create scavenger status %d: %s", resp.StatusCode, string(body))
	}
	var res struct {
		Name string `json:"name"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&res)
	return res.Name, nil
}

func (c *Client) GetScavengerStatus(ctx context.Context, name string) (string, error) {
	if c.cfg.SpokeURL == "" {
		return "", fmt.Errorf("spoke URL not configured")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(c.cfg.SpokeURL, "/")+"/v1/scavengers/"+url.PathEscape(name), nil)
	if err != nil {
		return "", err
	}
	if tok := c.spokeToken(); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return "missing", nil
	}
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("get scavenger status %d", resp.StatusCode)
	}
	var res struct {
		Phase string `json:"phase"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&res)
	return res.Phase, nil
}

func (c *Client) DeleteScavenger(ctx context.Context, name string) error {
	if c.cfg.SpokeURL == "" || name == "" {
		return nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodDelete, strings.TrimRight(c.cfg.SpokeURL, "/")+"/v1/scavengers/"+url.PathEscape(name), nil)
	if err != nil {
		return err
	}
	if tok := c.spokeToken(); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return nil
}
