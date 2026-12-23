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
	"strconv"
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

// maxErrorBody is the most bytes of an error response that CallGPU keeps.
const maxErrorBody = 1 << 20

// GPURequest is 1 POST to a tissue task of a model behind Switchyard. Body streams; ContentLength is its size when
// known. A request whose ContentType is application/json is the URI form, and its answer is a JSON receipt.
type GPURequest struct {
	Model         string
	Task          string
	Query         url.Values
	Body          io.Reader
	ContentLength int64
	ContentType   string
}

// OutputSink stores the output of a body-form request. size is -1 when the answer has no Content-Length. It returns the
// number of bytes that it stored.
type OutputSink func(body io.Reader, size int64) (int64, error)

type GPUCallResult struct {
	ContentType string
	StatusCode  int
	Cells       *int
	OutputURI   string // URI form: the output_uri of the receipt
	OutputBytes int64  // body form: the bytes that the sink stored
	Elapsed     time.Duration
}

// UpstreamError is a response of Switchyard or of the model server with a status of 400 or more.
type UpstreamError struct {
	StatusCode int
	RetryAfter time.Duration // 0 when the header is absent, malformed or in the past
	Code       string        // error.code of the Switchyard error envelope
	Body       string
}

func (e *UpstreamError) Error() string {
	return fmt.Sprintf("upstream status %d: %s", e.StatusCode, strings.TrimSpace(e.Body))
}

// taskURL is the path that Switchyard passes through to singlomers-serve: /v1/models/<model>/ + /v1/tissue/<task>.
func taskURL(base, model, task string) (string, error) {
	if model == "" || task == "" {
		return "", fmt.Errorf("model and task are required (model=%q, task=%q)", model, task)
	}
	return fmt.Sprintf("%s/v1/models/%s/v1/tissue/%s", strings.TrimRight(base, "/"), url.PathEscape(model), url.PathEscape(task)), nil
}

// parseRetryAfter reads delta-seconds or an HTTP date (RFC 9110). A value that is neither gives 0.
func parseRetryAfter(value string, now time.Time) time.Duration {
	value = strings.TrimSpace(value)
	if value == "" {
		return 0
	}
	if seconds, err := strconv.ParseInt(value, 10, 32); err == nil {
		return time.Duration(max(seconds, 0)) * time.Second
	}
	if at, err := http.ParseTime(value); err == nil {
		return max(at.Sub(now), 0)
	}
	return 0
}

func newUpstreamError(resp *http.Response) *UpstreamError {
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	out := &UpstreamError{
		StatusCode: resp.StatusCode,
		RetryAfter: parseRetryAfter(resp.Header.Get("Retry-After"), time.Now()),
		Body:       string(raw),
	}
	var envelope struct {
		Error struct {
			Code any `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &envelope) == nil {
		out.Code, _ = envelope.Error.Code.(string)
	}
	return out
}

// CallGPU posts 1 request to a model. The output of a body-form request streams into sink. It returns *UpstreamError
// for a status of 400 or more, and a plain error for a transport fault or an answer that breaks the contract.
func (c *Client) CallGPU(ctx context.Context, in GPURequest, sink OutputSink) (GPUCallResult, error) {
	if c.cfg.SwitchyardURL == "" {
		return GPUCallResult{}, fmt.Errorf("switchyard URL not configured")
	}
	start := time.Now()
	endpoint, err := taskURL(c.cfg.SwitchyardURL, in.Model, in.Task)
	if err != nil {
		return GPUCallResult{}, err
	}
	if encoded := in.Query.Encode(); encoded != "" {
		endpoint += "?" + encoded
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, in.Body)
	if err != nil {
		return GPUCallResult{}, err
	}
	if in.ContentLength > 0 {
		req.ContentLength = in.ContentLength
	}
	if in.ContentType != "" {
		req.Header.Set("Content-Type", in.ContentType)
	}
	if c.cfg.InferenceKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.cfg.InferenceKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return GPUCallResult{}, err
	}
	defer resp.Body.Close()
	res := GPUCallResult{ContentType: resp.Header.Get("Content-Type"), StatusCode: resp.StatusCode}
	if resp.StatusCode >= 400 {
		upErr := newUpstreamError(resp)
		res.Elapsed = time.Since(start)
		return res, upErr
	}
	if header := strings.TrimSpace(resp.Header.Get("x-singlomers-cells")); header != "" {
		cells, err := strconv.Atoi(header)
		if err != nil || cells <= 0 {
			return res, fmt.Errorf("upstream x-singlomers-cells %q is not a positive integer", header)
		}
		res.Cells = &cells
	}
	isJSON := strings.Contains(res.ContentType, "application/json")
	if in.ContentType == "application/json" {
		err = readReceipt(resp.Body, isJSON, &res)
	} else if isJSON {
		err = fmt.Errorf("upstream answered a body-form request with JSON")
	} else if sink == nil {
		err = fmt.Errorf("a body-form request needs an output sink")
	} else {
		res.OutputBytes, err = sink(resp.Body, resp.ContentLength)
	}
	res.Elapsed = time.Since(start)
	return res, err
}

// readReceipt reads {"output_uri": ..., "cells": N} of the URI form into res.
func readReceipt(body io.Reader, isJSON bool, res *GPUCallResult) error {
	if !isJSON {
		return fmt.Errorf("upstream answered a URI-form request with content type %q", res.ContentType)
	}
	var receipt struct {
		OutputURI string `json:"output_uri"`
		Cells     *int   `json:"cells"`
	}
	raw, err := io.ReadAll(io.LimitReader(body, maxErrorBody))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, &receipt); err != nil {
		return fmt.Errorf("decode upstream receipt: %w", err)
	}
	if receipt.OutputURI == "" {
		return fmt.Errorf("upstream receipt has no output_uri")
	}
	if receipt.Cells != nil {
		if *receipt.Cells <= 0 {
			return fmt.Errorf("upstream receipt cells %d is not positive", *receipt.Cells)
		}
		if res.Cells != nil && *res.Cells != *receipt.Cells {
			return fmt.Errorf("upstream cell counts conflict: header %d, receipt %d", *res.Cells, *receipt.Cells)
		}
		res.Cells = receipt.Cells
	}
	res.OutputURI = receipt.OutputURI
	return nil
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
	cli := &http.Client{Timeout: 10 * time.Second}
	if c.cfg.HTTPClient != nil {
		cli = c.cfg.HTTPClient
	}
	byName := map[string]map[string]any{}
	order := []string{}
	add := func(name string, entry map[string]any) {
		if existing, ok := byName[name]; ok {
			for k, v := range entry {
				if v != nil {
					existing[k] = v
				}
			}
			return
		}
		byName[name] = entry
		order = append(order, name)
	}

	// 1. Switchyard callable models (OpenAI-style {"data": [{"id": ...}]}).
	if c.cfg.SwitchyardURL != "" {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(c.cfg.SwitchyardURL, "/")+"/v1/models", nil)
		if err == nil {
			if c.cfg.InferenceKey != "" {
				req.Header.Set("Authorization", "Bearer "+c.cfg.InferenceKey)
			}
			if resp, err := cli.Do(req); err == nil {
				raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
				resp.Body.Close()
				if resp.StatusCode < 400 {
					var sw struct {
						Data []map[string]any `json:"data"`
					}
					if json.Unmarshal(raw, &sw) == nil {
						for _, m := range sw.Data {
							if id, _ := m["id"].(string); id != "" {
								add(id, map[string]any{
									"name": id, "source": "switchyard", "callable": true,
								})
							}
						}
					}
				}
			}
		}
	}

	// 2. Spoke models (JSON array [{"key": "ns/name", "state": ...}] or {"models": [...]}).
	var spokeErr error
	if c.cfg.SpokeURL != "" {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(c.cfg.SpokeURL, "/")+"/v1/models", nil)
		if err != nil {
			spokeErr = err
		} else {
			if tok := c.spokeToken(); tok != "" {
				req.Header.Set("Authorization", "Bearer "+tok)
			}
			resp, err := cli.Do(req)
			if err != nil {
				spokeErr = err
			} else {
				raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
				resp.Body.Close()
				if resp.StatusCode >= 400 {
					spokeErr = fmt.Errorf("spoke /v1/models status %d", resp.StatusCode)
				} else {
					var arr []map[string]any
					if err := json.Unmarshal(raw, &arr); err != nil {
						var wrap struct {
							Models []map[string]any `json:"models"`
						}
						if err2 := json.Unmarshal(raw, &wrap); err2 == nil {
							arr = wrap.Models
						} else {
							spokeErr = err
						}
					}
					for _, m := range arr {
						name, _ := m["name"].(string)
						if name == "" {
							if key, _ := m["key"].(string); key != "" {
								if _, after, ok := strings.Cut(key, "/"); ok {
									name = after
								} else {
									name = key
								}
							}
						}
						if name == "" {
							continue
						}
						entry := map[string]any{
							"name": name, "source": "switchyard", "callable": true,
							"state": m["state"], "queued": m["queued"], "lastRequestAt": m["lastRequestAt"],
						}
						add(name, entry)
					}
				}
			}
		}
	}

	out := make([]map[string]any, 0, len(order))
	for _, name := range order {
		out = append(out, byName[name])
	}
	return out, spokeErr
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
