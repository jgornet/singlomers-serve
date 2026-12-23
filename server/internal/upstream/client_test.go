package upstream

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

func writeTo(w io.Writer) OutputSink {
	return func(body io.Reader, _ int64) (int64, error) { return io.Copy(w, body) }
}

func newFake(t *testing.T, handler http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return New(Config{SwitchyardURL: srv.URL + "/", InferenceKey: "key-1", HTTPClient: srv.Client()})
}

// T1: the exact escaped path, the auth header, the query, the content type and a streamed body.
func TestCallGPUPostsToTissuePath(t *testing.T) {
	var got *http.Request
	var gotBody []byte
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.URL.Path, "/v1/tissue/") {
			http.NotFound(w, r)
			return
		}
		got = r.Clone(context.Background())
		gotBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/x-npy")
		w.Header().Set("x-singlomers-cells", "3")
		_, _ = w.Write([]byte("OUTPUT"))
	})
	var out bytes.Buffer
	// io.MultiReader hides the length, as an object stream does.
	res, err := c.CallGPU(context.Background(), GPURequest{
		Model: "ns/m 1", Task: "embedding", Query: url.Values{"gene_key": {"ensembl id"}},
		Body: io.MultiReader(strings.NewReader("BODY")), ContentLength: 4, ContentType: "application/x-hdf5",
	}, writeTo(&out))
	if err != nil {
		t.Fatal(err)
	}
	if path := got.URL.EscapedPath(); path != "/v1/models/ns%2Fm%201/v1/tissue/embedding" {
		t.Fatalf("path = %s", path)
	}
	if got.Header.Get("Authorization") != "Bearer key-1" || got.Header.Get("Content-Type") != "application/x-hdf5" {
		t.Fatalf("headers = %v", got.Header)
	}
	if got.URL.Query().Get("gene_key") != "ensembl id" || got.ContentLength != 4 || string(gotBody) != "BODY" {
		t.Fatalf("query=%v length=%d body=%q", got.URL.Query(), got.ContentLength, gotBody)
	}
	if out.String() != "OUTPUT" || res.OutputBytes != 6 || res.Cells == nil || *res.Cells != 3 || res.StatusCode != 200 {
		t.Fatalf("out=%q res=%+v", out.String(), res)
	}
	for _, in := range []GPURequest{{Task: "embedding"}, {Model: "m"}} {
		if _, err := c.CallGPU(context.Background(), in, writeTo(&out)); err == nil {
			t.Fatalf("%+v: an empty model or task must fail", in)
		}
	}
}

// T2: the cell count of the header and of the JSON receipt.
func TestCallGPUCells(t *testing.T) {
	const receipt = `{"output_uri":"s3://b/k","cells":5}`
	for _, tc := range []struct {
		name, reqType, respType, header, body string
		cells                                 int // 0: no count
		fails                                 bool
	}{
		{"npy header", "application/x-hdf5", "application/x-npy", "7", "x", 7, false},
		{"h5ad header", "application/x-hdf5", "application/x-hdf5", "8", "x", 8, false},
		{"no header", "application/x-hdf5", "application/x-npy", "", "x", 0, false},
		{"malformed header", "application/x-hdf5", "application/x-npy", "many", "x", 0, true},
		{"zero header", "application/x-hdf5", "application/x-npy", "0", "x", 0, true},
		{"JSON for the body form", "application/x-hdf5", "application/json", "", receipt, 0, true},
		{"receipt", "application/json", "application/json", "", receipt, 5, false},
		{"receipt and equal header", "application/json", "application/json", "5", receipt, 5, false},
		{"receipt and other header", "application/json", "application/json", "6", receipt, 0, true},
		{"receipt with a negative count", "application/json", "application/json", "", `{"output_uri":"s3://b/k","cells":-1}`, 0, true},
		{"receipt with no URI", "application/json", "application/json", "", `{"cells":5}`, 0, true},
		{"malformed receipt", "application/json", "application/json", "", `{"output_uri"`, 0, true},
		{"file for the URI form", "application/json", "application/x-npy", "5", "x", 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", tc.respType)
				if tc.header != "" {
					w.Header().Set("x-singlomers-cells", tc.header)
				}
				_, _ = w.Write([]byte(tc.body))
			})
			res, err := c.CallGPU(context.Background(), GPURequest{
				Model: "m", Task: "embedding", Body: strings.NewReader("{}"), ContentType: tc.reqType,
			}, writeTo(io.Discard))
			if (err != nil) != tc.fails {
				t.Fatalf("err = %v, want failure %v", err, tc.fails)
			}
			if tc.fails {
				return
			}
			if (tc.cells == 0) != (res.Cells == nil) || (res.Cells != nil && *res.Cells != tc.cells) {
				t.Fatalf("cells = %v, want %d", res.Cells, tc.cells)
			}
			if tc.reqType == "application/json" && res.OutputURI != "s3://b/k" {
				t.Fatalf("output URI = %q", res.OutputURI)
			}
		})
	}
}

// T3: the typed error, with Retry-After as seconds, as an HTTP date, and malformed.
func TestCallGPUUpstreamError(t *testing.T) {
	const envelope = `{"error":{"message":"parked","type":"error","code":"capacity_unavailable"}}`
	for _, tc := range []struct {
		name, retryAfter, body, code string
		status                       int
		low, high                    time.Duration
	}{
		{"seconds", "30", envelope, "capacity_unavailable", 503, 30 * time.Second, 30 * time.Second},
		{"date", time.Now().Add(90 * time.Second).UTC().Format(http.TimeFormat), envelope, "capacity_unavailable", 429, 80 * time.Second, 90 * time.Second},
		{"past date", "Wed, 21 Oct 2015 07:28:00 GMT", envelope, "capacity_unavailable", 503, 0, 0},
		{"malformed", "soon", envelope, "capacity_unavailable", 503, 0, 0},
		{"negative", "-5", envelope, "capacity_unavailable", 503, 0, 0},
		{"absent, no envelope", "", "bad gateway", "", 502, 0, 0},
		{"numeric code", "", `{"error":{"code":404}}`, "", 404, 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
				if tc.retryAfter != "" {
					w.Header().Set("Retry-After", tc.retryAfter)
				}
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			})
			res, err := c.CallGPU(context.Background(), GPURequest{Model: "m", Task: "embedding"}, writeTo(io.Discard))
			var up *UpstreamError
			if !errors.As(err, &up) {
				t.Fatalf("err = %v (%T)", err, err)
			}
			if up.StatusCode != tc.status || res.StatusCode != tc.status || up.Code != tc.code || up.Body != tc.body {
				t.Fatalf("error = %+v", up)
			}
			if up.RetryAfter < tc.low || up.RetryAfter > tc.high {
				t.Fatalf("RetryAfter = %s, want %s to %s", up.RetryAfter, tc.low, tc.high)
			}
		})
	}
	big := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(500)
		_, _ = w.Write(bytes.Repeat([]byte("x"), maxErrorBody+10))
	})
	_, err := big.CallGPU(context.Background(), GPURequest{Model: "m", Task: "embedding"}, writeTo(io.Discard))
	var up *UpstreamError
	if !errors.As(err, &up) || len(up.Body) != maxErrorBody {
		t.Fatalf("an error body keeps at most %d bytes: %d", maxErrorBody, len(up.Body))
	}
}
