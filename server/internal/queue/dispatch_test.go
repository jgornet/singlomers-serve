package queue_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/queue"
)

// uriAnswer is the URI form of singlomers-serve: it writes the output object, then it answers with a receipt.
func uriAnswer(e **queueEnv, write bool, uri func(planned string) string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]string
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		if write {
			(*e).s3.Put("singlomers-gke", strings.TrimPrefix(payload["output_uri"], "s3://singlomers-gke/"), []byte("NPZ"))
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("x-singlomers-cells", "3")
		_, _ = fmt.Fprintf(w, `{"output_uri":%q,"cells":3}`, uri(payload["output_uri"]))
	}
}

func same(uri string) string { return uri }

// T7: a fault before the call makes 0 upstream calls, and a fault after it enqueues no derive job.
func TestDispatchFailsClosed(t *testing.T) {
	for _, tc := range []struct {
		name, task string
		break_     func(e *queueEnv)
		calls      int
		status     int
	}{
		{"no generation", "embedding", func(e *queueEnv) { e.exec(`UPDATE samples SET artifact_generation = ''`) }, 0, 0},
		{"no manifest", "embedding", func(e *queueEnv) { e.exec(`UPDATE samples SET artifact_generation = 'gone'`) }, 0, 0},
		{"no request object", "embedding", func(e *queueEnv) {
			_ = e.obj.DeleteObject(context.Background(), "singlomers-gke-hot", "gen/s1-gen/request.h5ad")
		}, 0, 0},
		{"no sample file for the URI form", "classification", func(*queueEnv) {}, 0, 0},
		{"2 cells", "embedding", func(e *queueEnv) { e.exec(`UPDATE samples SET cells = 2`) }, 0, 400},
		{"short read", "embedding", func(e *queueEnv) {
			e.handler = func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/x-npy")
				w.Header().Set("Content-Length", "100")
				_, _ = w.Write([]byte("SHORT"))
			}
		}, 2, 502},
		{"empty output", "embedding", func(e *queueEnv) {
			e.handler = func(w http.ResponseWriter, _ *http.Request) { w.Header().Set("Content-Type", "application/x-npy") }
		}, 2, 502},
		{"failed Wasabi upload", "embedding", func(e *queueEnv) { e.s3.FailPuts(true) }, 2, 502},
		{"no output object", "classification", func(e *queueEnv) {
			e.s3.Put("singlomers-gke", "samples/s1/sample.h5ad", []byte("SAMPLE"))
			e.handler = uriAnswer(&e, false, same)
		}, 2, 502},
		{"another output URI", "classification", func(e *queueEnv) {
			e.s3.Put("singlomers-gke", "samples/s1/sample.h5ad", []byte("SAMPLE"))
			e.handler = uriAnswer(&e, true, func(string) string { return "s3://singlomers-gke/runs/1/other.npz" })
		}, 2, 502},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := newQueueEnv(t, okOutput)
			tc.break_(e)
			id := e.run("s1", tc.task, 0)
			e.start(queue.Config{MaxGPUAttempts: 2})
			got, _ := e.wait(id, "failed", "deriving")
			if got.State != "failed" || got.Status == nil || *got.Status != tc.status || e.callCount() != tc.calls {
				t.Fatalf("run = %+v (status %v) after %d calls", got, *got.Status, e.callCount())
			}
			if n := e.deriveJobs(); n != 0 {
				t.Fatalf("%d derive jobs", n)
			}
		})
	}
}

// T10: the row and the Wasabi object of a finished GPU call, for the 2 forms.
func TestDispatchRecordsTheRequestAndTheOutput(t *testing.T) {
	for _, tc := range []struct {
		task, form, key, contentType string
		requestBytes, outputBytes    int64
		length                       bool // the answer has a Content-Length
	}{
		{"embedding", "body", "output.npy", "application/x-npy", 7, 6, true},
		{"embedding", "body", "output.npy", "application/x-npy", 7, 6, false},
		{"simulation", "body", "output.h5ad", "application/x-hdf5", 7, 6, true},
		{"classification", "uri", "output.npz", "application/octet-stream", 6, 3, true},
	} {
		t.Run(fmt.Sprint(tc.task, tc.length), func(t *testing.T) {
			var e *queueEnv
			e = newQueueEnv(t, func(w http.ResponseWriter, r *http.Request) {
				if tc.form == "uri" {
					uriAnswer(&e, true, same)(w, r)
					return
				}
				if body, _ := io.ReadAll(r.Body); string(body) != "REQUEST" || r.ContentLength != 7 {
					http.Error(w, "the body is not the request object", 400)
					return
				}
				w.Header().Set("Content-Type", tc.contentType)
				w.Header().Set("x-singlomers-cells", "3")
				_, _ = w.Write([]byte("OUT"))
				if !tc.length {
					w.(http.Flusher).Flush() // a chunked answer
				}
				_, _ = w.Write([]byte("PUT"))
			})
			e.s3.Put("singlomers-gke", "samples/s1/sample.h5ad", []byte("SAMPLE"))
			id := e.run("s1", tc.task, 0)
			e.start(queue.Config{})
			if got, _ := e.wait(id, "failed", "deriving"); got.State != "deriving" {
				t.Fatalf("run = %+v", got)
			}
			var form, key string
			var requestBytes, outputBytes int64
			var cells int
			if err := e.pool.QueryRow(context.Background(), `
				SELECT form #>> '{}', output_key, request_bytes, output_bytes, cells FROM runs WHERE id = $1`, id).
				Scan(&form, &key, &requestBytes, &outputBytes, &cells); err != nil {
				t.Fatal(err)
			}
			wantKey := fmt.Sprintf("runs/%d/e1/%s", id, tc.key)
			if form != tc.form || key != wantKey || requestBytes != tc.requestBytes || outputBytes != tc.outputBytes || cells != 3 {
				t.Fatalf("form=%s key=%s request=%d output=%d cells=%d", form, key, requestBytes, outputBytes, cells)
			}
			data, contentType, ok := e.s3.Get("singlomers-gke", wantKey)
			if !ok || int64(len(data)) != tc.outputBytes || contentType != tc.contentType {
				t.Fatalf("object: %q %s %v", data, contentType, ok)
			}
			if n := e.deriveJobs(); n != 1 {
				t.Fatalf("%d derive jobs", n)
			}
		})
	}
}
