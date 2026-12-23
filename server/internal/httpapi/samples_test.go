package httpapi_test

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
)

type discard struct{ header http.Header }

func (d discard) Header() http.Header         { return d.header }
func (d discard) Write(p []byte) (int, error) { return io.Discard.Write(p) }
func (d discard) WriteHeader(int)             {}

// The sample list has the previews of all samples, cut to 4,000 points, in the order of creation. 4 requests at the
// same time for the 422 samples of production, with 41 MB of previews, stay far below the 512 MiB of a server pod.
func TestListSamplesPreviews(t *testing.T) {
	srv, st, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h, ctx := srv.Routes(), context.Background()
	var empty []map[string]any
	if code := call(t, h, "GET", "/api/samples", nil, &empty); code != 200 || empty == nil || len(empty) != 0 {
		t.Fatalf("no samples: %d %v", code, empty)
	}
	if _, err := st.Pool().Exec(ctx, `
		INSERT INTO samples (id, name, source, bytes, cells, genes, summary, artifact_generation, created_at, preview)
		SELECT 's' || n, 's' || n, 'h5ad', 10, 4992, 2, '{"checks": 1}', 'g' || n, now() - n * interval '1 minute',
		       CASE n WHEN 1 THEN NULL WHEN 2 THEN '[]' WHEN 3 THEN '[[1.5, 2], [3, 4]]' ELSE
		       (SELECT jsonb_agg(jsonb_build_array(k + 0.10000610351562, k + 0.70000076293945)) FROM generate_series(1, CASE n WHEN 4 THEN 4992 ELSE 2400 END) k) END
		FROM generate_series(1, 422) n`); err != nil {
		t.Fatal(err)
	}
	var out []struct {
		ID      string `json:"id"`
		Summary map[string]any
	}
	if code := call(t, h, "GET", "/api/samples", nil, &out); code != 200 || len(out) != 422 {
		t.Fatalf("%d with %d samples", code, len(out))
	}
	points := func(i int) int { p, _ := out[i].Summary["preview"].([]any); return len(p) }
	if _, ok := out[0].Summary["preview"]; ok || out[0].ID != "s1" || out[421].ID != "s422" || out[0].Summary["checks"] != 1.0 {
		t.Errorf("the first sample is %v, the last is %s", out[0], out[421].ID)
	}
	if want := []any{[]any{1.5, 2.0}, []any{3.0, 4.0}}; !reflect.DeepEqual(out[2].Summary["preview"], want) {
		t.Errorf("preview %v", out[2].Summary["preview"])
	}
	if points(1) != 0 || out[1].Summary["preview"] == nil || points(3) != 4000 || points(421) != 2400 {
		t.Errorf("%d, %d and %d points", points(1), points(3), points(421))
	}
	out = nil
	if code := call(t, h, "GET", "/api/samples?compact=1", nil, &out); code != 200 || len(out) != 422 || out[5].Summary["preview"] != nil {
		t.Errorf("compact: %d with %d samples", code, len(out))
	}
	out = nil

	runtime.GC()
	var before, now runtime.MemStats
	runtime.ReadMemStats(&before)
	var wg sync.WaitGroup
	done, peak := make(chan struct{}), uint64(0)
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			h.ServeHTTP(discard{http.Header{}}, httptest.NewRequest("GET", "http://singlomers.com/api/samples", nil))
		}()
	}
	go func() { wg.Wait(); close(done) }()
	for open := true; open; {
		select {
		case <-done:
			open = false
		case <-time.After(5 * time.Millisecond):
		}
		runtime.ReadMemStats(&now)
		peak = max(peak, now.HeapInuse)
	}
	t.Logf("peak heap %d MiB above %d MiB", (peak-min(peak, before.HeapInuse))>>20, before.HeapInuse>>20)
	if peak > before.HeapInuse+150<<20 {
		t.Errorf("4 lists use %d MiB of heap", (peak-before.HeapInuse)>>20)
	}
}
