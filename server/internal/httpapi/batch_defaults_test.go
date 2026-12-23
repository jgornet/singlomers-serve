package httpapi_test

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
)

// T11: a batch writes min_cells_per_sample in its row and in each run, and has 2 to 64 different samples.
func TestBatchDefaults(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}, MaxDataBytes: 1 << 40})
	h := srv.Routes()
	ids := make([]string, 65)
	for i := range ids {
		ids[i] = fmt.Sprintf("s%d", i)
		seedSample(t, st, fake, ids[i], 200, `{}`)
	}
	body := func(samples []string, arguments any) map[string]any {
		out := map[string]any{"name": "b", "model": "cifm-v1", "task": "embedding", "sample_ids": samples}
		if arguments != nil {
			out["arguments"] = arguments
		}
		return out
	}
	for name, tc := range map[string]struct {
		arguments any
		want      float64
	}{
		"absent":   {nil, 100},
		"other":    {map[string]any{"radius": 20}, 100},
		"null":     {map[string]any{"min_cells_per_sample": nil}, 100},
		"empty":    {map[string]any{"min_cells_per_sample": ""}, 100},
		"explicit": {map[string]any{"min_cells_per_sample": 7}, 7},
	} {
		var made struct {
			ID        int64
			Arguments map[string]any
		}
		if code := call(t, h, "POST", "/api/batches", body(ids[:3], tc.arguments), &made); code != 201 {
			t.Fatalf("%s: %d", name, code)
		}
		if made.Arguments["min_cells_per_sample"] != tc.want {
			t.Errorf("%s: the batch has %v", name, made.Arguments)
		}
		var runs int
		if err := st.Pool().QueryRow(context.Background(), `
			SELECT COUNT(*) FROM runs WHERE batch_id = $1 AND (arguments->>'min_cells_per_sample')::float = $2`,
			made.ID, tc.want).Scan(&runs); err != nil || runs != 3 {
			t.Errorf("%s: %d runs have the value, %v", name, runs, err)
		}
	}
	for name, samples := range map[string][]string{
		"none": {}, "1": ids[:1], "65": ids, "repeated": {"s1", "s2", "s1"},
	} {
		for _, path := range []string{"/api/batches", "/api/batches/check"} {
			if code := call(t, h, "POST", path, body(samples, nil), nil); code != 400 {
				t.Errorf("%s samples: %s gives %d", name, path, code)
			}
		}
	}
	if code := call(t, h, "POST", "/api/batches", body(ids[:64], nil), nil); code != 201 {
		t.Errorf("64 samples: %d", code)
	}
}

// T11: /api/config gives the type of each argument.
func TestConfigArguments(t *testing.T) {
	srv, _, _ := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	var got, want map[string]any
	if err := json.Unmarshal(golden(t, "argument_types.json"), &want); err != nil {
		t.Fatal(err)
	}
	if code := call(t, srv.Routes(), "GET", "/api/config", nil, &got); code != 200 {
		t.Fatal(code)
	}
	for key, value := range want {
		if !reflect.DeepEqual(got[key], value) {
			t.Errorf("%s = %v, want %v", key, got[key], value)
		}
	}
}
