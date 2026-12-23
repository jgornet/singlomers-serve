package httpapi_test

import (
	"context"
	"encoding/json"
	"reflect"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
)

// T9: the routes of the comparison.
func TestCompareRoutes(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	putWorld(t, st, fake)
	for path, name := range map[string][2]string{
		"runs/7/compare?obs=type": {"compare_runs.json", "7/type"}, "runs/8/compare?obs=section": {"compare_runs.json", "8/section"},
		"batches/3/compare?obs=type": {"compare_batch_3.json", "type"},
	} {
		var all map[string]any
		if err := json.Unmarshal(golden(t, name[0]), &all); err != nil {
			t.Fatal(err)
		}
		rec := get(h, "/api/"+path)
		var got any
		if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil || rec.Code != 200 || !reflect.DeepEqual(got, all[name[1]]) {
			t.Errorf("%s: %d %.400s", path, rec.Code, rec.Body)
		}
	}
	codes := map[string]int{
		"runs/7/compare?obs=missing": 404, "runs/7/compare?obs=x": 400, "runs/7/compare": 404,
		"runs/1/compare?obs=type": 404, "runs/99/compare?obs=type": 404,
		"batches/3/compare?obs=missing": 404, "batches/3/compare?obs=x": 400, "batches/1/compare?obs=type": 404,
	}
	check := func() {
		t.Helper()
		for path, code := range codes {
			if rec := get(h, "/api/"+path); rec.Code != code {
				t.Errorf("%s: %d, want %d", path, rec.Code, code)
			}
		}
	}
	check()
	for _, sql := range []string{
		`UPDATE batches SET state = 'deriving' WHERE id = 3`, `UPDATE runs SET state = 'deriving' WHERE id = 8`,
	} {
		if _, err := st.Pool().Exec(context.Background(), sql); err != nil {
			t.Fatal(err)
		}
	}
	codes = map[string]int{"batches/3/compare?obs=type": 409, "runs/8/compare?obs=type": 404}
	check()
}
