package httpapi_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
)

// T13: the routes of the records and the report.
func TestRecordAndReportRoutes(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	putWorld(t, st, fake)
	rec := get(h, "/api/runs/1/records.jsonl?cluster=0&limit=2")
	meta, rows, _ := strings.Cut(rec.Body.String(), "\n")
	if rec.Code != 200 || rec.Header().Get("Content-Type") != "application/x-ndjson" ||
		!strings.Contains(meta, `"total_matching":3`) || strings.Count(rows, `"cluster":0`) != 2 || strings.Count(rows, "\n") != 2 {
		t.Errorf("records: %d %s", rec.Code, rec.Body)
	}
	if rec := get(h, "/api/runs/4/records.jsonl?scope=cells&section=T"); !strings.Contains(rec.Body.String(), `"section":"T"`) {
		t.Errorf("the sections of the input: %d %s", rec.Code, rec.Body)
	}
	if rec := get(h, "/api/runs/1/records.jsonl?scope=genes&cluster=1"); rec.Code != 200 || !strings.Contains(rec.Body.String(), `"log2_fc":`) {
		t.Errorf("the genes of a cluster: %d %s", rec.Code, rec.Body)
	}
	rec = get(h, "/api/runs/7/report.md")
	if rec.Code != 200 || rec.Header().Get("Content-Type") != "text/markdown; charset=utf-8" ||
		!bytes.Equal(rec.Body.Bytes(), golden(t, "report_7.md")) {
		t.Errorf("report: %d %s", rec.Code, rec.Body)
	}
	if _, err := st.Pool().Exec(t.Context(), `UPDATE runs SET state = 'deriving' WHERE id = 2`); err != nil {
		t.Fatal(err)
	}
	for path, code := range map[string]int{
		"1/records.jsonl?limit=0": 400, "1/records.jsonl?sort=nope": 400, "3/records.jsonl?scope=genes": 409, "1/records.jsonl?scope=genes&cluster=3": 400,
		"2/records.jsonl": 404, "2/report.md": 404, "99/records.jsonl": 404, "99/report.md": 404,
	} {
		if rec := get(h, "/api/runs/"+path); rec.Code != code || rec.Header().Get("Content-Type") != "application/json" {
			t.Errorf("%s: %d, want %d", path, rec.Code, code)
		}
	}
}
