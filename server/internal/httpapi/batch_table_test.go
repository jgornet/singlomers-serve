package httpapi_test

import (
	"bytes"
	"context"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
)

// T7: the routes of the 2 CSV files of a batch.
func TestBatchTableRoutes(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	putWorld(t, st, fake)
	for path, want := range map[string]string{
		"1/summary.csv": "batch_summary_1.csv", "2/summary.csv": "batch_summary_2.csv", "3/summary.csv": "batch_summary_3.csv",
		"1/table.csv": "batch_table_1.csv", "2/table.csv": "batch_table_2.csv", "3/table.csv": "batch_table_3.csv",
		"2/table.csv?step=1": "batch_table_2_step_1.csv",
	} {
		rec := get(h, "/api/batches/"+path)
		if rec.Code != 200 || !bytes.Equal(rec.Body.Bytes(), golden(t, want)) {
			t.Errorf("%s: %d %.300s", path, rec.Code, rec.Body)
		}
	}
	for path, name := range map[string]string{
		"1/summary.csv": "Cohort_1__all-embedding-1.summary.csv", "1/table.csv": "Cohort_1__all-embedding-1.csv",
	} {
		if got := get(h, "/api/batches/"+path).Header().Get("Content-Disposition"); got != `attachment; filename="`+name+`"` {
			t.Errorf("%s: %q", path, got)
		}
	}
	if _, err := st.Pool().Exec(context.Background(), `UPDATE batches SET state = 'deriving' WHERE id = 3`); err != nil {
		t.Fatal(err)
	}
	for path, code := range map[string]int{
		"2/table.csv?step=3": 400, "2/table.csv?step=x": 400, "1/table.csv?step=1": 400,
		"3/table.csv": 409, "3/summary.csv": 409, "9/table.csv": 404, "9/summary.csv": 404, "x/table.csv": 400,
	} {
		if rec := get(h, "/api/batches/"+path); rec.Code != code {
			t.Errorf("%s: %d, want %d", path, rec.Code, code)
		}
	}
}
