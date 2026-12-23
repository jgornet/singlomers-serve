package export_test

import (
	"encoding/json"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/export"
)

// T7: the name of a download is the one of download_name().
func TestRunTableDownloadName(t *testing.T) {
	var names map[string]string
	if err := json.Unmarshal(expected(t, "download_names.json"), &names); err != nil {
		t.Fatal(err)
	}
	for name, want := range names {
		if got := export.DownloadName(name, "embedding", 7, "csv"); got != want {
			t.Errorf("%q: %q, want %q", name, got, want)
		}
	}
}
