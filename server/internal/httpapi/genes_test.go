package httpapi_test

import (
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

const goldenDir = "../export/testdata"

// putGoldens puts the objects of web/scripts/write_export_goldens.py in the hot bucket.
func putGoldens(t *testing.T, fake *storage.FakeS3) {
	t.Helper()
	root := filepath.Join(goldenDir, "hot")
	if err := filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		raw, err := os.ReadFile(path)
		key, _ := filepath.Rel(root, path)
		fake.Put("singlomers-gke-hot", filepath.ToSlash(key), raw)
		return err
	}); err != nil {
		t.Fatal(err)
	}
}

func golden(t *testing.T, name string) []byte {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(goldenDir, "expected", name))
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

// T1: the genes have an ID and a symbol, as sample_genes() of the FastAPI application gives them.
func TestSampleGenes(t *testing.T) {
	srv, st, fake := newTestServer(t, httpapi.Config{AllowedHosts: []string{"singlomers.com"}})
	h := srv.Routes()
	seedSample(t, st, fake, "odd", 6, `{"gene_key": "ensembl"}`)
	seedSample(t, st, fake, "plain", 3, `{"gene_key": null}`)
	putGoldens(t, fake)

	type answer struct {
		GeneKey string `json:"gene_key"`
		Genes   any    `json:"genes"`
	}
	var want map[string]any
	if err := json.Unmarshal(golden(t, "sample_genes.json"), &want); err != nil {
		t.Fatal(err)
	}
	for query, key := range map[string]string{
		"": "ensembl", "?gene_key=index": "index", "?gene_key=ensembl": "ensembl",
		"?gene_key=gene_names": "gene_names", "?gene_key=feature_name": "feature_name",
	} {
		var got answer
		if code := call(t, h, "GET", "/api/samples/odd/genes"+query, nil, &got); code != 200 || got.GeneKey != key {
			t.Errorf("%q: %d with the key %q", query, code, got.GeneKey)
		}
		if !reflect.DeepEqual(got.Genes, want[key]) {
			t.Errorf("%q: %v, want %v", query, got.Genes, want[key])
		}
	}
	var got answer
	plain := []any{map[string]any{"id": "A", "symbol": nil}, map[string]any{"id": "B", "symbol": nil}}
	if code := call(t, h, "GET", "/api/samples/plain/genes", nil, &got); code != 200 || got.GeneKey != "index" || !reflect.DeepEqual(got.Genes, plain) {
		t.Errorf("no gene key and no symbols: %d %v", code, got)
	}
	if code := call(t, h, "GET", "/api/samples/odd/genes?gene_key=other", nil, nil); code != 400 {
		t.Errorf("an unknown gene key gives %d", code)
	}
	if code := call(t, h, "GET", "/api/samples/none/genes", nil, nil); code != 404 {
		t.Errorf("an unknown sample gives %d", code)
	}
}
