package sanity_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/sanity"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

func TestT15SanityAndLMDBChecks(t *testing.T) {
	man := storage.SampleManifest{
		Version: 1, Cells: 100, Genes: 3,
		Var: map[string][]string{
			"index":   {"G1", "G2", "G3"},
			"ensembl": {"ENSG1", "ENSG2", "ENSG3"},
		},
		Obsm: map[string]storage.ObsmMeta{
			"spatial":   {Dims: 2, Finite: true},
			"X_spatial": {Dims: 3, Finite: true},
		},
	}
	model := sanity.ModelInfo{
		Name: "cifm", Vocabulary: []string{"ENSG1", "ENSG2"}, Spatial: true,
	}

	// Non-index gene_key + non-spatial coordinates_key passes with clamps.
	rep := sanity.CheckRun(man, model, sanity.RunCheckRequest{
		Task: "simulation", GeneKey: "ensembl", CoordinatesKey: "X_spatial",
		Clamps: map[string]float64{"ENSG1": 1.0},
	})
	if !rep.Passed || rep.OverlapGenes != 2 || rep.ResolvedInput.GeneKey != "ensembl" {
		t.Fatalf("expected pass, got %+v", rep)
	}

	// Missing clamped gene fails.
	bad := sanity.CheckRun(man, model, sanity.RunCheckRequest{
		Task: "simulation", GeneKey: "ensembl", CoordinatesKey: "X_spatial",
		Clamps: map[string]float64{"MISSING": 1.0},
	})
	if bad.Passed {
		t.Fatalf("expected failure for missing clamp gene: %+v", bad)
	}

	// LMDB dataset .ready check and prefix traversal prevention.
	root := t.TempDir()
	ds := filepath.Join(root, "ds1")
	if err := os.MkdirAll(ds, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := sanity.CheckLMDBDataset(root, ds); err == nil {
		t.Fatal("expected error when .ready is missing")
	}
	if err := os.WriteFile(filepath.Join(ds, ".ready"), []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := sanity.CheckLMDBDataset(root, ds); err != nil {
		t.Fatalf("expected pass with .ready: %v", err)
	}
	if err := sanity.CheckLMDBDataset(root, filepath.Join(root, "..", "escape")); err == nil {
		t.Fatal("expected path traversal rejection")
	}
}
