package sanity

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// CheckLMDBDataset verifies that a registered LMDB training dataset resides under
// datasetsRoot (the optional read-only Filestore mount at /mnt/cedana-csx/datasets)
// and contains a .ready marker file.
func CheckLMDBDataset(datasetsRoot, nfsPath string) error {
	if datasetsRoot == "" {
		return fmt.Errorf("datasets prefix is not configured")
	}
	cleanRoot := filepath.Clean(datasetsRoot)
	target := filepath.Clean(nfsPath)
	if target != cleanRoot && !strings.HasPrefix(target, cleanRoot+string(filepath.Separator)) {
		return fmt.Errorf("dataset path %q is outside allowed prefix %q", target, cleanRoot)
	}
	info, err := os.Stat(target)
	if err != nil {
		return fmt.Errorf("dataset directory not accessible: %w", err)
	}
	if !info.IsDir() {
		return fmt.Errorf("dataset path %q is not a directory", target)
	}
	if _, err := os.Stat(filepath.Join(target, ".ready")); err != nil {
		return fmt.Errorf("dataset cache missing .ready marker: %w", err)
	}
	return nil
}
