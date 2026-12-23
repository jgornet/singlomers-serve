package sanity

import (
	"encoding/json"
	"fmt"
	"sort"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

type CheckStatus string

const (
	StatusPass CheckStatus = "pass"
	StatusWarn CheckStatus = "warn"
	StatusFail CheckStatus = "fail"
)

// CheckItem is 1 check. MarshalJSON adds code and level, the names that the UI reads.
type CheckItem struct {
	Name    string      `json:"name"`
	Status  CheckStatus `json:"status"`
	Message string      `json:"message"`
}

func (c CheckItem) MarshalJSON() ([]byte, error) {
	level := map[CheckStatus]string{StatusFail: "error", StatusWarn: "warning"}[c.Status]
	if level == "" {
		level = "info"
	}
	return json.Marshal(map[string]string{
		"name": c.Name, "status": string(c.Status), "message": c.Message, "code": c.Name, "level": level,
	})
}

const (
	// MinEmbeddingCells is the fewest cells that the PCA and the UMAP of an embedding take (derive.py).
	MinEmbeddingCells = 3
	// MaxBodyBytes is the largest request that Switchyard passes through (PASS_THROUGH_MAX_BODY_BYTES).
	MaxBodyBytes = 256 << 20
	// MaxURIBytes is the default --max-uri-bytes of singlomers-serve.
	MaxURIBytes = 8 << 30
)

// CheckCells is the shared cell check of the run form, the batch form, the 2 create routes and the dispatcher.
func CheckCells(task string, cells int) CheckItem {
	if task == "embedding" && cells < MinEmbeddingCells {
		return CheckItem{
			Name: "embedding_cells", Status: StatusFail,
			Message: fmt.Sprintf("an embedding needs at least %d cells, and the sample has %d", MinEmbeddingCells, cells),
		}
	}
	return CheckItem{Name: "embedding_cells", Status: StatusPass, Message: fmt.Sprintf("%d cells", cells)}
}

// RequestForm is how a request of `bytes` goes to the model: "body", "uri", or "" for a file that no form takes.
// A classification always has the URI form, so its output is always an .npz file.
func RequestForm(task string, bytes int64) string {
	switch {
	case bytes > MaxURIBytes:
		return ""
	case task == "classification" || bytes > MaxBodyBytes:
		return "uri"
	default:
		return "body"
	}
}

type ModelInfo struct {
	Name       string   `json:"name"`
	Vocabulary []string `json:"vocabulary"`
	Spatial    bool     `json:"spatial"`
	MaxCells   int      `json:"max_cells"`
}

type RunCheckRequest struct {
	Task           string             `json:"task"`
	GeneKey        string             `json:"gene_key"`
	CoordinatesKey string             `json:"coordinates_key"`
	SampleKey      string             `json:"sample_key"`
	Clamps         map[string]float64 `json:"clamps,omitempty"`
}

type ResolvedInput struct {
	GeneKey        string `json:"gene_key"`
	CoordinatesKey string `json:"coordinates_key"`
	SampleKey      string `json:"sample_key,omitempty"`
}

type SanityReport struct {
	Passed        bool          `json:"passed"`
	Checks        []CheckItem   `json:"checks"`
	ResolvedInput ResolvedInput `json:"resolved_input"`
	OverlapGenes  int           `json:"overlap_genes"`
}

// Add appends 1 check. A failed check fails the report.
func (r *SanityReport) Add(item CheckItem) {
	r.Checks = append(r.Checks, item)
	r.Passed = r.Passed && item.Status != StatusFail
}

func resolveGeneKey(man storage.SampleManifest, requested string) string {
	if requested != "" {
		return requested
	}
	if _, ok := man.Var["index"]; ok {
		return "index"
	}
	for k := range man.Var {
		return k
	}
	return "index"
}

// ResolveCoordKey is the requested obsm key, or "spatial", or the first key of the sample.
func ResolveCoordKey(man storage.SampleManifest, requested string) string {
	if requested != "" {
		return requested
	}
	if _, ok := man.Obsm["spatial"]; ok {
		return "spatial"
	}
	keys := make([]string, 0, len(man.Obsm))
	for k := range man.Obsm {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	if len(keys) > 0 {
		return keys[0]
	}
	return "spatial"
}

func CheckRun(man storage.SampleManifest, model ModelInfo, req RunCheckRequest) SanityReport {
	geneKey := resolveGeneKey(man, req.GeneKey)
	coordKey := ResolveCoordKey(man, req.CoordinatesKey)
	var checks []CheckItem

	// 1. Gene vocabulary overlap check.
	genes, hasGeneCol := man.Var[geneKey]
	overlap := 0
	if !hasGeneCol || len(genes) == 0 {
		checks = append(checks, CheckItem{
			Name: "gene_key", Status: StatusFail,
			Message: fmt.Sprintf("gene_key %q is missing from sample var columns", geneKey),
		})
	} else {
		vocab := make(map[string]struct{}, len(model.Vocabulary))
		for _, g := range model.Vocabulary {
			vocab[g] = struct{}{}
		}
		for _, g := range genes {
			if _, ok := vocab[g]; ok {
				overlap++
			}
		}
		if len(model.Vocabulary) > 0 && overlap == 0 {
			checks = append(checks, CheckItem{
				Name: "gene_overlap", Status: StatusFail,
				Message: fmt.Sprintf("0 genes in %q match model %s vocabulary", geneKey, model.Name),
			})
		} else {
			checks = append(checks, CheckItem{
				Name: "gene_overlap", Status: StatusPass,
				Message: fmt.Sprintf("%d of %d genes match model vocabulary", overlap, len(genes)),
			})
		}
	}

	// 2. Spatial coordinates check.
	if model.Spatial {
		ob, ok := man.Obsm[coordKey]
		if !ok || ob.Dims < 2 {
			checks = append(checks, CheckItem{
				Name: "coordinates", Status: StatusFail,
				Message: fmt.Sprintf("coordinates_key %q missing or fewer than 2 dimensions", coordKey),
			})
		} else if !ob.Finite {
			checks = append(checks, CheckItem{
				Name: "coordinates", Status: StatusFail,
				Message: fmt.Sprintf("coordinates_key %q contains non-finite values", coordKey),
			})
		} else {
			checks = append(checks, CheckItem{
				Name: "coordinates", Status: StatusPass,
				Message: fmt.Sprintf("coordinates %q valid (%dD)", coordKey, ob.Dims),
			})
		}
	}

	// 3. Simulation clamp validation.
	if req.Task == "simulation" && len(req.Clamps) > 0 {
		geneSet := make(map[string]struct{}, len(genes))
		for _, g := range genes {
			geneSet[g] = struct{}{}
		}
		var missing []string
		for g := range req.Clamps {
			if _, ok := geneSet[g]; !ok {
				missing = append(missing, g)
			}
		}
		sort.Strings(missing)
		if len(missing) > 0 {
			checks = append(checks, CheckItem{
				Name: "clamps", Status: StatusFail,
				Message: fmt.Sprintf("clamped genes missing from %q: %v", geneKey, missing),
			})
		} else {
			checks = append(checks, CheckItem{
				Name: "clamps", Status: StatusPass,
				Message: fmt.Sprintf("%d clamped genes verified", len(req.Clamps)),
			})
		}
	}

	passed := true
	for _, c := range checks {
		if c.Status == StatusFail {
			passed = false
			break
		}
	}
	return SanityReport{
		Passed:       passed,
		Checks:       checks,
		OverlapGenes: overlap,
		ResolvedInput: ResolvedInput{
			GeneKey:        geneKey,
			CoordinatesKey: coordKey,
			SampleKey:      req.SampleKey,
		},
	}
}
