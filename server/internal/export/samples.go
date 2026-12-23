package export

import (
	"context"
	"encoding/json"
	"slices"
	"strings"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

// symbolColumns are the var columns that can have the symbol of a gene, as SYMBOL_COLUMNS of clamps.py.
var symbolColumns = []string{"symbol", "gene_names", "gene_symbol", "feature_name"}

// Gene is 1 gene of a sample. Symbol is nil when the sample has none.
type Gene struct {
	ID     string  `json:"id"`
	Symbol *string `json:"symbol"`
}

// SampleGenes lists the genes of a sample as sample_genes() of clamps.py does. ErrNoColumn for an unknown gene key.
func SampleGenes(man storage.SampleManifest, geneKey string) ([]Gene, error) {
	ids, ok := man.Var[geneKey]
	if !ok {
		return nil, ErrNoColumn
	}
	var symbols []string
	if i := slices.IndexFunc(symbolColumns, func(name string) bool {
		_, ok := man.Var[name]
		return ok && name != geneKey
	}); i >= 0 {
		symbols = man.Var[symbolColumns[i]]
	}
	out := make([]Gene, len(ids))
	for i, id := range ids {
		out[i].ID = id
		if i < len(symbols) && !slices.Contains(missingText, symbols[i]) {
			out[i].Symbol = &symbols[i]
		}
	}
	return out, nil
}

// missingText is how the manifest stores a missing value: str() of None, NaN and pandas.NA, or no text.
var missingText = []string{"", "nan", "None", "<NA>"}

// SampleColumn returns the little-endian bytes of `x`, `y`, `obs:<name>` or `gene:<id>` of a sample, as sample_column()
// of samples.py does. `summary` is the summary of the row, which has the order of the coordinates and of the categories.
func SampleColumn(
	ctx context.Context, obj *storage.ObjectStore, gen string, man storage.SampleManifest, summary []byte,
	name, coordinatesKey string,
) ([]byte, error) {
	var sum struct {
		Coordinates []string     `json:"coordinates"`
		Obs         []viewColumn `json:"obs"`
	}
	if err := json.Unmarshal(summary, &sum); err != nil {
		return nil, err
	}
	kind, rest, _ := strings.Cut(name, ":")
	switch {
	case name == "x" || name == "y":
		if coordinatesKey == "" && len(sum.Coordinates) > 0 {
			coordinatesKey = sum.Coordinates[0]
		}
		if coordinatesKey == "" {
			return nil, ErrNoColumn
		}
		return coordinate(ctx, obj, RunExportInput{SampleArtifactGeneration: gen, CoordinatesKey: coordinatesKey}, name)
	case kind == "obs":
		i := slices.IndexFunc(sum.Obs, func(c viewColumn) bool { return c.Name == rest })
		if i < 0 || sum.Obs[i].Kind == "category" && len(sum.Obs[i].Categories) == 0 {
			return nil, ErrNoColumn // the summary has no names for more than 65,535 categories
		}
		return obsColumn(ctx, obj, gen, rest, sum.Obs[i])
	case kind == "gene":
		position := slices.Index(man.Var["index"], rest)
		if position < 0 {
			return nil, ErrNoColumn
		}
		values, err := obj.ReadGeneColumn(ctx, gen, position)
		if err != nil {
			return nil, err
		}
		return float32Bytes(values), nil
	}
	return nil, ErrNoColumn
}
