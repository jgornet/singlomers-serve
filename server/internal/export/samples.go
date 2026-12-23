package export

import (
	"slices"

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
