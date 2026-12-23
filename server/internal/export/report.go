package export

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// maxReportBytes is MAX_REPORT_MD_BYTES of agent_format.py.
const maxReportBytes = 8_192

// reportDigest is the part of agent.json that the report reads. A value keeps its text.
type reportDigest struct {
	Run struct {
		ID    int64  `json:"id"`
		Task  string `json:"task"`
		Model string `json:"model"`
	} `json:"run"`
	Sample struct {
		Name  string `json:"name"`
		Cells any    `json:"cells"`
		Genes any    `json:"genes"`
	} `json:"sample"`
	Anomalies []string `json:"anomalies"`
	Truncated bool     `json:"truncated"`
	Sanity    *struct {
		Passed   any `json:"passed"`
		Warnings any `json:"warning_count"`
	} `json:"sanity"`
	Artifacts json.RawMessage `json:"artifacts"` // the order of the keys is the order of the rows
	Embedding *struct {
		Clustering struct {
			Clusters []struct {
				Cluster any `json:"cluster"`
				Cells   any `json:"cells"`
				Spatial struct {
					SameCluster any `json:"same_cluster_spatial_15nn_median"`
				} `json:"spatial"`
				TopGenes []struct {
					Gene string `json:"gene"`
				} `json:"top_genes"`
			} `json:"clusters"`
		} `json:"clustering"`
	} `json:"embedding"`
	Simulation *struct {
		Scores struct {
			Gene struct {
				Model    struct{ Median any } `json:"model"`
				Baseline struct{ Median any } `json:"baseline"`
			} `json:"gene_pearson_r"`
		} `json:"scores"`
		TopImproved []struct {
			GeneID    string  `json:"gene_id"`
			Symbol    *string `json:"symbol"`
			RModel    any     `json:"r_model"`
			RBaseline any     `json:"r_baseline"`
			DeltaR    any     `json:"delta_r"`
		} `json:"top_improved_over_baseline"`
	} `json:"simulation"`
	Classification *struct {
		PerClass []struct {
			Label            string `json:"label"`
			Cells            any    `json:"cells"`
			MedianConfidence any    `json:"median_confidence"`
			MedianMargin     any    `json:"median_margin"`
		} `json:"per_class"`
	} `json:"classification"`
}

// WriteRunReportMD writes report.md, as render_run_markdown() of agent_format.py: 4 sections from agent.json, with the
// state of the row of the run. The table of the results loses rows until the text has 8,192 bytes or fewer.
func WriteRunReportMD(ctx context.Context, w io.Writer, st *store.Store, obj *storage.ObjectStore, run RunExportInput) error {
	return withLease(ctx, st, "run", run.RunID, run.ArtifactGeneration, func(ctx context.Context) error {
		man, err := obj.ReadGenerationManifest(ctx, run.ArtifactGeneration)
		if err != nil {
			return err
		}
		if man.Files["agent.json"] == "" {
			return fmt.Errorf("agent.json: %w", storage.ErrObjectNotFound)
		}
		raw, err := obj.GetBytes(ctx, obj.GCSBucket(), man.Files["agent.json"])
		if err != nil {
			return err
		}
		var digest reportDigest
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.UseNumber()
		if err := dec.Decode(&digest); err != nil {
			return fmt.Errorf("agent.json: %w", err)
		}
		paths, err := artifactPaths(digest.Artifacts)
		if err != nil {
			return fmt.Errorf("agent.json: %w", err)
		}
		var text string
		for _, rows := range []int{32, 12, 8, 4, 2, 0} {
			if text = digest.markdown(run.State, paths, rows); len(text) <= maxReportBytes {
				break
			}
		}
		_, err = io.WriteString(w, text)
		return err
	})
}

// artifactPaths lists the paths of each group in the order of the file. The size of the output is not a path.
func artifactPaths(raw json.RawMessage) ([][]any, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if _, err := dec.Token(); err != nil { // {
		return nil, err
	}
	var out [][]any
	for dec.More() {
		if _, err := dec.Token(); err != nil { // the name of the group
			return nil, err
		}
		if _, err := dec.Token(); err != nil { // {
			return nil, err
		}
		for dec.More() {
			key, err := dec.Token()
			if err != nil {
				return nil, err
			}
			var value any
			if err := dec.Decode(&value); err != nil {
				return nil, err
			}
			if path, ok := value.(string); ok {
				out = append(out, []any{key, path})
			}
		}
		if _, err := dec.Token(); err != nil { // }
			return nil, err
		}
	}
	return out, nil
}

// pythonText is str() of a value of a JSON file. A json.Number keeps the text of Python.
func pythonText(value any) string {
	switch value := value.(type) {
	case nil:
		return "None"
	case bool:
		if value {
			return "True"
		}
		return "False"
	default:
		return fmt.Sprint(value)
	}
}

var markdownCell = strings.NewReplacer(`\`, `\\`, "|", `\|`, "`", "'")

func mdCell(value any) string {
	if value == nil {
		return ""
	}
	return markdownCell.Replace(sanitizeLabel(pythonText(value), 80))
}

func mdTable(header []string, rows [][]any) []string {
	lines := []string{"| " + strings.Join(header, " | ") + " |", "|" + strings.Repeat("---|", len(header))}
	for _, row := range rows {
		cells := make([]string, len(row))
		for i, value := range row {
			cells[i] = mdCell(value)
		}
		lines = append(lines, "| "+strings.Join(cells, " | ")+" |")
	}
	return lines
}

func (d reportDigest) markdown(state string, paths [][]any, rows int) string {
	lines := []string{fmt.Sprintf("# Run %d: %s of %s", d.Run.ID, mdCell(d.Run.Task), mdCell(d.Sample.Name)), "", "## Run", ""}
	lines = append(lines, mdTable([]string{"Field", "Value"}, [][]any{
		{"model", d.Run.Model}, {"state", state}, {"cells", d.Sample.Cells}, {"genes", d.Sample.Genes},
	})...)
	passed, warnings := "None", "0"
	if d.Sanity != nil {
		passed, warnings = pythonText(d.Sanity.Passed), pythonText(d.Sanity.Warnings)
	}
	lines = append(lines, "", "## Sanity and anomalies", "", fmt.Sprintf("- Sanity passed: %s. Warnings: %s.", passed, warnings))
	for _, anomaly := range d.Anomalies {
		lines = append(lines, "- Anomaly: "+mdCell(anomaly))
	}
	if len(d.Anomalies) == 0 {
		lines = append(lines, "- No anomaly.")
	}
	if d.Truncated {
		lines = append(lines, "- The digest is truncated.")
	}
	lines = append(append(lines, "", "## Results", ""), d.results(rows)...)
	lines = append(append(lines, "", "## Artifacts", ""), mdTable([]string{"Artifact", "Path"}, paths)...)
	return strings.Join(lines, "\n") + "\n"
}

// results is result_tables() of agent_format.py.
func (d reportDigest) results(rows int) []string {
	var table [][]any
	switch {
	case d.Run.Task == "embedding" && d.Embedding != nil:
		clusters := d.Embedding.Clustering.Clusters
		for _, c := range clusters[:min(rows, len(clusters))] {
			genes := make([]string, 0, 4)
			for _, gene := range c.TopGenes[:min(4, len(c.TopGenes))] {
				name := []rune(gene.Gene)
				genes = append(genes, string(name[:min(16, len(name))]))
			}
			table = append(table, []any{c.Cluster, c.Cells, c.Spatial.SameCluster, strings.Join(genes, ", ")})
		}
		return mdTable([]string{"Cluster", "Cells", "Spatial 15-NN", "Top genes"}, table)
	case d.Run.Task == "simulation" && d.Simulation != nil:
		score := d.Simulation.Scores.Gene
		for _, g := range d.Simulation.TopImproved[:min(rows, len(d.Simulation.TopImproved))] {
			name := g.GeneID
			if g.Symbol != nil && *g.Symbol != "" {
				name = *g.Symbol
			}
			table = append(table, []any{name, g.RModel, g.RBaseline, g.DeltaR})
		}
		return append([]string{
			fmt.Sprintf("- Median gene r: model %s, baseline %s", pythonText(score.Model.Median), pythonText(score.Baseline.Median)), "",
		}, mdTable([]string{"Gene", "r model", "r baseline", "delta r"}, table)...)
	case d.Run.Task == "classification" && d.Classification != nil:
		classes := d.Classification.PerClass
		for _, c := range classes[:min(rows, len(classes))] {
			table = append(table, []any{c.Label, c.Cells, c.MedianConfidence, c.MedianMargin})
		}
		return mdTable([]string{"Class", "Cells", "Median confidence", "Median margin"}, table)
	}
	return []string{"- The digest is cut to its envelope. Read the run with records.jsonl."}
}
