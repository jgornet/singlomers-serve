package export

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// BatchMember is a done run of a batch.
type BatchMember struct {
	RunExportInput
	SampleID string
}

// BatchExportInput is a batch in the state done, with its done members in batch order.
type BatchExportInput struct {
	ID                 int64
	Task               string
	ArtifactGeneration string
	Members            []BatchMember
}

func (b BatchExportInput) member(run int64) (BatchMember, error) {
	i := slices.IndexFunc(b.Members, func(m BatchMember) bool { return m.RunID == run })
	if i < 0 {
		return BatchMember{}, fmt.Errorf("run %d of view.json is not a done member of the batch", run)
	}
	return b.Members[i], nil
}

// batchSample is the identity of a member in view.json of a batch.
type batchSample struct {
	RunID      int64  `json:"run_id"`
	SampleID   string `json:"sample_id"`
	SampleName string `json:"sample_name"`
	Cells      int    `json:"cells"`
}

func (s batchSample) lead() []string {
	return []string{strconv.FormatInt(s.RunID, 10), s.SampleID, s.SampleName}
}

// cohortView is the part of view.json of a batch that the summary and the table read. A number keeps its text.
type cohortView struct {
	Cells    int `json:"cells"`
	NumSteps int `json:"num_steps"`
	Samples  []struct {
		batchSample
		Offset int `json:"offset"`
	} `json:"samples"`
	ClusterBySample [][]int64         `json:"cluster_by_sample"`
	MixingEntropy   []json.RawMessage `json:"mixing_entropy"`
	Classification  struct {
		Labels    []string `json:"labels"`
		PerSample []struct {
			batchSample
			Counts         []json.RawMessage `json:"counts"`
			Shares         []json.RawMessage `json:"shares"`
			MeanConfidence json.RawMessage   `json:"mean_confidence"`
			LowMarginCells json.RawMessage   `json:"low_margin_cells"`
		} `json:"per_sample"`
	} `json:"classification"`
	PerSample []struct {
		batchSample
		ScoredCells   json.RawMessage `json:"scored_cells"`
		ModelGeneR    json.RawMessage `json:"model_gene_r"`
		BaselineGeneR json.RawMessage `json:"baseline_gene_r"`
		GainGeneR     json.RawMessage `json:"gain_gene_r"`
		ModelCellR    json.RawMessage `json:"model_cell_r"`
		BaselineCellR json.RawMessage `json:"baseline_cell_r"`
		Clamps        []struct {
			ID    string `json:"id"`
			Token string `json:"token"`
		} `json:"clamps"`
	} `json:"per_sample"`
}

func texts(values ...json.RawMessage) []string {
	out := make([]string, len(values))
	for i := range values {
		if len(values[i]) > 0 {
			out[i] = jsonText(values, i)
		}
	}
	return out
}

// StreamBatchSummaryCSV writes the cohort summary, as iter_batch_summary_csv() of batches.py.
func StreamBatchSummaryCSV(
	ctx context.Context, w io.Writer, st *store.Store, obj *storage.ObjectStore, batch BatchExportInput,
) error {
	return withLease(ctx, st, "batch", batch.ID, batch.ArtifactGeneration, func(ctx context.Context) error {
		man, err := obj.ReadGenerationManifest(ctx, batch.ArtifactGeneration)
		if err != nil {
			return err
		}
		var v cohortView
		if err := readJSON(ctx, obj, man.Files["view.json"], &v); err != nil {
			return fmt.Errorf("view.json: %w", err)
		}
		return writeBatchSummary(w, batch.Task, v)
	})
}

func writeBatchSummary(w io.Writer, task string, v cohortView) error {
	out := &csvWriter{w: w}
	row := func(parts ...[]string) error {
		for _, part := range parts {
			out.text(part...)
		}
		return out.end()
	}
	switch task {
	case "classification":
		head := []string{"run_id", "sample_id", "sample_name", "cells", "mean_confidence", "low_margin_cells"}
		for _, prefix := range []string{"count:", "share:"} {
			for _, label := range v.Classification.Labels {
				head = append(head, prefix+label)
			}
		}
		if err := row(head); err != nil {
			return err
		}
		for _, s := range v.Classification.PerSample {
			if err := row(s.lead(), []string{strconv.Itoa(s.Cells)}, texts(s.MeanConfidence, s.LowMarginCells),
				texts(s.Counts...), texts(s.Shares...)); err != nil {
				return err
			}
		}
	case "embedding":
		head := []string{"cluster", "cells", "mix_h"}
		for _, s := range v.Samples {
			head = append(head, fmt.Sprintf("cells:%d", s.RunID))
		}
		if err := row(head); err != nil {
			return err
		}
		for cluster, counts := range v.ClusterBySample {
			total, each := int64(0), make([]string, len(counts))
			for i, n := range counts {
				total, each[i] = total+n, strconv.FormatInt(n, 10)
			}
			if err := row([]string{strconv.Itoa(cluster), strconv.FormatInt(total, 10), jsonText(v.MixingEntropy, cluster)}, each); err != nil {
				return err
			}
		}
	default:
		if err := row([]string{"run_id", "sample_id", "sample_name", "cells", "scored_cells", "model_gene_r",
			"baseline_gene_r", "gain_gene_r", "model_cell_r", "baseline_cell_r", "clamps"}); err != nil {
			return err
		}
		for _, s := range v.PerSample {
			clamps := make([]string, len(s.Clamps))
			for i, c := range s.Clamps {
				clamps[i] = c.ID + ":" + c.Token
			}
			if err := row(s.lead(), []string{strconv.Itoa(s.Cells)},
				texts(s.ScoredCells, s.ModelGeneR, s.BaselineGeneR, s.GainGeneR, s.ModelCellR, s.BaselineCellR),
				[]string{strings.Join(clamps, "+")}); err != nil {
				return err
			}
		}
	}
	return out.flush()
}

// StreamBatchTableCSV writes the cells of all members, or the gene scores of a simulation, as iter_batch_table_csv()
// of batches.py. `step` is a step of a simulation, and 0 is the last one.
func StreamBatchTableCSV(
	ctx context.Context, w io.Writer, st *store.Store, obj *storage.ObjectStore, batch BatchExportInput, step int,
) error {
	return withLease(ctx, st, "batch", batch.ID, batch.ArtifactGeneration, func(ctx context.Context) error {
		man, err := obj.ReadGenerationManifest(ctx, batch.ArtifactGeneration)
		if err != nil {
			return err
		}
		var v cohortView
		if err := readJSON(ctx, obj, man.Files["view.json"], &v); err != nil {
			return fmt.Errorf("view.json: %w", err)
		}
		if step != 0 && (batch.Task != "simulation" || step < 0 || step > v.NumSteps) {
			return fmt.Errorf("%w: step must be from 1 to %d for a simulation batch", ErrBadStep, max(v.NumSteps, 1))
		}
		out := &csvWriter{w: w}
		if batch.Task == "simulation" {
			err = writeLeaderboard(ctx, obj, out, batch, step)
		} else {
			err = writeBatchCells(ctx, obj, out, batch, man.Files, v)
		}
		if err != nil {
			return err
		}
		return out.flush()
	})
}

func writeBatchCells(
	ctx context.Context, obj *storage.ObjectStore, out *csvWriter, batch BatchExportInput, files map[string]string, v cohortView,
) error {
	columns := []tableColumn{{name: "x", text: fixed(4)}, {name: "y", text: fixed(4)}}
	if batch.Task == "embedding" {
		columns = append(columns, tableColumn{name: "cluster", text: code})
		for _, name := range []string{"umap_1", "umap_2", "pca_1", "pca_2"} {
			columns = append(columns, tableColumn{name: name, text: shortest})
		}
	} else {
		columns = append(columns, tableColumn{name: "pred_class", text: label(v.Classification.Labels)},
			tableColumn{name: "confidence", text: shortest}, tableColumn{name: "margin", text: shortest})
	}
	for i := range columns {
		columns[i].key = storedColumn(files, columns[i].name)
	}
	if err := openColumns(ctx, obj, columns, v.Cells); err != nil {
		return err
	}
	idKeys := make([]string, len(v.Samples)) // each manifest is read before the first byte
	for i, sample := range v.Samples {
		member, err := batch.member(sample.RunID)
		if err != nil {
			return err
		}
		man, err := obj.ReadSampleManifest(ctx, member.SampleArtifactGeneration)
		if err != nil {
			return err
		}
		idKeys[i] = man.CellIDKey
	}
	if err := names(out, []string{"run_id", "sample_id", "sample_name", "cell_id"}, columns); err != nil {
		return err
	}
	for i, sample := range v.Samples {
		if err := writeCells(ctx, obj, out, idKeys[i], sample.lead(), columns, sample.Offset, sample.Cells); err != nil {
			return err
		}
	}
	return nil
}

// leaderRow is a gene of any member, with its scores by the position of the member.
type leaderRow struct {
	gene            Gene
	present         int
	model, baseline []json.RawMessage
	median          float64
	hasMedian       bool
	text            [4]string // the median and the range of the model, the median of the baseline, the median gain
}

// writeLeaderboard writes gene_leaderboard() of batch_derive.py for 1 step of the members.
func writeLeaderboard(
	ctx context.Context, obj *storage.ObjectStore, out *csvWriter, batch BatchExportInput, step int,
) error {
	rows, byID := []*leaderRow{}, map[string]*leaderRow{}
	for m, member := range batch.Members {
		man, err := obj.ReadGenerationManifest(ctx, member.ArtifactGeneration)
		if err != nil {
			return err
		}
		var v tableView
		if err := readJSON(ctx, obj, man.Files["view.json"], &v); err != nil {
			return fmt.Errorf("view.json of run %d: %w", member.RunID, err)
		}
		model, err := v.modelScores(step)
		if err != nil {
			return fmt.Errorf("run %d: %w", member.RunID, err)
		}
		for i, gene := range v.Genes {
			row := byID[gene.ID]
			if row == nil {
				n := len(batch.Members)
				row = &leaderRow{gene: gene, model: make([]json.RawMessage, n), baseline: make([]json.RawMessage, n)}
				rows, byID[gene.ID] = append(rows, row), row
			}
			if row.model[m] == nil {
				row.present++
			}
			row.model[m], row.baseline[m] = model[i], v.GeneR.Baseline[i]
		}
	}
	for _, row := range rows {
		if err := row.score(); err != nil {
			return err
		}
	}
	slices.SortStableFunc(rows, func(a, b *leaderRow) int { // the largest median first, and no median last
		if a.hasMedian != b.hasMedian {
			if a.hasMedian {
				return -1
			}
			return 1
		}
		return cmp.Compare(b.median, a.median)
	})
	head := []string{"gene_id", "symbol", "samples_present", "median_r_model", "iqr_r_model", "median_r_baseline", "median_gain"}
	for _, member := range batch.Members {
		head = append(head, fmt.Sprintf("r_model:%d", member.RunID))
	}
	out.text(head...)
	if err := out.end(); err != nil {
		return err
	}
	for _, row := range rows {
		symbol := ""
		if row.gene.Symbol != nil {
			symbol = *row.gene.Symbol
		}
		out.text(row.gene.ID, symbol, strconv.Itoa(row.present))
		out.text(row.text[:]...)
		out.text(texts(row.model...)...)
		if err := out.end(); err != nil {
			return err
		}
	}
	return nil
}

func (row *leaderRow) score() error {
	numbers := func(raw json.RawMessage) (value float64, ok bool, err error) {
		if len(raw) == 0 || string(raw) == "null" {
			return 0, false, nil
		}
		value, err = strconv.ParseFloat(string(raw), 64)
		return value, true, err
	}
	var model, baseline, gain []float64
	for i := range row.model {
		m, hasModel, err := numbers(row.model[i])
		b, hasBaseline, err2 := numbers(row.baseline[i])
		if err := errors.Join(err, err2); err != nil {
			return err
		}
		if hasModel {
			model = append(model, m)
		}
		if hasBaseline {
			baseline = append(baseline, b)
		}
		if hasModel && hasBaseline {
			gain = append(gain, m-b)
		}
	}
	if len(model) > 0 {
		q1, q2, q3 := quantile(model, .25), quantile(model, .5), quantile(model, .75)
		row.median, row.hasMedian = round4(q2), true
		row.text[0], row.text[1] = floatText(row.median), floatText(round4(q3-q1))
	}
	if len(baseline) > 0 {
		row.text[2] = floatText(round4(quantile(baseline, .5)))
	}
	if len(gain) > 0 {
		row.text[3] = floatText(round4(quantile(gain, .5)))
	}
	return nil
}

// quantile is numpy.percentile() with linear interpolation, which starts at the nearer of the 2 values.
func quantile(values []float64, q float64) float64 {
	sorted := slices.Sorted(slices.Values(values))
	at := q * float64(len(sorted)-1)
	low := int(at)
	a, b := sorted[low], sorted[min(low+1, len(sorted)-1)]
	t := at - float64(low)
	if t >= .5 {
		return b - (b-a)*(1-t)
	}
	return a + (b-a)*t
}

// round4 is round(value, 4) of Python: the decimal text of the exact value.
func round4(value float64) float64 {
	out, _ := strconv.ParseFloat(strconv.FormatFloat(value, 'f', 4, 64), 64)
	return out
}

// floatText is repr() of a Python float.
func floatText(value float64) string {
	if size := math.Abs(value); size != 0 && (size < 1e-4 || size >= 1e16) {
		return strconv.FormatFloat(value, 'e', -1, 64)
	}
	text := strconv.FormatFloat(value, 'f', -1, 64)
	if !strings.Contains(text, ".") {
		text += ".0"
	}
	return text
}
