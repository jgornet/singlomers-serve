package export

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"

	"golang.org/x/sync/errgroup"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// ErrBadTruth is the answer for an obs column that cannot be the truth of a comparison.
var ErrBadTruth = errors.New("not a category column")

// maxCompareLabels is the largest side of a confusion matrix. A column of cell names has 1 label for each cell.
const maxCompareLabels = 1_000

// ClassScore has the scores of 1 label.
type ClassScore struct {
	Label     string  `json:"label"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	F1        float64 `json:"f1"`
	Support   int     `json:"support"`
}

// Comparison is confusion_report() of derive.py: the predicted classes against a truth column.
type Comparison struct {
	Obs      string       `json:"obs"`
	Cells    int          `json:"cells"`
	Labels   []string     `json:"labels"`
	Matrix   [][]int      `json:"matrix"`
	Accuracy float64      `json:"accuracy"`
	MacroF1  float64      `json:"macro_f1"`
	PerClass []ClassScore `json:"per_class"`
}

// SampleScore has the scores of 1 member of a batch.
type SampleScore struct {
	RunID      int64   `json:"run_id"`
	SampleID   string  `json:"sample_id"`
	SampleName string  `json:"sample_name"`
	Cells      int     `json:"cells"`
	Accuracy   float64 `json:"accuracy"`
	MacroF1    float64 `json:"macro_f1"`
}

// BatchComparison is compare_batch_classification_obs() of batch_derive.py. A member without the column is skipped.
type BatchComparison struct {
	Comparison
	PerSample        []SampleScore `json:"per_sample"`
	EvaluatedSamples int           `json:"evaluated_samples"`
	SkippedSamples   []string      `json:"skipped_samples"`
}

// tally counts the cells of each pair of a true and a predicted label.
type tally map[[2]string]int

func (t tally) report(obs string) (Comparison, error) {
	seen := map[string]bool{}
	for pair := range t {
		seen[pair[0]], seen[pair[1]] = true, true
	}
	out := Comparison{Obs: obs, Labels: slices.Sorted(maps.Keys(seen)), PerClass: []ClassScore{}, Matrix: [][]int{}}
	n := len(out.Labels)
	if n > maxCompareLabels {
		return out, fmt.Errorf("%w: %s has %d labels, and the limit is %d", ErrBadTruth, obs, n, maxCompareLabels)
	}
	position := make(map[string]int, n)
	for i, label := range out.Labels {
		position[label] = i
		out.Matrix = append(out.Matrix, make([]int, n))
	}
	predicted, correct := make([]int, n), 0
	for pair, cells := range t {
		truth, guess := position[pair[0]], position[pair[1]]
		out.Matrix[truth][guess] = cells
		predicted[guess] += cells
		out.Cells += cells
		if truth == guess {
			correct += cells
		}
	}
	ratio := func(a, b float64) float64 {
		if b == 0 {
			return 0
		}
		return a / b
	}
	sum, present := 0.0, 0
	for i, label := range out.Labels {
		support := 0
		for _, cells := range out.Matrix[i] {
			support += cells
		}
		hits := float64(out.Matrix[i][i])
		precision, recall := ratio(hits, float64(predicted[i])), ratio(hits, float64(support))
		f1 := ratio(2*precision*recall, precision+recall)
		if support > 0 {
			sum, present = sum+f1, present+1
		}
		out.PerClass = append(out.PerClass, ClassScore{label, round4(precision), round4(recall), round4(f1), support})
	}
	out.Accuracy, out.MacroF1 = round4(ratio(float64(correct), float64(out.Cells))), round4(ratio(sum, float64(present)))
	return out, nil
}

// compareView is the part of view.json that a comparison reads.
type compareView struct {
	Columns        []viewColumn `json:"columns"`
	Classification struct {
		Labels []string `json:"labels"`
	} `json:"classification"`
	Samples []struct {
		batchSample
		Offset int `json:"offset"`
	} `json:"samples"`
}

// readPredictions reads view.json and the class of each cell.
func readPredictions(ctx context.Context, obj *storage.ObjectStore, gen string) (v compareView, classes []byte, err error) {
	man, err := obj.ReadGenerationManifest(ctx, gen)
	if err != nil {
		return v, nil, err
	}
	if err := readJSON(ctx, obj, man.Files["view.json"], &v); err != nil {
		return v, nil, fmt.Errorf("view.json: %w", err)
	}
	key := storedColumn(man.Files, "pred_class")
	if key == "" {
		return v, nil, fmt.Errorf("pred_class: %w", storage.ErrObjectNotFound)
	}
	classes, err = obj.GetBytes(ctx, obj.GCSBucket(), key)
	return v, classes, err
}

// count compares the classes of 1 sample with its truth column. ErrNoColumn when the sample has no such column.
func (v compareView) count(
	ctx context.Context, obj *storage.ObjectStore, sampleGen, obs string, classes []byte,
) (tally, error) {
	man, err := obj.ReadSampleManifest(ctx, sampleGen)
	if err != nil {
		return nil, err
	}
	entry, ok := man.Obs[obs]
	if !ok {
		return nil, ErrNoColumn
	}
	truth := func(word uint32) (string, bool) {
		if int64(word) >= int64(len(entry.Categories)) {
			return "", false
		}
		return entry.Categories[word], true
	}
	if entry.Dtype == "float32" {
		// A bool column of an older ingest is stored as numbers, and only view.json says that it has categories.
		i := slices.IndexFunc(v.Columns, func(c viewColumn) bool { return c.Name == "obs:"+obs })
		if i < 0 || v.Columns[i].Kind != "category" {
			return nil, fmt.Errorf("%w: %s has numbers", ErrBadTruth, obs)
		}
		truth = func(word uint32) (string, bool) {
			if math.Float32frombits(word) != 0 {
				return "True", true
			}
			return "False", true
		}
	}
	codes, err := obj.GetBytes(ctx, obj.GCSBucket(), entry.Key)
	if err != nil {
		return nil, err
	}
	if len(codes) != man.Cells*4 || len(classes) != man.Cells*2 {
		return nil, fmt.Errorf("%d and %d bytes of labels for %d cells", len(codes), len(classes), man.Cells)
	}
	counts := map[[2]uint32]int{}
	for i := range man.Cells {
		counts[[2]uint32{binary.LittleEndian.Uint32(codes[i*4:]), uint32(binary.LittleEndian.Uint16(classes[i*2:]))}]++
	}
	out, labels := tally{}, v.Classification.Labels
	for pair, cells := range counts {
		name, ok := truth(pair[0])
		if !ok || int(pair[1]) >= len(labels) {
			return nil, fmt.Errorf("the codes %v have no label", pair)
		}
		out[[2]string{name, labels[pair[1]]}] += cells
	}
	return out, nil
}

// CompareRun compares the predicted classes of a run with the obs column of its sample.
func CompareRun(
	ctx context.Context, st *store.Store, obj *storage.ObjectStore, run RunExportInput, obs string,
) (out Comparison, err error) {
	err = withLease(ctx, st, "run", run.RunID, run.ArtifactGeneration, func(ctx context.Context) error {
		v, classes, err := readPredictions(ctx, obj, run.ArtifactGeneration)
		if err != nil {
			return err
		}
		counts, err := v.count(ctx, obj, run.SampleArtifactGeneration, obs, classes)
		if err != nil {
			return err
		}
		out, err = counts.report(obs)
		return err
	})
	return out, err
}

// CompareBatch compares the predicted classes of a batch with an obs column, for all cells and for each member.
func CompareBatch(
	ctx context.Context, st *store.Store, obj *storage.ObjectStore, batch BatchExportInput, obs string,
) (out BatchComparison, err error) {
	err = withLease(ctx, st, "batch", batch.ID, batch.ArtifactGeneration, func(ctx context.Context) error {
		v, classes, err := readPredictions(ctx, obj, batch.ArtifactGeneration)
		if err != nil {
			return err
		}
		counts := make([]tally, len(v.Samples)) // nil for a member without the column
		group, reading := errgroup.WithContext(ctx)
		group.SetLimit(8)
		for i, sample := range v.Samples {
			member, err := batch.member(sample.RunID)
			if err != nil {
				return err
			}
			from, to := sample.Offset*2, (sample.Offset+sample.Cells)*2
			if from < 0 || to < from || to > len(classes) {
				return fmt.Errorf("pred_class has %d bytes, and run %d needs the bytes %d to %d", len(classes), sample.RunID, from, to)
			}
			group.Go(func() error {
				var err error
				counts[i], err = v.count(reading, obj, member.SampleArtifactGeneration, obs, classes[from:to])
				if errors.Is(err, ErrNoColumn) {
					return nil
				}
				return err
			})
		}
		if err := group.Wait(); err != nil {
			return err
		}
		all := tally{}
		out.PerSample, out.SkippedSamples = []SampleScore{}, []string{}
		for i, sample := range v.Samples {
			if counts[i] == nil {
				out.SkippedSamples = append(out.SkippedSamples, sample.SampleName)
				continue
			}
			one, err := counts[i].report(obs)
			if err != nil {
				return err
			}
			out.PerSample = append(out.PerSample,
				SampleScore{sample.RunID, sample.SampleID, sample.SampleName, one.Cells, one.Accuracy, one.MacroF1})
			for pair, cells := range counts[i] {
				all[pair] += cells
			}
		}
		if len(out.PerSample) == 0 {
			return ErrNoColumn
		}
		out.EvaluatedSamples = len(out.PerSample)
		out.Comparison, err = all.report(obs)
		return err
	})
	return out, err
}
