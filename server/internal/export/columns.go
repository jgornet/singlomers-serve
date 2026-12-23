package export

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

// ErrNoColumn is the answer for a name that the run, the sample or the batch does not have.
var ErrNoColumn = errors.New("column missing")

type viewColumn struct {
	Name       string   `json:"name"`
	Kind       string   `json:"kind"`
	Categories []string `json:"categories"`
}

// view is the part of view.json that says how the bytes of a column must look.
type view struct {
	Cells    int          `json:"cells"`
	NumSteps int          `json:"num_steps"`
	Columns  []viewColumn `json:"columns"`
	Genes    []struct {
		ID string `json:"id"`
	} `json:"genes"`
	Samples []struct {
		RunID int64 `json:"run_id"`
		Cells int   `json:"cells"`
	} `json:"samples"`
}

func (v view) column(name string) (viewColumn, bool) {
	i := slices.IndexFunc(v.Columns, func(c viewColumn) bool { return c.Name == name })
	if i < 0 {
		return viewColumn{}, false
	}
	return v.Columns[i], true
}

func (v view) gene(id string) (int, error) {
	for i, g := range v.Genes {
		if g.ID == id {
			return i, nil
		}
	}
	return 0, ErrNoColumn
}

func readView(ctx context.Context, obj *storage.ObjectStore, files map[string]string) (view, error) {
	var v view
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), files["view.json"])
	if err != nil {
		return v, err
	}
	return v, json.Unmarshal(raw, &v)
}

// storedColumn finds a column that the worker wrote as 1 file. write_column() of derive.py puts "_" for ":".
func storedColumn(files map[string]string, name string) string {
	file := strings.ReplaceAll(name, ":", "_") + ".bin"
	if key := files["columns/"+file]; key != "" {
		return key
	}
	return files[file]
}

// RunColumn returns the little-endian bytes of 1 column of a run, as run_column() of derive.py does. `name` is a
// derived column, `x`, `y`, `obs:<name>`, `gene:<id>`, `sim:<id>`, `sim:step:<k>:<id>` or `cell_r:step:<k>`.
func RunColumn(ctx context.Context, obj *storage.ObjectStore, run RunExportInput, name string) ([]byte, error) {
	man, err := obj.ReadGenerationManifest(ctx, run.ArtifactGeneration)
	if err != nil {
		return nil, err
	}
	kind, rest, _ := strings.Cut(name, ":")
	switch {
	case name == "x" || name == "y":
		return coordinate(ctx, obj, run, name)
	case kind == "obs":
		v, err := readView(ctx, obj, man.Files)
		if err != nil {
			return nil, err
		}
		column, ok := v.column(name)
		if !ok {
			return nil, ErrNoColumn
		}
		return obsColumn(ctx, obj, run.SampleArtifactGeneration, rest, column)
	case kind == "gene" || kind == "sim":
		v, err := readView(ctx, obj, man.Files)
		if err != nil {
			return nil, err
		}
		values, err := geneColumn(ctx, obj, run, man.Files, v, kind, rest)
		if err != nil {
			return nil, err
		}
		return float32Bytes(values), nil
	}
	key := storedColumn(man.Files, name)
	if key == "" && name == "cell_r:step:1" { // a simulation with 1 step has no file for its step
		key = storedColumn(man.Files, "cell_r")
	}
	if key == "" {
		return nil, ErrNoColumn
	}
	return obj.GetBytes(ctx, obj.GCSBucket(), key)
}

// coordinatePair finds the obsm entry of a key. With no key it is "spatial", else the first one, as in the run form.
func coordinatePair(man storage.SampleManifest, key string) (storage.ObsmMeta, error) {
	if key == "" {
		if _, ok := man.Obsm["spatial"]; ok {
			key = "spatial"
		} else if len(man.Obsm) > 0 {
			key = slices.Min(slices.Collect(maps.Keys(man.Obsm)))
		}
	}
	pair, ok := man.Obsm[key]
	if !ok {
		return pair, ErrNoColumn
	}
	return pair, nil
}

func coordinate(ctx context.Context, obj *storage.ObjectStore, run RunExportInput, name string) ([]byte, error) {
	man, err := obj.ReadSampleManifest(ctx, run.SampleArtifactGeneration)
	if err != nil {
		return nil, err
	}
	pair, err := coordinatePair(man, run.CoordinatesKey)
	if err != nil {
		return nil, err
	}
	if name == "y" {
		return obj.GetBytes(ctx, obj.GCSBucket(), pair.YKey)
	}
	return obj.GetBytes(ctx, obj.GCSBucket(), pair.XKey)
}

// obsColumn returns a number column as float32, and a category column as uint16 codes in the order of `column`.
// The sample manifest has int32 codes in its own order, and view.json has the order that a client reads.
func obsColumn(
	ctx context.Context, obj *storage.ObjectStore, sampleGen, name string, column viewColumn,
) ([]byte, error) {
	man, err := obj.ReadSampleManifest(ctx, sampleGen)
	if err != nil {
		return nil, err
	}
	entry, ok := man.Obs[name]
	if !ok {
		return nil, ErrNoColumn
	}
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), entry.Key)
	if err != nil || column.Kind == "number" {
		return raw, err
	}
	index := make(map[string]int, len(column.Categories))
	for i, c := range column.Categories {
		index[c] = i
	}
	code := func(own string) (int, error) {
		if i, ok := index[own]; ok {
			return i, nil
		}
		if i, ok := index[""]; ok { // a missing value has the name "" in view.json, and "nan" in the manifest
			return i, nil
		}
		return 0, fmt.Errorf("the category %q of %s is not in view.json", own, name)
	}
	out := make([]byte, len(raw)/4*2)
	for i := range len(raw) / 4 {
		word := binary.LittleEndian.Uint32(raw[i*4:])
		var own string
		switch {
		case entry.Dtype == "float32" && math.Float32frombits(word) != 0: // bool columns of an older ingest
			own = "True"
		case entry.Dtype == "float32":
			own = "False"
		case int(word) < len(entry.Categories):
			own = entry.Categories[word]
		}
		c, err := code(own)
		if err != nil {
			return nil, err
		}
		binary.LittleEndian.PutUint16(out[i*2:], uint16(c))
	}
	return out, nil
}

func geneColumn(
	ctx context.Context, obj *storage.ObjectStore, run RunExportInput, files map[string]string, v view,
	kind, rest string,
) ([]float32, error) {
	if kind == "gene" {
		i, err := v.gene(rest)
		if err != nil {
			return nil, err
		}
		if files["columns/X.csc/indptr.npy"] != "" { // an older run has its own normalized copy
			return cscColumn(ctx, obj, files, "columns/X.csc", i, v.Cells)
		}
		return obj.ReadGeneColumn(ctx, run.SampleArtifactGeneration, i)
	}
	steps := max(v.NumSteps, 1)
	step := steps
	if tail, ok := strings.CutPrefix(rest, "step:"); ok {
		number, id, ok := strings.Cut(tail, ":")
		n, err := strconv.Atoi(number)
		if !ok || err != nil || n < 1 || n > steps {
			return nil, ErrNoColumn
		}
		step, rest = n, id
	}
	i, err := v.gene(rest)
	if err != nil {
		return nil, err
	}
	folder := fmt.Sprintf("columns/sim_step_%d.csc", step)
	if steps == 1 {
		folder = "columns/sim.csc"
	}
	return cscColumn(ctx, obj, files, folder, i, v.Cells)
}

// cscColumn reads 1 column of a CSC matrix that write_csc() of samples.py wrote, with range reads.
func cscColumn(
	ctx context.Context, obj *storage.ObjectStore, files map[string]string, folder string, column, cells int,
) ([]float32, error) {
	slice := func(name string, from, to int64) ([]byte, int, error) {
		key := files[folder+"/"+name]
		if key == "" {
			return nil, 0, ErrNoColumn
		}
		return obj.ReadNpySlice(ctx, key, from, to)
	}
	raw, size, err := slice("indptr.npy", int64(column), int64(column)+2)
	if err != nil {
		return nil, err
	}
	if size != 8 || len(raw) != 16 {
		return nil, fmt.Errorf("%w: indptr.npy of %s", storage.ErrInvalidNpy, folder)
	}
	from, to := int64(binary.LittleEndian.Uint64(raw)), int64(binary.LittleEndian.Uint64(raw[8:]))
	out := make([]float32, cells)
	if from == to {
		return out, nil
	}
	rows, rowSize, err := slice("indices.npy", from, to)
	if err != nil {
		return nil, err
	}
	values, valueSize, err := slice("data.npy", from, to)
	if err != nil {
		return nil, err
	}
	return storage.ScatterFloat32(out, rows, rowSize, values, valueSize)
}

// BatchColumn returns 1 column of all cells of a batch in batch order. `runs` has the member runs by their ID.
func BatchColumn(
	ctx context.Context, obj *storage.ObjectStore, gen string, runs map[int64]RunExportInput, name string,
) ([]byte, error) {
	man, err := obj.ReadGenerationManifest(ctx, gen)
	if err != nil {
		return nil, err
	}
	kind, rest, _ := strings.Cut(name, ":")
	if kind != "obs" && kind != "gene" {
		key := storedColumn(man.Files, name)
		if key == "" {
			return nil, ErrNoColumn
		}
		return obj.GetBytes(ctx, obj.GCSBucket(), key)
	}
	v, err := readView(ctx, obj, man.Files)
	if err != nil {
		return nil, err
	}
	column := viewColumn{Kind: "number"}
	if kind == "obs" {
		var ok bool
		if column, ok = v.column(name); !ok {
			return nil, ErrNoColumn
		}
	}
	out, found := make([]byte, 0, v.Cells*4), false
	for _, sample := range v.Samples {
		run, ok := runs[sample.RunID]
		var part []byte
		if ok && kind == "obs" {
			part, err = obsColumn(ctx, obj, run.SampleArtifactGeneration, rest, column)
		} else if ok {
			part, err = RunColumn(ctx, obj, run, name)
		} else {
			err = ErrNoColumn
		}
		switch {
		case err == nil:
			found = true
		case errors.Is(err, ErrNoColumn): // a slide with no such column or gene: NaN, or the category ""
			part = missing(column, sample.Cells)
		default:
			return nil, err
		}
		out = append(out, part...)
	}
	if !found {
		return nil, ErrNoColumn
	}
	return out, nil
}

func missing(column viewColumn, cells int) []byte {
	if column.Kind == "number" {
		return float32Bytes(slices.Repeat([]float32{float32(math.NaN())}, cells))
	}
	out := make([]byte, cells*2)
	code := max(slices.Index(column.Categories, ""), 0)
	for i := range cells {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(code))
	}
	return out
}

func float32Bytes(values []float32) []byte {
	out := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(value))
	}
	return out
}
