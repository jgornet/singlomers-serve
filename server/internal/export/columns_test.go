package export_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

// npy writes a 1-dimensional array as numpy.save does.
func npy[T int32 | int64 | float32](descr string, values []T) []byte {
	head := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%d,), }", descr, len(values))
	head += strings.Repeat(" ", 128-10-1-len(head)) + "\n"
	out := bytes.NewBufferString("\x93NUMPY\x01\x00")
	_ = binary.Write(out, binary.LittleEndian, uint16(len(head)))
	out.WriteString(head)
	_ = binary.Write(out, binary.LittleEndian, values)
	return out.Bytes()
}

func u16(raw []byte) []uint16 {
	out := make([]uint16, len(raw)/2)
	_ = binary.Read(bytes.NewReader(raw), binary.LittleEndian, out)
	return out
}

func f32(raw []byte) []float32 {
	out := make([]float32, len(raw)/4)
	_ = binary.Read(bytes.NewReader(raw), binary.LittleEndian, out)
	return out
}

func asJSON(v any) []byte {
	raw, _ := json.Marshal(v)
	return raw
}

// The columns that the worker writes read back with the types and the category order of view.json.
func TestRunAndBatchColumns(t *testing.T) {
	ctx := context.Background()
	fake := storage.NewFakeS3("hot", "cold")
	defer fake.Close()
	obj, err := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{Bucket: "hot", Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
		Wasabi: storage.BucketConfig{Bucket: "cold", Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	put := func(key string, raw []byte) string {
		fake.Put("hot", key, raw)
		return key
	}

	// Sample s1 has 3 cells and 2 genes. Its manifest has sorted int32 codes, and a missing value is "nan".
	put("gen/s1/columns/manifest.json", asJSON(storage.SampleManifest{
		Cells: 3, Genes: 2,
		CellIDKey: put("gen/s1/columns/cell_ids.json", asJSON([]string{"c0", "c1", "c2"})),
		Obsm: map[string]storage.ObsmMeta{
			"X_umap":  {XKey: put("gen/s1/a", encodeF32([]float32{9, 9, 9})), YKey: "gen/s1/a"},
			"spatial": {XKey: put("gen/s1/b", encodeF32([]float32{1, 2, 3})), YKey: put("gen/s1/c", encodeF32([]float32{4, 5, 6}))},
		},
		Obs: map[string]storage.ColumnEntry{
			"type":  {Key: put("gen/s1/d", encodeI32([]int32{0, 2, 1})), Dtype: "category", Categories: []string{"B", "T", "nan"}},
			"old":   {Key: put("gen/s1/e", encodeF32([]float32{0, 1, 1})), Dtype: "float32"},
			"score": {Key: put("gen/s1/f", encodeF32([]float32{.5, 1, 2})), Dtype: "float32"},
		},
		CSC: storage.CSCMeta{
			DataKey: put("gen/s1/X.csc/data.npy", npy("<f4", []float32{7, 8})), DataHeaderBytes: 128, DataItemSize: 4,
			IndicesKey: put("gen/s1/X.csc/indices.npy", npy("<i4", []int32{0, 2})), IndicesHeaderBytes: 128, IndicesItemSize: 4,
			Indptr: []int64{0, 0, 2},
		},
	}))
	put("gen/s2/columns/manifest.json", asJSON(storage.SampleManifest{Cells: 2, Genes: 0}))

	columns := []map[string]any{
		{"name": "obs:type", "kind": "category", "categories": []string{"T", "B", ""}},
		{"name": "obs:old", "kind": "category", "categories": []string{"False", "True"}},
		{"name": "obs:score", "kind": "number"},
	}
	files := map[string]string{
		"view.json": put("gen/r1/view.json", asJSON(map[string]any{
			"cells": 3, "num_steps": 2, "columns": columns, "genes": []map[string]string{{"id": "G0"}, {"id": "G1"}},
		})),
		"columns/cluster.bin":                 put("gen/r1/columns/cluster.bin", []byte{1, 0, 0, 0, 2, 0}),
		"cluster.bin":                         "gen/r1/columns/cluster.bin",
		"prob_0.bin":                          put("gen/r1/columns/prob_0.bin", encodeF32([]float32{.1, .2, .3})),
		"cell_r_step_1.bin":                   put("gen/r1/columns/cell_r_step_1.bin", encodeF32([]float32{1, 0, 0})),
		"columns/sim_step_1.csc/indptr.npy":   put("gen/r1/i", npy("<i8", []int64{0, 1, 3})),
		"columns/sim_step_1.csc/indices.npy":  put("gen/r1/j", npy("<i4", []int32{1, 0, 2})),
		"columns/sim_step_1.csc/data.npy":     put("gen/r1/k", npy("<f4", []float32{5, 6, 7})),
		"columns/sim_step_2.csc/indptr.npy":   put("gen/r1/l", npy("<i8", []int64{0, 0, 1})),
		"columns/sim_step_2.csc/indices.npy":  put("gen/r1/m", npy("<i4", []int32{1})),
		"columns/sim_step_2.csc/data.npy":     put("gen/r1/n", npy("<f4", []float32{4})),
		"columns/sim_step_1.csc/unknown.json": "",
	}
	put("gen/r1/manifest.json", asJSON(storage.GenerationManifest{Kind: "run", Files: files}))
	run := export.RunExportInput{RunID: 1, Task: "simulation", ArtifactGeneration: "r1", SampleArtifactGeneration: "s1"}

	get := func(name string) []byte {
		t.Helper()
		raw, err := export.RunColumn(ctx, obj, run, name)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return raw
	}
	for name, want := range map[string][]uint16{
		"cluster":  {1, 0, 2},
		"obs:type": {1, 2, 0}, // B, nan, T in the order T, B, ""
		"obs:old":  {0, 1, 1},
	} {
		if got := u16(get(name)); !slices.Equal(got, want) {
			t.Errorf("%s = %v, want %v", name, got, want)
		}
	}
	for name, want := range map[string][]float32{
		"x": {1, 2, 3}, "y": {4, 5, 6}, "obs:score": {.5, 1, 2}, "prob:0": {.1, .2, .3}, "cell_r:step:1": {1, 0, 0},
		"gene:G0": {0, 0, 0}, "gene:G1": {7, 0, 8}, "sim:G1": {0, 4, 0}, "sim:step:1:G1": {6, 0, 7}, "sim:step:2:G0": {0, 0, 0},
	} {
		if got := f32(get(name)); !slices.Equal(got, want) {
			t.Errorf("%s = %v, want %v", name, got, want)
		}
	}
	for _, name := range []string{"nope", "obs:nope", "gene:nope", "sim:step:3:G1", "sim:step:x", "../view"} {
		if _, err := export.RunColumn(ctx, obj, run, name); !errors.Is(err, export.ErrNoColumn) {
			t.Errorf("%s got %v, want ErrNoColumn", name, err)
		}
	}
	run.CoordinatesKey = "X_umap"
	if got := f32(get("x")); got[0] != 9 {
		t.Errorf("x of X_umap = %v", got)
	}

	// A batch of the 3 cells of s1 and the 2 cells of s2, which has no obs column and no gene.
	put("gen/r2/manifest.json", asJSON(storage.GenerationManifest{Files: map[string]string{"view.json": put("gen/r2/view.json", []byte(`{"cells":2}`))}}))
	put("gen/b1/manifest.json", asJSON(storage.GenerationManifest{Kind: "batch", Files: map[string]string{
		"view.json": put("gen/b1/view.json", asJSON(map[string]any{
			"cells": 5, "columns": columns, "samples": []map[string]int{{"run_id": 1, "cells": 3}, {"run_id": 2, "cells": 2}},
		})),
		"sample.bin": put("gen/b1/columns/sample.bin", []byte{0, 0, 0, 0, 0, 0, 1, 0, 1, 0}),
	}}))
	runs := map[int64]export.RunExportInput{1: run, 2: {RunID: 2, ArtifactGeneration: "r2", SampleArtifactGeneration: "s2"}}
	batch := func(name string) []byte {
		t.Helper()
		raw, err := export.BatchColumn(ctx, obj, "b1", runs, name)
		if err != nil {
			t.Fatalf("batch %s: %v", name, err)
		}
		return raw
	}
	if got := u16(batch("obs:type")); !slices.Equal(got, []uint16{1, 2, 0, 2, 2}) {
		t.Errorf("batch obs:type = %v", got)
	}
	if got := u16(batch("sample")); !slices.Equal(got, []uint16{0, 0, 0, 1, 1}) {
		t.Errorf("batch sample = %v", got)
	}
	if got := f32(batch("gene:G1")); !slices.Equal(got[:3], []float32{7, 0, 8}) || len(got) != 5 || !math.IsNaN(float64(got[4])) {
		t.Errorf("batch gene:G1 = %v", got)
	}
	if _, err := export.BatchColumn(ctx, obj, "b1", runs, "gene:nope"); !errors.Is(err, export.ErrNoColumn) {
		t.Errorf("batch gene:nope got %v", err)
	}

	var table bytes.Buffer // the uint16 codes of cluster.bin
	if err := export.StreamRunRecordsJSONL(ctx, &table, obj, run); err != nil || !strings.Contains(table.String(), `{"cell_id":"c2","cluster":2}`) {
		t.Errorf("records: %v %s", err, table.String())
	}
}
