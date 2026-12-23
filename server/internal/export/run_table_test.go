package export_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// goldenStore has the objects of web/scripts/write_export_goldens.py.
func goldenStore(t *testing.T) (*storage.ObjectStore, *storage.FakeS3) {
	t.Helper()
	fake := storage.NewFakeS3("hot", "cold")
	t.Cleanup(fake.Close)
	bucket := func(name string) storage.BucketConfig {
		return storage.BucketConfig{Bucket: name, Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true}
	}
	obj, err := storage.New(storage.Config{GCSHot: bucket("hot"), Wasabi: bucket("cold")})
	if err != nil {
		t.Fatal(err)
	}
	root := filepath.Join("testdata", "hot")
	if err := filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		raw, err := os.ReadFile(path)
		key, _ := filepath.Rel(root, path)
		fake.Put("hot", filepath.ToSlash(key), raw)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	return obj, fake
}

func expected(t *testing.T, name string) []byte {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", "expected", name))
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

// goldenRuns are the runs of rows.json.
func goldenRuns(t *testing.T) map[int64]export.RunExportInput {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", "rows.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rows struct {
		Runs []struct {
			ID       int64
			Task     string
			Input    string
			SampleID string `json:"sample_id"`
		}
	}
	if err := json.Unmarshal(raw, &rows); err != nil {
		t.Fatal(err)
	}
	out := map[int64]export.RunExportInput{}
	for _, r := range rows.Runs {
		var input struct {
			CoordinatesKey string `json:"coordinates_key"`
			SampleKey      string `json:"sample_key"`
		}
		_ = json.Unmarshal([]byte(r.Input), &input)
		out[r.ID] = export.RunExportInput{
			RunID: r.ID, Task: r.Task, ArtifactGeneration: fmt.Sprintf("run-%d", r.ID),
			SampleArtifactGeneration: r.SampleID + "-gen", CoordinatesKey: input.CoordinatesKey, SampleKey: input.SampleKey,
			State: "done",
		}
	}
	return out
}

func sameText(t *testing.T, what string, got, want []byte) {
	t.Helper()
	if bytes.Equal(got, want) {
		return
	}
	a, b := strings.Split(string(got), "\n"), strings.Split(string(want), "\n")
	for i := range max(len(a), len(b)) {
		if i >= len(a) || i >= len(b) || a[i] != b[i] {
			t.Errorf("%s: line %d of %d and %d lines\ngot:  %q\nwant: %q", what, i+1, len(a), len(b), a[min(i, len(a)-1)], b[min(i, len(b)-1)])
			return
		}
	}
}

// T7: the text of a float32 is the one of numpy.
func TestRunTableNumberText(t *testing.T) {
	var cases [][4]any
	if err := json.Unmarshal(expected(t, "float32_text.json"), &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		got := export.FloatText(uint32(c[0].(float64)))
		if got != [3]string{c[1].(string), c[2].(string), c[3].(string)} {
			t.Errorf("%v: %v", c, got)
		}
	}
}

// T7: the table of each run equals the one of _iter_table_csv().
func TestRunTableGoldens(t *testing.T) {
	obj, _ := goldenStore(t)
	table := func(run export.RunExportInput, step int) ([]byte, error) {
		var out bytes.Buffer
		err := export.StreamRunTableCSV(context.Background(), &out, nil, obj, run, step)
		return out.Bytes(), err
	}
	runs := goldenRuns(t)
	for id, run := range runs {
		got, err := table(run, 0)
		if err != nil {
			t.Errorf("run %d: %v", id, err)
			continue
		}
		sameText(t, fmt.Sprintf("run %d", id), got, expected(t, fmt.Sprintf("run_table_%d.csv", id)))
	}
	for step := range 4 {
		got, err := table(runs[4], step)
		switch {
		case step == 3:
			if !errors.Is(err, export.ErrBadStep) || len(got) != 0 {
				t.Errorf("step 3 of 2: %v with %d bytes", err, len(got))
			}
		case err != nil:
			t.Errorf("step %d: %v", step, err)
		case step > 0:
			sameText(t, fmt.Sprintf("step %d", step), got, expected(t, fmt.Sprintf("run_table_4_step_%d.csv", step)))
		}
	}
	if _, err := table(runs[10], 2); !errors.Is(err, export.ErrBadStep) {
		t.Errorf("step 2 of a run with 1 step: %v", err)
	}
	missing := runs[1]
	missing.CoordinatesKey = "other"
	if got, err := table(missing, 0); !errors.Is(err, export.ErrNoColumn) || len(got) != 0 {
		t.Errorf("an unknown coordinates key: %v with %d bytes", err, len(got))
	}
}

// bigRun has 3 blocks of cells: 150,000 cells of the clusters 0 to 6.
func bigRun(fake *storage.FakeS3) export.RunExportInput {
	const cells = 150_000
	ids, floats, codes := make([]string, cells), make([]float32, cells), make([]byte, 2*cells)
	for i := range cells {
		ids[i], floats[i], codes[2*i] = fmt.Sprintf("cell-%d", i), float32(i)/4, byte(i%7)
	}
	fake.Put("hot", "gen/big/floats", encodeF32(floats))
	fake.Put("hot", "gen/big/codes", codes)
	fake.Put("hot", "gen/big/ids", asJSON(ids))
	fake.Put("hot", "gen/big/view.json", asJSON(map[string]any{"cells": cells}))
	fake.Put("hot", "gen/big/columns/manifest.json", asJSON(storage.SampleManifest{
		Cells: cells, CellIDKey: "gen/big/ids", Obsm: map[string]storage.ObsmMeta{"p": {XKey: "gen/big/floats", YKey: "gen/big/floats"}},
	}))
	files := map[string]string{"view.json": "gen/big/view.json", "columns/cluster.bin": "gen/big/codes"}
	for _, name := range []string{"umap_1", "umap_2", "pca_1", "pca_2"} {
		files["columns/"+name+".bin"] = "gen/big/floats"
	}
	fake.Put("hot", "gen/big/manifest.json", asJSON(storage.GenerationManifest{Version: 1, Kind: "run", Files: files}))
	return export.RunExportInput{RunID: 1, Task: "embedding", ArtifactGeneration: "big", SampleArtifactGeneration: "big"}
}

// hookWriter calls `hook` with the number of bytes so far, before each write.
type hookWriter struct {
	size int
	last []byte
	hook func(size int)
}

func (w *hookWriter) Write(p []byte) (int, error) {
	w.hook(w.size)
	w.size += len(p)
	w.last = append(w.last[:0], p...)
	return len(p), nil
}

// T7: a table of many blocks has each cell. A storage fault in the stream is an error, and so is a lost reader lease.
func TestRunTableOfManyBlocks(t *testing.T) {
	obj, fake := goldenStore(t)
	run := bigRun(fake)
	lines := 0
	out := &hookWriter{hook: func(int) {}}
	counter := writerFunc(func(p []byte) (int, error) { lines += bytes.Count(p, []byte("\n")); return out.Write(p) })
	if err := export.StreamRunTableCSV(context.Background(), counter, nil, obj, run, 0); err != nil {
		t.Fatal(err)
	}
	if want := "cell-149999,37499.7500,37499.7500,3,37499.75,37499.75,37499.75,37499.75\r\n"; lines != 150_001 || !strings.HasSuffix(string(out.last), want) {
		t.Errorf("%d lines, the last is %q", lines, out.last[max(0, len(out.last)-90):])
	}

	broken := &hookWriter{hook: func(size int) {
		if size > 0 {
			fake.Put("hot", "gen/big/codes", []byte("short"))
		}
	}}
	if err := export.StreamRunTableCSV(context.Background(), broken, nil, obj, run, 0); err == nil || broken.size == 0 {
		t.Errorf("a storage fault after %d bytes gives %v", broken.size, err)
	}
	bigRun(fake)

	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	if err := st.Migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	export.SetLeaseTTL(t, 90*time.Millisecond)
	lost := &hookWriter{hook: func(size int) {
		if size == 0 {
			if _, err := pool.Exec(context.Background(), `DELETE FROM artifact_readers`); err != nil {
				t.Error(err)
			}
		}
		time.Sleep(10 * time.Millisecond)
	}}
	if err := export.StreamRunTableCSV(context.Background(), lost, st, obj, run, 0); !errors.Is(err, store.ErrLeaseLost) || lost.size == 0 {
		t.Errorf("a lost lease after %d bytes gives %v", lost.size, err)
	}
	slow := &hookWriter{hook: func(int) { time.Sleep(3 * time.Millisecond) }}
	if err := export.StreamRunTableCSV(context.Background(), slow, st, obj, run, 0); err != nil {
		t.Errorf("a slow client with a lease: %v", err)
	}
	var leases int
	_ = pool.QueryRow(context.Background(), `SELECT COUNT(*) FROM artifact_readers`).Scan(&leases)
	if leases != 0 {
		t.Errorf("%d leases stay", leases)
	}
}

type writerFunc func(p []byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) { return f(p) }
