package export_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

func encodeF32(vals []float32) []byte {
	var b bytes.Buffer
	for _, v := range vals {
		_ = binary.Write(&b, binary.LittleEndian, math.Float32bits(v))
	}
	return b.Bytes()
}

func encodeI32(vals []int32) []byte {
	var b bytes.Buffer
	for _, v := range vals {
		_ = binary.Write(&b, binary.LittleEndian, uint32(v))
	}
	return b.Bytes()
}

func TestT15ExportCSVJSONLAndReport(t *testing.T) {
	ctx := context.Background()
	fake := storage.NewFakeS3("singlomers-gke-hot", "singlomers-gke")
	defer fake.Close()

	obj, err := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{Bucket: "singlomers-gke-hot", Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
		Wasabi: storage.BucketConfig{Bucket: "singlomers-gke", Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
	})
	if err != nil {
		t.Fatal(err)
	}

	cellIDs, _ := json.Marshal([]string{"c1", "c2"})
	_ = obj.PutBytes(ctx, "singlomers-gke-hot", "gen/s1/cell_ids.json", cellIDs, "application/json")
	_ = obj.PutBytes(ctx, "singlomers-gke-hot", "gen/s1/x.bin", encodeF32([]float32{1, 2}), "application/octet-stream")
	sm, _ := json.Marshal(storage.SampleManifest{
		Version: 1, Cells: 2, Genes: 1, CellIDKey: "gen/s1/cell_ids.json",
		Obsm: map[string]storage.ObsmMeta{"spatial": {XKey: "gen/s1/x.bin", YKey: "gen/s1/x.bin"}},
	})
	_ = obj.PutBytes(ctx, "singlomers-gke-hot", "gen/s1/columns/manifest.json", sm, "application/json")

	_ = obj.PutBytes(ctx, "singlomers-gke-hot", "gen/r1/umap_1.bin", encodeF32([]float32{1.25, -0.5}), "application/octet-stream")
	_ = obj.PutBytes(ctx, "singlomers-gke-hot", "gen/r1/umap_2.bin", encodeF32([]float32{0.5, 2.0}), "application/octet-stream")
	_ = obj.PutBytes(ctx, "singlomers-gke-hot", "gen/r2/cluster.bin", encodeI32([]int32{0, 1}), "application/octet-stream")
	_ = obj.PutBytes(ctx, "singlomers-gke-hot", "gen/r2/view.json", []byte(`{"cells":2}`), "application/json")
	gm, _ := json.Marshal(storage.GenerationManifest{
		Version: 1, Kind: "run",
		Files: map[string]string{
			"umap_1.bin":  "gen/r1/umap_1.bin", // inherited from prior generation
			"umap_2.bin":  "gen/r1/umap_2.bin",
			"pca_1.bin":   "gen/r1/umap_1.bin",
			"pca_2.bin":   "gen/r1/umap_2.bin",
			"cluster.bin": "gen/r2/cluster.bin",
			"view.json":   "gen/r2/view.json",
		},
	})
	_ = obj.PutBytes(ctx, "singlomers-gke-hot", "gen/r2/manifest.json", gm, "application/json")

	in := export.RunExportInput{RunID: 42, Model: "cifm", Task: "embedding", ArtifactGeneration: "r2", SampleArtifactGeneration: "s1"}

	var csvBuf bytes.Buffer
	if err := export.StreamRunTableCSV(ctx, &csvBuf, nil, obj, in, 0); err != nil {
		t.Fatal(err)
	}
	// The codes of an older release have 4 bytes.
	wantCSV := "cell_id,x,y,cluster,umap_1,umap_2,pca_1,pca_2\r\n" +
		"c1,1.0000,1.0000,0,1.25,0.5,1.25,0.5\r\nc2,2.0000,2.0000,1,-0.5,2.0,-0.5,2.0\r\n"
	if csvBuf.String() != wantCSV {
		t.Fatalf("CSV mismatch:\ngot:\n%s\nwant:\n%s", csvBuf.String(), wantCSV)
	}

	cluster := 1
	var records bytes.Buffer
	if err := export.StreamRunRecordsJSONL(ctx, &records, nil, obj, in, export.RecordQuery{Cluster: &cluster, Limit: 50}); err != nil {
		t.Fatal(err)
	}
	if _, rows, _ := strings.Cut(records.String(), "\n"); rows != `{"index":1,"x":2,"y":2,"cluster":1,"umap_1":-0.5,"umap_2":2}`+"\n" {
		t.Fatalf("records: %s", records.String())
	}
	if err := export.WriteRunReportMD(ctx, &records, nil, obj, in); !errors.Is(err, storage.ErrObjectNotFound) {
		t.Fatalf("a run with no agent.json: %v", err)
	}
}
