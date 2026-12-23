package export

import (
	"archive/tar"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

type RunExportInput struct {
	RunID                    int64
	Model                    string
	Task                     string
	ArtifactGeneration       string
	SampleArtifactGeneration string
	CoordinatesKey           string // the obsm key of x and y
}

func startLeaseRenewer(ctx context.Context, st *store.Store, lease store.ReaderLease, every time.Duration) func() {
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		t := time.NewTicker(every)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-ctx.Done():
				return
			case <-t.C:
				_ = st.RenewReaderLease(ctx, lease.ID, 60*time.Second)
			}
		}
	}()
	return func() {
		close(stop)
		<-done
	}
}

func readFloat32s(ctx context.Context, obj *storage.ObjectStore, key string) ([]float32, error) {
	if key == "" {
		return nil, nil
	}
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), key)
	if err != nil {
		return nil, err
	}
	n := len(raw) / 4
	out := make([]float32, n)
	for i := range n {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4 : i*4+4]))
	}
	return out, nil
}

// readCodes reads cluster.bin. The worker writes uint16, and an older release wrote int32.
func readCodes(ctx context.Context, obj *storage.ObjectStore, key string, cells int) ([]int32, error) {
	if key == "" {
		return nil, nil
	}
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), key)
	if err != nil {
		return nil, err
	}
	out := make([]int32, cells)
	switch len(raw) {
	case cells * 2:
		for i := range out {
			out[i] = int32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	case cells * 4:
		for i := range out {
			out[i] = int32(binary.LittleEndian.Uint32(raw[i*4:]))
		}
	default:
		return nil, fmt.Errorf("%s has %d bytes for %d cells", key, len(raw), cells)
	}
	return out, nil
}

func readCellIDs(ctx context.Context, obj *storage.ObjectStore, key string) ([]string, error) {
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), key)
	if err != nil {
		return nil, err
	}
	var ids []string
	if err := json.Unmarshal(raw, &ids); err != nil {
		return nil, err
	}
	return ids, nil
}

// StreamRunTableCSV streams cell_id, umap_1, umap_2, cluster (or prediction) for a done run
// while holding and renewing an artifact_readers lease in PostgreSQL.
func StreamRunTableCSV(ctx context.Context, w io.Writer, st *store.Store, obj *storage.ObjectStore, run RunExportInput) error {
	if st != nil {
		lease, err := st.AcquireReaderLease(ctx, "run", strconv.FormatInt(run.RunID, 10), run.ArtifactGeneration, 60*time.Second)
		if err != nil {
			return err
		}
		defer func() { _ = st.ReleaseReaderLease(context.Background(), lease.ID) }()
		stopRenew := startLeaseRenewer(ctx, st, lease, 20*time.Second)
		defer stopRenew()
	}

	genMan, err := obj.ReadGenerationManifest(ctx, run.ArtifactGeneration)
	if err != nil {
		return err
	}
	sampleMan, err := obj.ReadSampleManifest(ctx, run.SampleArtifactGeneration)
	if err != nil {
		return err
	}
	cellIDs, err := readCellIDs(ctx, obj, sampleMan.CellIDKey)
	if err != nil {
		return err
	}
	u1, err := readFloat32s(ctx, obj, genMan.Files["umap_1.bin"])
	if err != nil {
		return err
	}
	u2, err := readFloat32s(ctx, obj, genMan.Files["umap_2.bin"])
	if err != nil {
		return err
	}
	clusters, err := readCodes(ctx, obj, genMan.Files["cluster.bin"], len(cellIDs))
	if err != nil {
		return err
	}

	cw := csv.NewWriter(w)
	if err := cw.Write([]string{"cell_id", "umap_1", "umap_2", "cluster"}); err != nil {
		return err
	}
	for i, cid := range cellIDs {
		var s1, s2, sc string
		if i < len(u1) {
			s1 = strconv.FormatFloat(float64(u1[i]), 'f', 6, 32)
		}
		if i < len(u2) {
			s2 = strconv.FormatFloat(float64(u2[i]), 'f', 6, 32)
		}
		if i < len(clusters) {
			sc = strconv.FormatInt(int64(clusters[i]), 10)
		}
		if err := cw.Write([]string{cid, s1, s2, sc}); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}

func StreamRunRecordsJSONL(ctx context.Context, w io.Writer, obj *storage.ObjectStore, run RunExportInput) error {
	genMan, err := obj.ReadGenerationManifest(ctx, run.ArtifactGeneration)
	if err != nil {
		return err
	}
	sampleMan, err := obj.ReadSampleManifest(ctx, run.SampleArtifactGeneration)
	if err != nil {
		return err
	}
	cellIDs, err := readCellIDs(ctx, obj, sampleMan.CellIDKey)
	if err != nil {
		return err
	}
	clusters, err := readCodes(ctx, obj, genMan.Files["cluster.bin"], len(cellIDs))
	if err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	for i, cid := range cellIDs {
		rec := map[string]any{"cell_id": cid}
		if i < len(clusters) {
			rec["cluster"] = clusters[i]
		}
		if err := enc.Encode(rec); err != nil {
			return err
		}
	}
	return nil
}

func WriteRunReportMD(ctx context.Context, w io.Writer, obj *storage.ObjectStore, run RunExportInput) error {
	genMan, err := obj.ReadGenerationManifest(ctx, run.ArtifactGeneration)
	if err != nil {
		return err
	}
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), genMan.Files["view.json"])
	if err != nil {
		return err
	}
	var view map[string]any
	if err := json.Unmarshal(raw, &view); err != nil {
		return err
	}
	_, err = fmt.Fprintf(w, "# Run #%d (%s / %s)\n\n- Cells: %v\n- Generation: `%s`\n",
		run.RunID, run.Model, run.Task, view["cells"], run.ArtifactGeneration)
	return err
}

func StreamBatchTar(ctx context.Context, w io.Writer, files map[string][]byte) error {
	tw := tar.NewWriter(w)
	for name, data := range files {
		hdr := &tar.Header{
			Name: name,
			Mode: 0o644,
			Size: int64(len(data)),
		}
		if err := tw.WriteHeader(hdr); err != nil {
			return err
		}
		if _, err := io.Copy(tw, bytes.NewReader(data)); err != nil {
			return err
		}
	}
	return tw.Close()
}
