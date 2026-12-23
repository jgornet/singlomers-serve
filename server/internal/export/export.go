package export

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"path"
	"regexp"
	"strconv"
	"strings"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

type RunExportInput struct {
	RunID                    int64
	State                    string
	SampleName               string
	Model                    string
	Task                     string
	ArtifactGeneration       string
	SampleArtifactGeneration string
	CoordinatesKey           string // the obsm key of x and y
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

var unsafeName = regexp.MustCompile(`[^A-Za-z0-9._-]`)

// DownloadName is download_name() of batches.py: only letters, digits, `.`, `-` and `_` of a name stay.
func DownloadName(name, task string, id int64, suffix string) string {
	stem := path.Base(name)
	if dot := strings.LastIndexByte(stem, '.'); dot > 0 && dot < len(stem)-1 {
		stem = stem[:dot]
	}
	stem = unsafeName.ReplaceAllString(stem, "_")
	if name == "" {
		stem = "sample"
	}
	return stem[:min(len(stem), 80)] + "-" + task + "-" + strconv.FormatInt(id, 10) + "." + suffix
}
