package export

import (
	"path"
	"regexp"
	"strconv"
	"strings"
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
	SampleKey                string // the obs column of the sections, or ""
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
