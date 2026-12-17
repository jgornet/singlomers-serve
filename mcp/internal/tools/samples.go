// Package tools has the 18 MCP tools of singlomers-mcp (designs/agent-mcp.org, Design, The 18 typed Go MCP
// tools). Each tool calls singlomers-web on loopback as the user of the bearer token.
package tools

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/jgornet/singlomers-serve/mcp/internal/server"
	"github.com/jgornet/singlomers-serve/mcp/internal/transfer"
	"github.com/jgornet/singlomers-serve/mcp/internal/webclient"
)

// shellQuote makes 1 word of a POSIX shell from a string that a user or a dataset gave.
func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// pageOf gives the rows of 1 page. The limit is 1..100 (default 20), and the offset is 0 or more.
func pageOf[T any](items []T, limit, offset *int) ([]T, error) {
	n, off := 20, 0
	if limit != nil {
		n = *limit
	}
	if offset != nil {
		off = *offset
	}
	if n < 1 || n > 100 || off < 0 {
		return nil, fmt.Errorf("limit is 1..100 and offset is 0 or more")
	}
	if off >= len(items) {
		return []T{}, nil
	}
	return items[off:min(off+n, len(items))], nil
}

// Page is the page input of a list tool.
type Page struct {
	Limit  *int `json:"limit,omitempty" jsonschema:"Rows of the page: 1..100 (default 20)."`
	Offset *int `json:"offset,omitempty" jsonschema:"Rows to skip (default 0)."`
}

type empty struct{}

// StatusOut is the state of singlomers.com for the user.
type StatusOut struct {
	Config         map[string]any   `json:"config"`
	Models         []map[string]any `json:"models"`
	ActiveRuns     int              `json:"activeRuns"`
	ActiveTraining int              `json:"activeTraining"`
}

func status(ctx context.Context, d *server.Deps, _ empty) (StatusOut, error) {
	var out StatusOut
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/config", nil, &out.Config); err != nil {
		return out, err
	}
	models, err := listModels(ctx, d, empty{})
	if err != nil {
		return out, err
	}
	out.Models = models.Models
	var active []map[string]any
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/runs?active=1", nil, &active); err != nil {
		return out, err
	}
	out.ActiveRuns = len(active)
	var jobs struct {
		Jobs []map[string]any `json:"jobs"`
	}
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/training", nil, &jobs); err != nil {
		return out, err
	}
	for _, j := range jobs.Jobs {
		if st, _ := j["state"].(string); st != "done" && st != "failed" && st != "cancelled" {
			out.ActiveTraining++
		}
	}
	return out, nil
}

// ModelsOut lists the models of the Token Factory.
type ModelsOut struct {
	Models    []map[string]any `json:"models"`
	ListError string           `json:"listError,omitempty"`
}

func listModels(ctx context.Context, d *server.Deps, _ empty) (ModelsOut, error) {
	var raw struct {
		Models    []map[string]any `json:"models"`
		ListError *string          `json:"list_error"`
	}
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/models", nil, &raw); err != nil {
		return ModelsOut{}, err
	}
	out := ModelsOut{Models: raw.Models}
	for _, m := range out.Models {
		kind := "base"
		if name, _ := m["name"].(string); strings.HasPrefix(name, "ft-") {
			kind = "fine-tuned"
		}
		m["kind"] = kind
	}
	if raw.ListError != nil {
		out.ListError = *raw.ListError
	}
	return out, nil
}

// SamplesOut is 1 page of samples without their scatter preview.
type SamplesOut struct {
	Total   int              `json:"total"`
	Samples []map[string]any `json:"samples"`
}

func listSamples(ctx context.Context, d *server.Deps, in Page) (SamplesOut, error) {
	var rows []map[string]any
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/samples?compact=1", nil, &rows); err != nil {
		return SamplesOut{}, err
	}
	page, err := pageOf(rows, in.Limit, in.Offset)
	if err != nil {
		return SamplesOut{}, err
	}
	return SamplesOut{Total: len(rows), Samples: page}, nil
}

// GetSampleIn names a sample, or the upload ticket that made it.
type GetSampleIn struct {
	SampleID string `json:"sampleId,omitempty" jsonschema:"The sample ID."`
	TicketID string `json:"ticketId,omitempty" jsonschema:"The ticketId of singlomers_prepare_upload: the sample that its upload made."`
}

// GetSampleOut is 1 sample.
type GetSampleOut struct {
	Sample map[string]any `json:"sample"`
	Hint   string         `json:"hint,omitempty"`
}

func getSample(ctx context.Context, d *server.Deps, in GetSampleIn) (GetSampleOut, error) {
	id := in.SampleID
	if in.TicketID != "" {
		user, _ := webclient.UserFrom(ctx)
		tk, result, err := d.Tickets.Store.TicketByID(ctx, in.TicketID, user)
		if err != nil {
			return GetSampleOut{}, fmt.Errorf("no ticket %q of this user", in.TicketID)
		}
		if tk.TargetKind != "sample" {
			return GetSampleOut{}, fmt.Errorf("ticket %q is not the upload of a sample", in.TicketID)
		}
		if result == "" {
			return GetSampleOut{}, fmt.Errorf("the upload of ticket %q has not finished; it expires at %s", in.TicketID, tk.ExpiresAt.UTC().Format(time.RFC3339))
		}
		id = result
	}
	if id == "" {
		return GetSampleOut{}, fmt.Errorf("give sampleId or ticketId")
	}
	var out GetSampleOut
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/samples/"+url.PathEscape(id)+"?compact=1", nil, &out.Sample); err != nil {
		return out, err
	}
	if need, _ := out.Sample["needs_preprocess"].(bool); need {
		out.Hint = "The sample is not CP10K log1p. Run singlomers_preprocess_sample, then use the derived sample."
	}
	return out, nil
}

// PrepareUploadIn describes 1 upload.
type PrepareUploadIn struct {
	Kind      string  `json:"kind" jsonschema:"Upload target: 'sample' (.h5ad or Xenium archive) or 'classifier' (.skops)."`
	Filename  string  `json:"filename" jsonschema:"Local file name used to determine format (.h5ad, .zip, .tar, .tar.gz, .tgz, or .skops)."`
	Name      *string `json:"name,omitempty" jsonschema:"Display name on singlomers.com. Defaults to filename."`
	MinCounts *int    `json:"minCounts,omitempty" jsonschema:"Minimum transcript counts for Xenium archive conversion (default 20)."`
	BaseModel *string `json:"baseModel,omitempty" jsonschema:"Optional base model name when kind is 'classifier'."`
}

// PrepareUploadOut is a single-use upload URL.
type PrepareUploadOut struct {
	TicketID         string `json:"ticketId"`
	Format           string `json:"format"`
	UploadURL        string `json:"uploadUrl"`
	BrowserUploadURL string `json:"browserUploadUrl"`
	ExpiresAt        string `json:"expiresAt"`
	MaxBytes         int64  `json:"maxBytes"`
	CurlCommand      string `json:"curlCommand"`
	Hint             string `json:"hint"`
}

func prepareUpload(ctx context.Context, d *server.Deps, in PrepareUploadIn) (PrepareUploadOut, error) {
	spec, err := transfer.BuildUploadSpec(in.Kind, in.Filename, in.Name, in.MinCounts, in.BaseModel)
	if err != nil {
		return PrepareUploadOut{}, err
	}
	user, _ := webclient.UserFrom(ctx)
	view, err := d.Tickets.Create(ctx, user, spec, transfer.UploadTTL)
	if err != nil {
		return PrepareUploadOut{}, err
	}
	return PrepareUploadOut{
		TicketID: view.ID, Format: spec.Format, UploadURL: view.URL, BrowserUploadURL: view.URL,
		ExpiresAt: view.ExpiresAt.UTC().Format(time.RFC3339), MaxBytes: spec.MaxBytes,
		CurlCommand: fmt.Sprintf("curl --fail-with-body -sS --upload-file %s %s", shellQuote(in.Filename), shellQuote(view.URL)),
		Hint: "Run curlCommand where the file is, or open browserUploadUrl in a browser. The URL takes 1 file. " +
			"If the upload stops before singlomers.com answers, send the file again to the same URL. " +
			"Then call singlomers_get_sample with ticketId.",
	}, nil
}

// PrepareDownloadIn names 1 artifact.
type PrepareDownloadIn struct {
	Kind     string `json:"kind" jsonschema:"'run', 'sample' or 'training'."`
	ID       string `json:"id" jsonschema:"The run ID, sample ID or training job ID."`
	Artifact string `json:"artifact" jsonschema:"run: output, annotated_h5ad, table_csv, view, agent_json, report_md. sample: file. training: model."`
	Filename string `json:"filename,omitempty" jsonschema:"Local file for curl -o (default: the name that singlomers.com gives)."`
}

// PrepareDownloadOut is a single-use download URL.
type PrepareDownloadOut struct {
	DownloadURL string `json:"downloadUrl"`
	ExpiresAt   string `json:"expiresAt"`
	CurlCommand string `json:"curlCommand"`
}

func prepareDownload(ctx context.Context, d *server.Deps, in PrepareDownloadIn) (PrepareDownloadOut, error) {
	spec, err := transfer.BuildDownloadSpec(in.Kind, in.ID, in.Artifact)
	if err != nil {
		return PrepareDownloadOut{}, err
	}
	user, _ := webclient.UserFrom(ctx)
	view, err := d.Tickets.Create(ctx, user, spec, transfer.DownloadTTL)
	if err != nil {
		return PrepareDownloadOut{}, err
	}
	out := "-OJ"
	if in.Filename != "" {
		out = "-o " + shellQuote(in.Filename)
	}
	return PrepareDownloadOut{
		DownloadURL: view.URL, ExpiresAt: view.ExpiresAt.UTC().Format(time.RFC3339),
		CurlCommand: fmt.Sprintf("curl --fail-with-body -sS %s %s", out, shellQuote(view.URL)),
	}, nil
}

// PreprocessIn is a Preprocess & QC request.
type PreprocessIn struct {
	SampleID       string         `json:"sampleId" jsonschema:"The raw sample."`
	DryRun         bool           `json:"dryRun,omitempty" jsonschema:"Only report what Preprocess & QC would do."`
	TargetModel    string         `json:"targetModel,omitempty" jsonschema:"Model whose gene vocabulary the derived sample keeps."`
	Preset         string         `json:"preset,omitempty" jsonschema:"QC preset: 'visium', 'xenium', 'minimal' or 'custom' (the default)."`
	CoordinatesKey string         `json:"coordinatesKey,omitempty" jsonschema:"obsm key of the coordinates (default spatial)."`
	SampleKey      string         `json:"sampleKey,omitempty" jsonschema:"obs column of the sections, if any."`
	GeneKey        string         `json:"geneKey,omitempty" jsonschema:"var column of the gene IDs, if not the index."`
	QC             map[string]any `json:"qc,omitempty" jsonschema:"QC overrides."`
	Normalization  map[string]any `json:"normalization,omitempty" jsonschema:"Normalization overrides."`
}

func preprocessSample(ctx context.Context, d *server.Deps, in PreprocessIn) (map[string]any, error) {
	body := map[string]any{"dry_run": in.DryRun}
	for k, v := range map[string]string{"target_model": in.TargetModel, "preset": in.Preset, "coordinates_key": in.CoordinatesKey, "sample_key": in.SampleKey, "gene_key": in.GeneKey} {
		if v != "" {
			body[k] = v
		}
	}
	if in.QC != nil {
		body["qc"] = in.QC
	}
	if in.Normalization != nil {
		body["normalization"] = in.Normalization
	}
	var out map[string]any
	_, err := d.Web.DoJSON(ctx, http.MethodPost, "/api/samples/"+url.PathEscape(in.SampleID)+"/preprocess", body, &out)
	if s, ok := out["sample"].(map[string]any); ok {
		if summary, ok := s["summary"].(map[string]any); ok {
			delete(summary, "preview")
		}
	}
	return out, err
}

// IDIn names a sample.
type IDIn struct {
	SampleID string `json:"sampleId" jsonschema:"The sample ID."`
}

// Deleted is the answer of a delete.
type Deleted struct {
	Deleted string `json:"deleted"`
}

func deleteSample(ctx context.Context, d *server.Deps, in IDIn) (Deleted, error) {
	_, err := d.Web.DoJSON(ctx, http.MethodDelete, "/api/samples/"+url.PathEscape(in.SampleID), nil, nil)
	return Deleted{Deleted: in.SampleID}, err
}
