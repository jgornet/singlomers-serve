package tools

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/server"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
)

// StartRunIn is a run request.
type StartRunIn struct {
	SampleID     string         `json:"sampleId" jsonschema:"A sample that is CP10K log1p (ready_for_inference)."`
	Model        string         `json:"model" jsonschema:"Model name from singlomers_list_models."`
	Task         string         `json:"task" jsonschema:"'embedding', 'simulation' or 'classification'."`
	ClassifierID string         `json:"classifierId,omitempty" jsonschema:"Classifier for a classification run."`
	Arguments    map[string]any `json:"arguments,omitempty" jsonschema:"Pipeline arguments, such as radius (150 for Visium, 20 for subcellular) and with_centre_cells."`
	Input        map[string]any `json:"input,omitempty" jsonschema:"coordinates_key (default spatial), gene_key (default index), sample_key, normalize."`
	DryRun       bool           `json:"dryRun,omitempty" jsonschema:"Only run the pre-flight checks: no model is woken."`
}

func startRun(ctx context.Context, d *server.Deps, in StartRunIn) (map[string]any, error) {
	input := map[string]any{"coordinates_key": "spatial", "gene_key": "index"}
	for k, v := range in.Input {
		input[k] = v
	}
	body := map[string]any{"sample_id": in.SampleID, "model": in.Model, "task": in.Task, "arguments": in.Arguments, "input": input}
	if in.Arguments == nil {
		body["arguments"] = map[string]any{}
	}
	if in.ClassifierID != "" {
		body["classifier_id"] = in.ClassifierID
	}
	path := "/api/runs"
	if in.DryRun {
		path = "/api/runs/check"
	}
	var out map[string]any
	_, err := d.Web.DoJSON(ctx, http.MethodPost, path, body, &out)
	return out, err
}

// GetRunIn polls 1 run.
type GetRunIn struct {
	RunID           int  `json:"runId" jsonschema:"Numeric run ID returned by singlomers_start_run."`
	WaitSeconds     *int `json:"waitSeconds,omitempty" jsonschema:"Hold up to 0..55 seconds (default 25) until the run reaches done, failed, or cancelled."`
	IncludeMarkdown bool `json:"includeMarkdown,omitempty" jsonschema:"Also include rendered report.md text when state is done."`
}

// GetRunOut is a run, with its digest when it is done.
type GetRunOut struct {
	Run            map[string]any `json:"run"`
	StillActive    bool           `json:"stillActive"`
	Digest         map[string]any `json:"digest,omitempty"`
	DigestError    string         `json:"digestError,omitempty"`
	ReportMarkdown string         `json:"reportMarkdown,omitempty"`
	Hint           string         `json:"hint,omitempty"`
}

func isTerminal(state any) bool {
	st, _ := state.(string)
	return st == "done" || st == "failed" || st == "cancelled"
}

func getRun(ctx context.Context, d *server.Deps, in GetRunIn) (GetRunOut, error) {
	wait := 25
	if in.WaitSeconds != nil {
		wait = *in.WaitSeconds
	}
	run, active, err := webclient.WaitUntilTerminal(ctx, wait, func(r map[string]any) bool { return isTerminal(r["state"]) },
		func(c context.Context) (map[string]any, error) {
			var row map[string]any
			_, err := d.Web.DoJSON(c, http.MethodGet, fmt.Sprintf("/api/runs/%d", in.RunID), nil, &row)
			return row, err
		})
	if err != nil {
		return GetRunOut{}, err
	}
	out := GetRunOut{Run: run, StillActive: active}
	if active {
		out.Hint = "Run is still active; call singlomers_get_run again with waitSeconds=55."
		return out, nil
	}
	if st, _ := run["state"].(string); st == "done" {
		if _, err := d.Web.DoJSON(ctx, http.MethodGet, fmt.Sprintf("/api/runs/%d/agent", in.RunID), nil, &out.Digest); err != nil {
			out.Digest = nil
			out.DigestError = err.Error()
			out.Hint = "The run is done, but its digest was not built. Call singlomers_get_run again, or read rows with singlomers_query_run_records."
		}
		if in.IncludeMarkdown {
			out.ReportMarkdown, _ = d.Web.GetText(ctx, fmt.Sprintf("/api/runs/%d/report.md", in.RunID))
		}
	}
	return out, nil
}

// ListRunsIn filters the runs.
type ListRunsIn struct {
	SampleID   string `json:"sampleId,omitempty" jsonschema:"Only the runs of this sample."`
	Task       string `json:"task,omitempty" jsonschema:"Only 'embedding', 'simulation' or 'classification' runs."`
	ActiveOnly bool   `json:"activeOnly,omitempty" jsonschema:"Only the runs that are not done, failed or cancelled."`
	Limit      *int   `json:"limit,omitempty" jsonschema:"Rows of the page: 1..100 (default 20)."`
	Offset     *int   `json:"offset,omitempty" jsonschema:"Rows to skip (default 0). The newest run is first."`
}

// ListRunsOut is 1 page of run summaries.
type ListRunsOut struct {
	Total int              `json:"total"`
	Runs  []map[string]any `json:"runs"`
}

// The fields of a run summary. The arguments, the input and the sanity report stay in singlomers_get_run.
var runSummaryKeys = []string{"id", "sample_id", "sample_name", "task", "model", "state", "error", "created_at", "finished_at"}

func listRuns(ctx context.Context, d *server.Deps, in ListRunsIn) (ListRunsOut, error) {
	q := url.Values{}
	if in.SampleID != "" {
		q.Set("sample", in.SampleID)
	}
	if in.ActiveOnly {
		q.Set("active", "1")
	}
	var rows []map[string]any
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/runs?"+q.Encode(), nil, &rows); err != nil {
		return ListRunsOut{}, err
	}
	kept := make([]map[string]any, 0, len(rows))
	for _, row := range rows {
		if in.Task == "" || row["task"] == in.Task {
			kept = append(kept, row)
		}
	}
	page, err := pageOf(kept, in.Limit, in.Offset)
	if err != nil {
		return ListRunsOut{}, err
	}
	out := ListRunsOut{Total: len(kept), Runs: make([]map[string]any, 0, len(page))}
	for _, row := range page {
		item := make(map[string]any, len(runSummaryKeys))
		for _, key := range runSummaryKeys {
			item[key] = row[key]
		}
		out.Runs = append(out.Runs, item)
	}
	return out, nil
}

// QueryRecordsIn is a query of records.jsonl. The fields are the query parameters of that route.
type QueryRecordsIn struct {
	RunID         int      `json:"runId" jsonschema:"The run."`
	Scope         string   `json:"scope,omitempty" jsonschema:"'cells' or 'genes' (default: genes for a simulation, else cells)."`
	Genes         []string `json:"genes,omitempty" jsonschema:"Gene symbols or IDs (8 or fewer with scope cells)."`
	Cluster       *int     `json:"cluster,omitempty" jsonschema:"Cells of 1 Leiden cluster; with scope genes, the fold change of each gene in it."`
	PredClass     string   `json:"predClass,omitempty" jsonschema:"Cells of 1 predicted class."`
	ObsFilter     string   `json:"obsFilter,omitempty" jsonschema:"<obs column>:<value>."`
	Section       string   `json:"section,omitempty" jsonschema:"Cells of 1 sample_key section."`
	MinConfidence *float64 `json:"minConfidence,omitempty"`
	MaxConfidence *float64 `json:"maxConfidence,omitempty"`
	MaxMargin     *float64 `json:"maxMargin,omitempty"`
	MinCellR      *float64 `json:"minCellR,omitempty"`
	MaxCellR      *float64 `json:"maxCellR,omitempty"`
	BBox          string   `json:"bbox,omitempty" jsonschema:"min_x,min_y,max_x,max_y."`
	MinMean       *float64 `json:"minMean,omitempty"`
	MinRModel     *float64 `json:"minRModel,omitempty"`
	MinDeltaR     *float64 `json:"minDeltaR,omitempty"`
	Sort          string   `json:"sort,omitempty" jsonschema:"<field>:asc|desc, such as r_model:desc or gene:<id>:desc."`
	Limit         *int     `json:"limit,omitempty" jsonschema:"Rows: 1..500 (default 50)."`
	Offset        *int     `json:"offset,omitempty"`
}

// QueryRecordsOut is 1 page of records.
type QueryRecordsOut struct {
	Meta    map[string]any   `json:"meta"`
	Records []map[string]any `json:"records"`
}

func recordQuery(in QueryRecordsIn) url.Values {
	q := url.Values{}
	set := func(k, v string) {
		if v != "" {
			q.Set(k, v)
		}
	}
	num := func(k string, v *float64) {
		if v != nil {
			q.Set(k, strconv.FormatFloat(*v, 'g', -1, 64))
		}
	}
	set("scope", in.Scope)
	set("genes", strings.Join(in.Genes, ","))
	if in.Cluster != nil {
		q.Set("cluster", strconv.Itoa(*in.Cluster))
	}
	set("pred_class", in.PredClass)
	set("obs_filter", in.ObsFilter)
	set("section", in.Section)
	num("min_confidence", in.MinConfidence)
	num("max_confidence", in.MaxConfidence)
	num("max_margin", in.MaxMargin)
	num("min_cell_r", in.MinCellR)
	num("max_cell_r", in.MaxCellR)
	set("bbox", in.BBox)
	num("min_mean", in.MinMean)
	num("min_r_model", in.MinRModel)
	num("min_delta_r", in.MinDeltaR)
	set("sort", in.Sort)
	if in.Limit != nil {
		q.Set("limit", strconv.Itoa(*in.Limit))
	}
	if in.Offset != nil {
		q.Set("offset", strconv.Itoa(*in.Offset))
	}
	return q
}

func queryRunRecords(ctx context.Context, d *server.Deps, in QueryRecordsIn) (QueryRecordsOut, error) {
	text, err := d.Web.GetText(ctx, fmt.Sprintf("/api/runs/%d/records.jsonl?%s", in.RunID, recordQuery(in).Encode()))
	if err != nil {
		return QueryRecordsOut{}, err
	}
	out := QueryRecordsOut{Records: []map[string]any{}}
	sc := bufio.NewScanner(strings.NewReader(text))
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	for sc.Scan() {
		var row map[string]any
		if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
			return out, fmt.Errorf("records.jsonl has a line that is not JSON: %w", err)
		}
		if meta, ok := row["_meta"].(map[string]any); ok && out.Meta == nil {
			out.Meta = meta
			continue
		}
		out.Records = append(out.Records, row)
	}
	return out, sc.Err()
}

// AnalyzeRunIn re-clusters an embedding or compares a classification with an obs column.
type AnalyzeRunIn struct {
	RunID      int      `json:"runId"`
	Resolution *float64 `json:"resolution,omitempty" jsonschema:"New Leiden resolution 0.1..5 of an embedding run."`
	CompareObs string   `json:"compareObs,omitempty" jsonschema:"obs column with the true labels of a classification run."`
}

func analyzeRun(ctx context.Context, d *server.Deps, in AnalyzeRunIn) (map[string]any, error) {
	var out map[string]any
	switch {
	case in.Resolution != nil && in.CompareObs == "":
		status, err := d.Web.DoJSON(ctx, http.MethodPost, fmt.Sprintf("/api/runs/%d/clusters", in.RunID), map[string]any{"resolution": *in.Resolution}, &out)
		if err != nil {
			return nil, err
		}
		if status == http.StatusAccepted {
			out, err = pollAsyncJob(ctx, d, out, 15)
			if err != nil {
				return nil, err
			}
			if _, stillJob := out["job_id"]; stillJob {
				return out, nil
			}
		}
		return map[string]any{"clusters": out, "hint": "The digest of the run now has these clusters: call singlomers_get_run."}, nil
	case in.CompareObs != "" && in.Resolution == nil:
		_, err := d.Web.DoJSON(ctx, http.MethodGet, fmt.Sprintf("/api/runs/%d/compare?obs=%s", in.RunID, url.QueryEscape(in.CompareObs)), nil, &out)
		return out, err
	}
	return nil, fmt.Errorf("give resolution or compareObs, not both")
}

// CancelRunIn cancels or deletes a run.
type CancelRunIn struct {
	RunID  int  `json:"runId"`
	Delete bool `json:"delete,omitempty" jsonschema:"Delete the run and its files instead of a cancel."`
}

func cancelRun(ctx context.Context, d *server.Deps, in CancelRunIn) (map[string]any, error) {
	if in.Delete {
		_, err := d.Web.DoJSON(ctx, http.MethodDelete, fmt.Sprintf("/api/runs/%d", in.RunID), nil, nil)
		return map[string]any{"deletedRun": in.RunID}, err
	}
	var out map[string]any
	_, err := d.Web.DoJSON(ctx, http.MethodPost, fmt.Sprintf("/api/runs/%d/cancel", in.RunID), nil, &out)
	return out, err
}
