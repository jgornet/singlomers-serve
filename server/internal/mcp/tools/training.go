package tools

import (
	"context"
	"fmt"
	"net/http"
	"net/url"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/server"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
)

// ResourcesOut are the inputs of a training job.
type ResourcesOut struct {
	Recipes          []any            `json:"recipes"`
	TrainingEnabled  bool             `json:"trainingEnabled"`
	MaxGPUSecondsCap any              `json:"maxGpuSecondsCap"`
	Datasets         []map[string]any `json:"datasets"`
	Classifiers      []map[string]any `json:"classifiers"`
}

func listTrainingResources(ctx context.Context, d *server.Deps, _ empty) (ResourcesOut, error) {
	var cfg map[string]any
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/config", nil, &cfg); err != nil {
		return ResourcesOut{}, err
	}
	var ds struct {
		Datasets []map[string]any `json:"datasets"`
	}
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/datasets", nil, &ds); err != nil {
		return ResourcesOut{}, err
	}
	var cl struct {
		Classifiers []map[string]any `json:"classifiers"`
	}
	if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/classifiers", nil, &cl); err != nil {
		return ResourcesOut{}, err
	}
	recipes, _ := cfg["training_recipes"].([]any)
	enabled, _ := cfg["training_enabled"].(bool)
	return ResourcesOut{Recipes: recipes, TrainingEnabled: enabled, MaxGPUSecondsCap: cfg["max_gpu_seconds_cap"], Datasets: ds.Datasets, Classifiers: cl.Classifiers}, nil
}

// StartTrainingIn is a training job.
type StartTrainingIn struct {
	Name        string         `json:"name" jsonschema:"1 to 80 characters."`
	Recipe      string         `json:"recipe" jsonschema:"'fine-tune', 'als-finetune', 'als-pretrain' or 'classifier-fit'."`
	BaseModel   string         `json:"baseModel,omitempty" jsonschema:"Base model (none for als-pretrain)."`
	SampleIDs   []string       `json:"sampleIds,omitempty"`
	DatasetID   string         `json:"datasetId,omitempty"`
	Hyperparams map[string]any `json:"hyperparams,omitempty" jsonschema:"Such as max_gpu_seconds, or embedding_run_id and label_key for classifier-fit (with_centre_cells false)."`
	DryRun      bool           `json:"dryRun,omitempty" jsonschema:"Only run the pre-flight checks."`
}

func startTraining(ctx context.Context, d *server.Deps, in StartTrainingIn) (map[string]any, error) {
	body := map[string]any{"name": in.Name, "recipe": in.Recipe, "hyperparams": in.Hyperparams}
	if in.Hyperparams == nil {
		body["hyperparams"] = map[string]any{}
	}
	if in.BaseModel != "" {
		body["base_model"] = in.BaseModel
	}
	if len(in.SampleIDs) > 0 {
		body["sample_ids"] = in.SampleIDs
	}
	if in.DatasetID != "" {
		body["dataset_id"] = in.DatasetID
	}
	path := "/api/training"
	if in.DryRun {
		path = "/api/training/check"
	}
	var out map[string]any
	_, err := d.Web.DoJSON(ctx, http.MethodPost, path, body, &out)
	return out, err
}

// GetTrainingIn polls 1 job, or lists the jobs.
type GetTrainingIn struct {
	JobID       *int `json:"jobId,omitempty" jsonschema:"The job. Omit it to list the jobs."`
	WaitSeconds *int `json:"waitSeconds,omitempty" jsonschema:"Hold up to 0..55 seconds (default 45) until the job is done, failed, or cancelled. A preempted job is active."`
	Limit       *int `json:"limit,omitempty" jsonschema:"Rows of the list: 1..100 (default 20)."`
	Offset      *int `json:"offset,omitempty"`
}

// GetTrainingOut is a training digest, or 1 page of jobs.
type GetTrainingOut struct {
	Job         map[string]any   `json:"job,omitempty"`
	StillActive bool             `json:"stillActive"`
	Total       int              `json:"total,omitempty"`
	Jobs        []map[string]any `json:"jobs,omitempty"`
	Hint        string           `json:"hint,omitempty"`
}

var jobSummaryKeys = []string{"id", "name", "recipe", "base_model", "state", "classifier_id", "deployed_model", "preemptions", "error", "created_at", "finished_at"}

func getTraining(ctx context.Context, d *server.Deps, in GetTrainingIn) (GetTrainingOut, error) {
	if in.JobID == nil {
		var raw struct {
			Jobs []map[string]any `json:"jobs"`
		}
		if _, err := d.Web.DoJSON(ctx, http.MethodGet, "/api/training", nil, &raw); err != nil {
			return GetTrainingOut{}, err
		}
		page, err := pageOf(raw.Jobs, in.Limit, in.Offset)
		if err != nil {
			return GetTrainingOut{}, err
		}
		out := GetTrainingOut{Total: len(raw.Jobs), Jobs: make([]map[string]any, 0, len(page))}
		for _, j := range page {
			item := map[string]any{}
			for _, k := range jobSummaryKeys {
				item[k] = j[k]
			}
			out.Jobs = append(out.Jobs, item)
		}
		return out, nil
	}
	wait := 45
	if in.WaitSeconds != nil {
		wait = *in.WaitSeconds
	}
	job, active, err := webclient.WaitUntilTerminal(ctx, wait, func(j map[string]any) bool { return isTerminal(j["state"]) },
		func(c context.Context) (map[string]any, error) {
			var dig map[string]any
			_, err := d.Web.DoJSON(c, http.MethodGet, fmt.Sprintf("/api/training/%d/agent", *in.JobID), nil, &dig)
			return dig, err
		})
	if err != nil {
		return GetTrainingOut{}, err
	}
	out := GetTrainingOut{Job: job, StillActive: active}
	if active {
		out.Hint = "The job is still active (a preempted job continues after a restore); call singlomers_get_training again with waitSeconds=55."
	}
	return out, nil
}

// ManageTrainingIn is an action on a job or a classifier.
type ManageTrainingIn struct {
	Action       string  `json:"action" jsonschema:"One of: 'cancel', 'delete', 'deploy', 'undeploy', or 'delete_classifier'."`
	JobID        *int    `json:"jobId,omitempty" jsonschema:"Training job ID (required except for delete_classifier)."`
	Alias        *string `json:"alias,omitempty" jsonschema:"Optional model alias for 'deploy' (slugified with ft- prefix)."`
	ClassifierID *string `json:"classifierId,omitempty" jsonschema:"Classifier ID when action is 'delete_classifier'."`
}

func manageTraining(ctx context.Context, d *server.Deps, in ManageTrainingIn) (map[string]any, error) {
	if in.Action == "delete_classifier" {
		if in.ClassifierID == nil || *in.ClassifierID == "" {
			return nil, fmt.Errorf("classifierId is required for delete_classifier")
		}
		_, err := d.Web.DoJSON(ctx, http.MethodDelete, "/api/classifiers/"+url.PathEscape(*in.ClassifierID), nil, nil)
		return map[string]any{"deletedClassifier": *in.ClassifierID}, err
	}
	if in.JobID == nil {
		return nil, fmt.Errorf("jobId is required for action %q", in.Action)
	}
	var out map[string]any
	switch in.Action {
	case "cancel":
		_, err := d.Web.DoJSON(ctx, http.MethodPost, fmt.Sprintf("/api/training/%d/cancel", *in.JobID), nil, &out)
		return out, err
	case "delete":
		_, err := d.Web.DoJSON(ctx, http.MethodDelete, fmt.Sprintf("/api/training/%d", *in.JobID), nil, nil)
		return map[string]any{"deletedJob": *in.JobID}, err
	case "deploy":
		body := map[string]any{}
		if in.Alias != nil && *in.Alias != "" {
			body["alias"] = *in.Alias
		}
		_, err := d.Web.DoJSON(ctx, http.MethodPost, fmt.Sprintf("/api/training/%d/deploy", *in.JobID), body, &out)
		return out, err
	case "undeploy":
		_, err := d.Web.DoJSON(ctx, http.MethodDelete, fmt.Sprintf("/api/training/%d/deploy", *in.JobID), nil, &out)
		return out, err
	default:
		return nil, fmt.Errorf("unknown action %q", in.Action)
	}
}
