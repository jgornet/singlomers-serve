package tools

import "github.com/jgornet/singlomers-serve/server/internal/mcp/server"

// All returns the 19 tools: 11 that read and 8 that write (designs/web-runtime.org, open question 31).
func All() []server.Entry {
	return []server.Entry{
		server.Tool(server.Entry{Name: "singlomers_status", Title: "Status",
			Description: "The limits and features of singlomers.com, the models with their state, and the counts of active runs and training jobs."}, status),
		server.Tool(server.Entry{Name: "singlomers_list_models", Title: "List models",
			Description: "The models of the Token Factory with their state (a cold GPU model can take 509 s to wake) and kind: base or fine-tuned (ft-*)."}, listModels),
		server.Tool(server.Entry{Name: "singlomers_list_samples", Title: "List samples",
			Description: "1 page of the samples, newest first, without their scatter preview. ready_for_inference and needs_preprocess say what to do next."}, listSamples),
		server.Tool(server.Entry{Name: "singlomers_get_sample", Title: "Get sample",
			Description: "1 sample by sampleId, or the sample that the upload of a ticketId made."}, getSample),
		server.Tool(server.Entry{Name: "singlomers_get_job", Title: "Get job",
			Description: "Poll an asynchronous CPU job returned by upload, preprocess, recluster, or annotated export."}, getJob),
		server.Tool(server.Entry{Name: "singlomers_list_runs", Title: "List runs",
			Description: "1 page of run summaries, newest first. singlomers_get_run gives the arguments and the digest of 1 run."}, listRuns),
		server.Tool(server.Entry{Name: "singlomers_get_run", Title: "Get run",
			Description: "1 run. It holds up to waitSeconds (0..55) until the run ends. A done run has its agent digest (singlomers.agent_run.v1, 16 KiB or less) or digestError."}, getRun),
		server.Tool(server.Entry{Name: "singlomers_query_run_records", Title: "Query run records",
			Description: "Filtered, sorted rows of cells or genes of a done run (1..500 rows), for a question that the digest does not answer."}, queryRunRecords),
		server.Tool(server.Entry{Name: "singlomers_list_training_resources", Title: "List training resources",
			Description: "The training recipes, the GPU budget cap, the registered datasets and the classifiers."}, listTrainingResources),
		server.Tool(server.Entry{Name: "singlomers_get_training", Title: "Get training",
			Description: "1 training job as its digest (singlomers.agent_training.v1), held up to waitSeconds (0..55); or 1 page of jobs when jobId is omitted. preempted is an active state."}, getTraining),
		server.Tool(server.Entry{Name: "singlomers_prepare_download", Title: "Prepare download",
			Description: "A single-use URL and a curl command for 1 artifact of a run, sample or training job. It expires in 15 minutes. The file never goes through this tool."}, prepareDownload),

		server.Tool(server.Entry{Name: "singlomers_prepare_upload", Title: "Prepare upload", Writes: true,
			Description: "A single-use URL for 1 file: a curl command, and a browser page for a client with no shell. It expires in 30 minutes. Then call singlomers_get_sample with ticketId."}, prepareUpload),
		server.Tool(server.Entry{Name: "singlomers_preprocess_sample", Title: "Preprocess & QC", Writes: true,
			Description: "Preprocess & QC of a raw sample: dryRun gives the report; a run stores a derived CP10K log1p sample (1 hop from the raw sample)."}, preprocessSample),
		server.Tool(server.Entry{Name: "singlomers_delete_sample", Title: "Delete sample", Writes: true, Destructive: true, Idempotent: true,
			Description: "Delete a sample and its files."}, deleteSample),
		server.Tool(server.Entry{Name: "singlomers_start_run", Title: "Start run", Writes: true,
			Description: "Queue an embedding, simulation or classification run, or only check it with dryRun. Poll with singlomers_get_run."}, startRun),
		server.Tool(server.Entry{Name: "singlomers_analyze_run", Title: "Analyze run", Writes: true,
			Description: "Re-cluster an embedding run at a new Leiden resolution, or compare a classification run with an obs column of true labels."}, analyzeRun),
		server.Tool(server.Entry{Name: "singlomers_cancel_run", Title: "Cancel run", Writes: true, Destructive: true,
			Description: "Cancel an active run, or delete a run and its files."}, cancelRun),
		server.Tool(server.Entry{Name: "singlomers_start_training", Title: "Start training", Writes: true,
			Description: "Start a training job on a Scavenger GPU pod, or only check it with dryRun. Poll with singlomers_get_training."}, startTraining),
		server.Tool(server.Entry{Name: "singlomers_manage_training", Title: "Manage training", Writes: true, Destructive: true,
			Description: "cancel or delete a job, deploy its model as ft-<alias> or undeploy it, or delete a classifier."}, manageTraining),
	}
}
