---
name: singlomers-training
description: Train, fine-tune, deploy and use singlomers models and classifiers on singlomers.com through the singlomers MCP tools. Use when the user wants a fine-tuned model, an ALS model, or a cell-type classifier, or wants to deploy one as an ft-* model.
---

# Training on singlomers.com

Training jobs run on Token Factory Scavenger GPU pods. Live inference has priority: a job can be
`preempted`, and Cedana CSX restores it from a checkpoint. `preempted` is an active state, not a fault.

## 1. Inputs

`singlomers_list_training_resources` gives the recipes, the GPU budget cap, the registered datasets and
the classifiers. `references/recipes.md` describes each recipe.

## 2. Start and wait

1. `singlomers_start_training` with `name`, `recipe`, `baseModel`, `sampleIds` or `datasetId`, and
   `hyperparams`. Call it with `dryRun` true first.
2. `singlomers_get_training` with `jobId` and `waitSeconds` 55. While `stillActive` is true, call it
   again. The answer is the training digest (`singlomers.agent_training.v1`): state, preemptions,
   12 milestones at most (the last one kept), and `eval_summary` (`als_spearman_delta`, or
   `accuracy` and `macro_f1` of a classifier).
3. Without `jobId`, `singlomers_get_training` lists the jobs (`limit`, `offset`).

## 3. A classifier

`classifier-fit` runs on CPU and reuses an embedding run: give `hyperparams` with `embedding_run_id`
and `label_key` (an obs column of labels). The embedding run must have `with_centre_cells` false in its
`arguments`. The digest of the done job has `classifier_id`: pass it as `classifierId` to
`singlomers_start_run` with `task` `classification`.

A `.skops` classifier that the user has: `singlomers_prepare_upload` with `kind` `classifier` and
`baseModel`, then the curl command or the browser page.

## 4. Deploy

`singlomers_manage_training` with `action` `deploy`, `jobId` and an `alias` makes the model
`ft-<alias>`; `undeploy` removes it. Run it with `singlomers_start_run` and `model` `ft-<alias>`.
`cancel`, `delete` and `delete_classifier` (with `classifierId`) cannot be undone: confirm with the user.

`singlomers_prepare_download` with `kind` `training` and `artifact` `model` gives the trained weights.
