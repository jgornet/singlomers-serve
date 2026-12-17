# Training recipes

| Recipe         | Base model | Input                              | Result                          |
|----------------|------------|------------------------------------|---------------------------------|
| fine-tune      | required   | `sampleIds` or `datasetId`         | a fine-tuned model to deploy    |
| als-finetune   | required   | `sampleIds` or `datasetId`         | an ALS model, ALS evaluation    |
| als-pretrain   | none       | `datasetId`                        | an ALS model from the start     |
| classifier-fit | required   | `hyperparams.embedding_run_id`     | a classifier (`classifier_id`)  |

- `hyperparams.max_gpu_seconds` is the GPU budget of a job, at most the cap of
  `singlomers_list_training_resources`.
- `als-*` jobs run an ALS evaluation at the end: `eval_summary.als_spearman_delta` is the gain in
  Spearman correlation over the base model.
- A GPU job waits for a node: a pool with 0 nodes takes about 509 s to grow.
