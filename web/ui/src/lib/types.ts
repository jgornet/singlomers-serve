export interface SampleCheck {
  check: string
  level: 'error' | 'warning'
  message: string
  action?: string
}

export interface ObsSummary {
  name: string
  kind: 'number' | 'category'
  count?: number
  categories?: string[]
}

export interface VarSummary {
  name: string
  first: string[]
}

export interface SampleSummary {
  cells: number
  genes: number
  nnz: number
  coordinates: string[]
  obs: ObsSummary[]
  var: VarSummary[]
  gene_key: string | null
  preview: [number, number][]
  checks: SampleCheck[]
}

export interface XeniumConversion {
  min_counts: number
  cells_before: number
  cells: number
  features_left_out: number
}

export interface Sample {
  id: string
  name: string
  source: 'h5ad' | 'xenium'
  conversion: XeniumConversion | null
  bytes: number
  cells: number
  genes: number
  summary: SampleSummary
  created_at: string
  runs: number
}

export interface ModelInfo {
  name: string
  source: 'switchyard' | 'endpoint'
  callable: boolean
  state?: string | null
  queued?: number | null
  lastRequestAt?: string | null
}

export interface ModelsResponse {
  models: ModelInfo[]
  list_error: string | null
  spoke_error: string | null
}

export type TrainingRecipe = 'fine-tune' | 'als-finetune' | 'als-pretrain' | 'classifier-fit'

export interface AppConfig {
  body_limit: number
  max_upload_bytes: number
  max_uri_bytes: number
  max_data_bytes: number
  used_bytes: number
  uri: boolean
  training_enabled?: boolean
  training_recipes?: TrainingRecipe[]
  max_gpu_seconds_cap?: number
  preempt_mode?: 'criu' | 'graceful_sigterm'
  tasks: ('embedding' | 'simulation' | 'classification')[]
  arguments: Record<string, string>
  task_arguments: Record<string, Record<string, string>>
}

export interface DatasetInfo {
  id: string
  name: string
  s3_uri: string
  nfs_subpath: string
  slides: number | null
  bytes: number | null
  has_manifest: boolean
  ready: boolean
  created_at: string
}

export interface ClassifierInfo {
  id: string
  name: string
  source: 'trained' | 'upload'
  job_id: string | null
  base_model: string | null
  hidden_size: number | null
  classes: string[]
  s3_uri: string
  sha256: string
  created_at: string
}

export interface TrainingRequest {
  name: string
  recipe: TrainingRecipe
  base_model: string
  dataset_id?: string | null
  sample_ids: string[]
  promote_checkpoint: 'best_spearman' | 'best_loss'
  run_als_eval: boolean
  hyperparams: {
    epochs: number
    steps_per_epoch?: number | null
    batch_size: number
    grad_accum_steps: number
    learning_rate: number
    precision: 'bf16' | 'fp16' | 'fp32'
    preempt_mode: 'criu' | 'graceful_sigterm'
    max_gpu_seconds: number
    embedding_run_id?: number | null
    label_key?: string | null
    classifier_algo?: 'logreg' | 'sgd'
  }
}

export interface AlsEvalMetrics {
  reconstruction: {
    overall: { base_spearman: number; trained_spearman: number; base_loss?: number; trained_loss?: number }
    targetals?: { base_spearman: number; trained_spearman: number }
    spinal_cord?: { base_spearman: number; trained_spearman: number }
  }
  donor_probe?: {
    spot_overall?: { base_f1: number; trained_f1: number; base_auroc: number; trained_auroc: number }
    capture_area_pooled?: { base_f1: number; trained_f1: number; base_auroc: number; trained_auroc: number }
  }
}

export interface TrainingHistoryPoint {
  epoch: number
  train_loss?: number
  val_loss?: number
  val_spearman?: number
  preempted?: boolean
}

export interface TrainingJob {
  id: string
  name: string
  recipe: TrainingRecipe
  base_model: string
  dataset_id: string | null
  sample_ids: string[]
  hyperparams: Record<string, unknown>
  scavenger_name: string | null
  cedana_run_id: string | null
  state: string
  preemptions: number
  recovery_attempts: number
  gpu_seconds: number
  max_gpu_seconds: number
  s3_prefix: string | null
  model_sha256: string | null
  deployed_model: string | null
  classifier_id: string | null
  active_classifier?: boolean
  progress: {
    epoch?: number
    epochs?: number
    step?: number
    train_loss?: number
    val_loss?: number
    val_spearman?: number
    history?: TrainingHistoryPoint[]
    status?: string
  } | null
  metrics: {
    best_spearman?: number
    best_loss?: number
    model_sha256?: string
    history?: TrainingHistoryPoint[]
    als_eval?: AlsEvalMetrics
    val_accuracy?: number
    val_macro_f1?: number
    [key: string]: unknown
  } | null
  error: string | null
  created_at: string
  finished_at: string | null
}

export interface RunInput {
  coordinates_key: string
  gene_key: string
  sample_key: string | null
  normalize: boolean
}

export type RunTask = 'embedding' | 'simulation' | 'classification'

export interface RunRequest {
  sample_id: string
  model: string
  task: RunTask
  classifier_id?: string | null
  arguments: Record<string, unknown>
  input: RunInput
}

export type RunState = 'queued' | 'running' | 'waiting' | 'deriving' | 'done' | 'failed' | 'cancelled'

export interface Run {
  id: number
  sample_id: string
  sample_name?: string
  model: string
  task: RunTask
  classifier_id?: string | null
  arguments: Record<string, string>
  input: RunInput
  form: 'body' | 'uri' | null
  state: RunState
  attempts: number
  status: number | null
  error: string | null
  cells: number | null
  request_bytes: number | null
  output_bytes: number | null
  object_prefix: string | null
  wait_seconds: number
  request_seconds: number | null
  derive_seconds: number | null
  created_at: string
  finished_at: string | null
}

export interface ViewColumn {
  name: string
  label?: string
  kind: 'number' | 'category'
  dtype: 'float32' | 'uint16'
  categories?: string[]
}

export interface ViewGene {
  id: string
  symbol: string | null
}

export type ClassificationColorMode = 'pred_class' | 'confidence' | 'margin' | `prob:${number}`

export interface ClassificationCompare {
  obs: string
  cells: number
  labels: string[]
  matrix: number[][]
  accuracy: number
  macro_f1: number
  per_class: { label: string; precision: number; recall: number; f1: number; support: number }[]
}

export interface RunView {
  cells: number
  task: RunTask
  layouts: string[]
  columns: ViewColumn[]
  genes: ViewGene[]
  clusters?: { method: string; flavor: string; resolution: number; count: number }
  classification?: { labels: string[]; counts: number[]; mean_confidence: number }
  scores?: {
    cells: number
    model: { gene_r: number | null; cell_r: number | null }
    baseline: { gene_r: number | null; cell_r: number | null }
  }
  gene_r?: {
    model: (number | null)[]
    baseline: (number | null)[]
    mean?: number[]
  }
}
