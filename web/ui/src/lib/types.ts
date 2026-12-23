// 1 finding of singlomers.data.sanity. A row stored before the sanity checks has `check` in place of `code`;
// the backend copies it into `code`.
export interface SampleCheck {
  code: string
  check?: string
  level: 'error' | 'warning' | 'info'
  message: string
  action?: string | null // 'run_qc': Preprocess & QC repairs it
  metric?: Record<string, unknown>
  sample?: string | null
}

export type ScaleState =
  | 'log1p_cp10k'
  | 'log1p_cp10k_subset'
  | 'raw_counts'
  | 'linear_normalized'
  | 'unnormalized_log1p'
  | 'wrong_log_base'
  | 'cpm_log1p'
  | 'double_log1p'
  | 'log1p_other_target'
  | 'empty'

// The scales that a run reads with no Preprocess & QC.
export const CP10K_SCALES: ScaleState[] = ['log1p_cp10k', 'log1p_cp10k_subset']

export interface SampleStats {
  mt_genes_detected?: number
  mt_genes_source?: string | null
  mt_fraction_median?: number | null
  median_1nn_dist?: number | null
  [key: string]: unknown
}

export interface PreprocessingReport {
  input_cells: number
  output_cells: number
  dropped_by_reason: Record<string, number>
  input_genes: number
  output_genes: number
  deduplicated_genes: number
  matched_genes: number | null
  detected_scale: string
  metrics_source: string
  normalization_applied: string
  coord_scale_factors: Record<string, number>
  skipped_thresholds: string[]
  stripped_gene_id_versions: number
}

export interface PreFlightCheckResponse {
  passed: boolean
  mode: string
  detected_scale: string
  checks: SampleCheck[]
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
  preview?: [number, number][] // absent in the list with compact=1
  checks: SampleCheck[]
  stats?: SampleStats
  detected_scale?: ScaleState
  raw_layers?: string[]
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
  source: 'h5ad' | 'xenium' | 'preprocessed'
  conversion: XeniumConversion | null
  bytes: number
  cells: number
  genes: number
  summary: SampleSummary
  created_at: string
  runs: number
  parent_sample_id?: string | null
  preprocessing?: { preset?: string; target_model?: string | null; report?: PreprocessingReport; parent_name?: string } | null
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
    embedding_batch_id?: number | null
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
  sanity_report?: { passed: boolean; checks: SampleCheck[] } | null
}

export interface RunInput {
  coordinates_key: string
  gene_key: string
  sample_key: string | null
  normalize?: boolean // only runs of before Preprocess & QC have it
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
  sanity_report?: { passed: boolean; checks: SampleCheck[] | null } | null
  batch_id: number | null
  batch_order: number | null
  runs_ahead: number | null
}

export type BatchState = 'queued' | 'running' | 'deriving' | 'done' | 'failed' | 'cancelled'

// The input keys of a batch. The string 'auto' asks for the auto key of each sample.
export interface InputPolicy {
  coordinates_key: string
  gene_key: string
  sample_key: string | null
}

// The body of POST /api/batches/check.
export interface BatchCheckRequest {
  sample_ids: string[]
  model: string
  task: RunTask
  classifier_id?: string | null
  arguments: Record<string, unknown>
  input_policy: InputPolicy
}

// The body of POST /api/batches.
export interface BatchRequest extends BatchCheckRequest {
  name?: string
}

export interface BatchCheckItem {
  sample_id: string
  sample_name: string
  cells: number
  genes: number
  resolved_input: RunInput | null
  form: 'body' | 'uri' | null
  estimated_bytes: number | null
  estimated_output_bytes: number | null
  clamps: string | null
  action: 'run_qc' | null
  passed: boolean
  checks: SampleCheck[]
}

export interface BatchCheckResponse {
  passed: boolean
  totals: {
    samples: number
    cells: number
    estimated_request_bytes: number
    estimated_output_bytes: number
    used_bytes: number
    max_data_bytes: number
    body_runs: number
    uri_runs: number
    blocked_samples: number
    warning_samples: number
    checks: SampleCheck[]
  }
  items: BatchCheckItem[]
}

// A hydrated batch of GET /api/batches/{id}: its counts, its member runs in batch order, and runs_ahead.
export interface Batch {
  id: number
  name: string
  model: string
  task: RunTask
  classifier_id: string | null
  arguments: Record<string, string>
  input_policy: InputPolicy
  state: BatchState
  total_runs: number
  turn: number
  error: string | null
  derive_seconds: number | null
  created_by_user_id: number | null
  created_at: string
  finished_at: string | null
  runs: Run[]
  done_runs: number
  failed_runs: number
  cancelled_runs: number
  active_runs: number
  runs_ahead: number | null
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

export interface SampleGenesResponse {
  gene_key: string
  genes: ViewGene[]
}

export interface SimulationClamp {
  id: string
  symbol: string | null
  value: number
  token: string
}

export interface SimulationScores {
  cells: number
  model: { gene_r: number | null; cell_r: number | null }
  baseline: { gene_r: number | null; cell_r: number | null }
}

export interface SimulationStepView {
  step: number
  scores: SimulationScores
  gene_r: {
    model: (number | null)[]
  }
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
  num_steps?: number
  steps?: SimulationStepView[]
  clamps?: SimulationClamp[]
  scores?: SimulationScores
  gene_r?: {
    model: (number | null)[]
    baseline: (number | null)[]
    mean?: number[]
  }
}

// 1 slide of a batch view: its run, its cells in batch order from `offset`, and its tile [row, col].
export interface BatchSample {
  run_id: number
  sample_id: string
  sample_name: string
  cells: number
  offset: number
  tile: [number, number]
}

export interface BatchViewGene extends ViewGene {
  samples_present: number
}

// The keys of GET /api/batches/{id}/view that each task has.
export interface BatchViewBase {
  task: RunTask
  cells: number
  num_samples: number
  samples: BatchSample[]
  tile_pitch: number
  layouts?: string[]
  genes: BatchViewGene[]
  columns: ViewColumn[]
}

export interface BatchEmbeddingView extends BatchViewBase {
  layouts: string[]
  clusters: { method: string; flavor: string; resolution: number; count: number }
  cluster_by_sample: number[][] // K clusters x M samples
  mixing_entropy: number[] // K values in [0, 1]
  subsampled_from?: number
  landmarks?: number
}

export interface BatchShareRow {
  run_id: number
  sample_id: string
  sample_name: string
  cells: number
  offset: number
  counts: number[]
  shares: number[]
  mean_confidence: number
  low_margin_cells: number
}

export interface BatchClassificationView extends BatchViewBase {
  layouts: string[]
  classification: { labels: string[]; per_sample: BatchShareRow[] }
  obs_candidates: { name: string; samples_with_column: number }[]
}

export interface BatchSimulationSample {
  run_id: number
  sample_id: string
  sample_name: string
  cells: number
  scored_cells: number
  model_gene_r: number | null
  baseline_gene_r: number | null
  gain_gene_r: number | null
  model_cell_r: number | null
  baseline_cell_r: number | null
  clamps: SimulationClamp[]
}

// 1 gene of the leaderboard. A gene of 1 slide has no IQR, so each score can be null. view.json keys the
// per-sample values by run ID; leaderboardFromCsv() gives them as a list in the order of the run IDs.
export interface BatchGeneRow {
  id: string
  symbol: string | null
  samples_present: number
  median_model_r: number | null
  iqr_model_r: number | null
  median_baseline_r: number | null
  median_gain: number | null
  per_sample_model_r: (number | null)[] | Record<string, number | null>
  per_sample_baseline_r: (number | null)[] | Record<string, number | null>
}

export interface BatchSimulationView extends BatchViewBase {
  num_steps: number
  per_sample: BatchSimulationSample[]
  clamps: { run_id: number; clamps: SimulationClamp[] }[]
  summary: {
    median_model_gene_r: number | null
    median_baseline_gene_r: number | null
    median_gain_gene_r: number | null
    median_model_cell_r: number | null
    total_scored_cells: number
  }
  gene_leaderboard: BatchGeneRow[]
}

// The pooled and per-sample comparison of GET /api/batches/{id}/compare.
export interface BatchCompare extends ClassificationCompare {
  per_sample: { run_id: number; sample_id: string; sample_name: string; cells: number; accuracy: number; macro_f1: number }[]
  evaluated_samples: number
  skipped_samples: string[]
}

export type AuthProvider = 'google' | 'github'

export interface AuthUser {
  id: number
  provider: AuthProvider
  login: string
  email: string | null
  name: string
  avatar_url: string | null
  is_admin: boolean
}

export interface AuthMeResponse {
  auth_enabled: boolean
  authenticated: boolean
  providers: AuthProvider[]
  user: AuthUser | null
  error: string | null
}

export interface AdminUser {
  id: number
  provider: AuthProvider
  subject: string
  login: string
  email: string | null
  name: string
  avatar_url: string | null
  is_admin: boolean
  revoked: boolean
  revoked_reason: string | null
  revoked_at: string | null
  created_at: string
  last_seen_at: string
  samples_count: number
  runs_count: number
  batches_count: number
  training_jobs_count: number
  active_sessions: number
  last_action: string | null
}
