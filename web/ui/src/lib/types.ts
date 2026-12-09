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

export interface AppConfig {
  body_limit: number
  max_upload_bytes: number
  max_uri_bytes: number
  max_data_bytes: number
  used_bytes: number
  uri: boolean
  tasks: ('embedding' | 'simulation')[]
  arguments: Record<string, string>
  task_arguments: Record<string, Record<string, string>>
}

export interface RunInput {
  coordinates_key: string
  gene_key: string
  sample_key: string | null
  normalize: boolean
}

export interface RunRequest {
  sample_id: string
  model: string
  task: 'embedding' | 'simulation'
  arguments: Record<string, unknown>
  input: RunInput
}

export type RunState = 'queued' | 'running' | 'waiting' | 'deriving' | 'done' | 'failed' | 'cancelled'

export interface Run {
  id: number
  sample_id: string
  sample_name?: string
  model: string
  task: 'embedding' | 'simulation'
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
  kind: 'number' | 'category'
  dtype: 'float32' | 'uint16'
  categories?: string[]
}

export interface ViewGene {
  id: string
  symbol: string | null
}

export interface RunView {
  cells: number
  task: 'embedding' | 'simulation'
  layouts: string[]
  columns: ViewColumn[]
  genes: ViewGene[]
  clusters?: { method: string; flavor: string; resolution: number; count: number }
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
