import { getJson, send } from './api'
import type {
  AppConfig,
  Batch,
  BatchCheckRequest,
  BatchCheckResponse,
  BatchRequest,
  ClassifierInfo,
  Run,
  RunRequest,
  Sample,
  SampleCheck,
} from './types'

export const END_STATES: readonly string[] = ['done', 'failed', 'cancelled']

export const runState = $state({
  runs: [] as Run[],
  error: '',
})

let timer: ReturnType<typeof setTimeout> | null = null

export function stopPolling(): void {
  if (timer) {
    clearTimeout(timer)
    timer = null
  }
}

export const batchState = $state({
  batches: [] as Batch[],
})

// Read the active runs and the active batches. A row that left its active list is read 1 more time, for its
// end state. The poll runs each 2 s while a run or a batch is active.
export async function refresh(all = false): Promise<void> {
  stopPolling()
  try {
    if (all) {
      const [runs, batches] = await Promise.all([getJson<Run[]>('/runs'), getJson<Batch[]>('/batches')])
      runState.runs = runs
      batchState.batches = batches
    } else {
      const [runs, batches] = await Promise.all([getJson<Run[]>('/runs?active=1'), getJson<Batch[]>('/batches?active=1')])
      runState.runs = await mergeActive(runState.runs, runs, (id) => getJson<Run>(`/runs/${id}`))
      batchState.batches = await mergeActive(batchState.batches, batches, (id) => getJson<Batch>(`/batches/${id}`))
    }
    runState.error = ''
  } catch (cause) {
    runState.error = cause instanceof Error ? cause.message : String(cause)
  }
  // The read stops when no run and no batch is active. A failed read is tried again.
  if (runState.error || hasActive()) schedule()
}

function hasActive(): boolean {
  return (
    runState.runs.some((run) => !END_STATES.includes(run.state)) ||
    batchState.batches.some((batch) => !END_STATES.includes(batch.state))
  )
}

function schedule(): void {
  if (timer) return
  timer = setTimeout(() => {
    timer = null
    void refresh()
  }, 2000)
}

// The rows of `known`, updated from the active list. New active rows go first. A row that left the active
// list is read 1 more time with `readOne`. The bound is the number of known active rows.
async function mergeActive<T extends { id: number; state: string }>(
  known: T[],
  active: T[],
  readOne: (id: number) => Promise<T>,
): Promise<T[]> {
  const ids = new Set(active.map((row) => row.id))
  const ended = known.filter((row) => !END_STATES.includes(row.state) && !ids.has(row.id))
  const last = await Promise.all(ended.map((row) => readOne(row.id)))
  const fresh = new Map([...active, ...last].map((row) => [row.id, row]))
  const knownIds = new Set(known.map((row) => row.id))
  return [...active.filter((row) => !knownIds.has(row.id)), ...known.map((row) => fresh.get(row.id) ?? row)]
}

export async function startRun(request: RunRequest): Promise<Run> {
  const run = await send<Run>('POST', '/runs', request)
  runState.runs = [run, ...runState.runs.filter((other) => other.id !== run.id)]
  schedule()
  return run
}

export async function cancelRun(runId: number): Promise<void> {
  const updated = await send<Run>('POST', `/runs/${runId}/cancel`)
  runState.runs = runState.runs.map((r) => (r.id === runId ? { ...r, ...updated } : r))
  void refresh()
}

export async function retryRun(runId: number): Promise<void> {
  const updated = await send<Run>('POST', `/runs/${runId}/retry`)
  runState.runs = runState.runs.map((r) => (r.id === runId ? { ...r, ...updated } : r))
  void refresh()
}

export async function deleteRun(runId: number): Promise<void> {
  await send('DELETE', `/runs/${runId}`)
  runState.runs = runState.runs.filter((r) => r.id !== runId)
}

export function checkBatch(request: BatchCheckRequest): Promise<BatchCheckResponse> {
  return send<BatchCheckResponse>('POST', '/batches/check', request)
}

export async function startBatch(request: BatchRequest): Promise<Batch> {
  const batch = await send<Batch>('POST', '/batches', request)
  replaceBatch(batch)
  schedule()
  return batch
}

export async function cancelBatch(batchId: number): Promise<void> {
  replaceBatch(await send<Batch>('POST', `/batches/${batchId}/cancel`))
  void refresh()
}

export async function retryBatch(batchId: number): Promise<void> {
  replaceBatch(await send<Batch>('POST', `/batches/${batchId}/retry`))
  void refresh()
}

export async function deleteBatch(batchId: number): Promise<void> {
  await send('DELETE', `/batches/${batchId}`)
  batchState.batches = batchState.batches.filter((batch) => batch.id !== batchId)
  runState.runs = runState.runs.filter((run) => run.batch_id !== batchId)
}

// A hydrated batch replaces its row and the rows of its member runs.
function replaceBatch(batch: Batch): void {
  batchState.batches = [batch, ...batchState.batches.filter((other) => other.id !== batch.id)].sort((a, b) => b.id - a.id)
  runState.runs = [...batch.runs, ...runState.runs.filter((run) => run.batch_id !== batch.id)]
}

export type RunsFilter = 'all' | 'batches' | 'single'
export type RunsRow = { kind: 'batch'; batch: Batch } | { kind: 'run'; run: Run }

// The rows of Runs.svelte: batches and runs out of a batch, newest first (open question 2).
export function runsRows(runs: Run[], batches: Batch[], filter: RunsFilter): RunsRow[] {
  const rows: RunsRow[] = []
  if (filter !== 'single') rows.push(...batches.map((batch) => ({ kind: 'batch' as const, batch })))
  if (filter !== 'batches') rows.push(...runs.filter((r) => r.batch_id == null).map((run) => ({ kind: 'run' as const, run })))
  const time = (row: RunsRow) => Date.parse(row.kind === 'batch' ? row.batch.created_at : row.run.created_at) || 0
  return rows.sort((a, b) => time(b) - time(a))
}

export type Segment = 'done' | 'active' | 'waiting' | 'failed' | 'cancelled' | 'queued'

// The parts of the progress bar of a batch: done green, running and deriving blue, waiting amber,
// failed red, cancelled light slate, queued slate.
export function batchSegments(batch: Batch): Record<Segment, number> {
  const out: Record<Segment, number> = { done: 0, active: 0, waiting: 0, failed: 0, cancelled: 0, queued: 0 }
  for (const run of batch.runs) {
    if (run.state === 'running' || run.state === 'deriving') out.active++
    else out[run.state]++
  }
  return out
}

// The actions of a batch row. Cancel is allowed during deriving (open question 27). Retry derive is the retry of a
// failed or cancelled batch whose member runs are done.
export function batchActions(batch: Batch) {
  const ended = END_STATES.includes(batch.state)
  const failed = batch.failed_runs + batch.cancelled_runs
  let retry: string | null = null
  if (ended && failed > 0) retry = `Retry failed (${failed})`
  else if ((batch.state === 'failed' || batch.state === 'cancelled') && batch.done_runs >= 1) retry = 'Retry derive'
  return {
    open: batch.state === 'done',
    exports: batch.state === 'done',
    runAgain: ended,
    retry,
    cancel: batch.state === 'queued' || batch.state === 'running' || batch.state === 'deriving',
    delete: ended,
  }
}

// The actions of a run row. A member run of a batch has Cancel but no Delete and no Run again (open question 15).
export function runActions(run: Run) {
  const member = run.batch_id != null
  return {
    cancel: run.state === 'queued' || run.state === 'running' || run.state === 'waiting' || run.state === 'deriving',
    open: run.state === 'done',
    retry: !member && (run.state === 'failed' || run.state === 'cancelled') && run.output_bytes != null,
    runAgain: !member && (run.state === 'failed' || run.state === 'cancelled'),
    delete: !member && END_STATES.includes(run.state),
  }
}

// The samples of a batch in batch order: the selection of Run again (open question 15).
export function batchSampleIds(batch: Batch): string[] {
  return [...batch.runs].sort((a, b) => (a.batch_order ?? 0) - (b.batch_order ?? 0)).map((run) => run.sample_id)
}

// Remove blocked (B): the IDs without the blocked samples. null when no sample is blocked, or when fewer than
// 2 passing samples stay (the button is then disabled).
export function removeBlocked(sampleIds: string[], check: BatchCheckResponse | null): string[] | null {
  if (!check) return null
  const blocked = new Set(check.items.filter((item) => !item.passed).map((item) => item.sample_id))
  const kept = sampleIds.filter((id) => !blocked.has(id))
  return blocked.size > 0 && kept.length >= 2 ? kept : null
}

// The keys that each item has, in the order of the first item: the options of an explicit input key.
export function commonKeys<T>(items: T[], keys: (item: T) => string[]): string[] {
  if (items.length === 0) return []
  const rest = items.slice(1).map((item) => new Set(keys(item)))
  return keys(items[0]).filter((key) => rest.every((set) => set.has(key)))
}

// The note of a classifier in the selector when its width is not the width of the model (open questions 14 and 21).
export function classifierNote(classifier: ClassifierInfo, checks: SampleCheck[]): string {
  const mismatch = checks.find((c) => c.code === 'classifier_dim_mismatch')
  const width = Number(mismatch?.metric?.model_hidden_size)
  if (!mismatch || !Number.isFinite(width) || classifier.hidden_size == null || classifier.hidden_size === width) return ''
  return ` · incompatible: dim ${classifier.hidden_size}, the model has ${width}`
}

// 1 check after `delayMs` with no new edit. The returned function cancels the timer and drops a late answer.
// The $effect of the form returns it, so each edit cancels the check of the edit before.
export function debouncedCheck<T>(
  delayMs: number,
  run: () => Promise<T>,
  onResult: (result: T | null, error: string) => void,
): () => void {
  let cancelled = false
  const timer = setTimeout(() => {
    run()
      .then((result) => {
        if (!cancelled) onResult(result, '')
      })
      .catch((cause) => {
        if (!cancelled) onResult(null, cause instanceof Error ? cause.message : String(cause))
      })
  }, delayMs)
  return () => {
    cancelled = true
    clearTimeout(timer)
  }
}

// The estimate of the request body: CSR data and indices, the row pointers, the coordinates and the gene IDs.
export function bodyEstimate(
  sample: Sample,
  config: AppConfig | null,
): { bytes: number; form: 'body' | 'uri' | 'none' } {
  const bytes = sample.summary.nnz * 8 + sample.cells * 24 + sample.genes * 24 + 65_536
  const limit = config?.body_limit ?? 256 * 2 ** 20
  if (bytes <= limit) return { bytes, form: 'body' }
  const maxUri = config?.max_uri_bytes ?? 8 * 2 ** 30
  return { bytes, form: config?.uri && bytes <= maxUri ? 'uri' : 'none' }
}

export function statusHeadline(status: number | null): string {
  switch (status) {
    case 400:
      return 'The server refused an argument or the body.'
    case 401:
      return 'Switchyard refused the key of the application.'
    case 403:
      return 'The Workload of the key does not allow this model.'
    case 404:
      return 'Switchyard has no such model or task.'
    case 413:
      return 'The request body exceeded the size limit.'
    case 422:
      return 'The pipeline refused the sample.'
    case 429:
      return 'The quota of the Workload is full.'
    case 500:
      return 'The server encountered an internal error.'
    case 502:
      return 'The upstream endpoint could not be reached.'
    case 503:
      return 'Switchyard could not queue the request.'
    case 504:
      return 'The GKE Gateway timed out at 300 s.'
    default:
      return 'The run failed.'
  }
}
