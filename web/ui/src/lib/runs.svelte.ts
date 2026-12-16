import { getJson, send } from './api'
import type { AppConfig, Run, RunRequest, Sample } from './types'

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

// Read the active runs. A run that left the active list is read 1 more time, for its end state.
export async function refresh(all = false): Promise<void> {
  stopPolling()
  try {
    if (all) {
      runState.runs = await getJson<Run[]>('/runs')
    } else {
      const active = await getJson<Run[]>('/runs?active=1')
      const ids = new Set(active.map((run) => run.id))
      const ended = runState.runs.filter((run) => !END_STATES.includes(run.state) && !ids.has(run.id))
      const last = await Promise.all(ended.map((run) => getJson<Run>(`/runs/${run.id}`)))
      const fresh = new Map([...active, ...last].map((run) => [run.id, run]))
      const known = new Set(runState.runs.map((run) => run.id))
      runState.runs = [
        ...active.filter((run) => !known.has(run.id)),
        ...runState.runs.map((run) => fresh.get(run.id) ?? run),
      ]
    }
    runState.error = ''
  } catch (cause) {
    runState.error = cause instanceof Error ? cause.message : String(cause)
  }
  // The read stops when no run is active. A failed read is tried again, because a run can still be active.
  if (runState.error || runState.runs.some((run) => !END_STATES.includes(run.state))) {
    timer = setTimeout(() => {
      void refresh()
    }, 2000)
  }
}

export async function startRun(request: RunRequest): Promise<Run> {
  const run = await send<Run>('POST', '/runs', request)
  runState.runs = [run, ...runState.runs.filter((other) => other.id !== run.id)]
  if (!timer) {
    timer = setTimeout(() => {
      void refresh()
    }, 2000)
  }
  return run
}

export async function cancelRun(runId: number): Promise<void> {
  const updated = await send<Run>('POST', `/runs/${runId}/cancel`)
  runState.runs = runState.runs.map((r) => (r.id === runId ? { ...r, ...updated } : r))
  void refresh()
}

export async function deleteRun(runId: number): Promise<void> {
  await send('DELETE', `/runs/${runId}`)
  runState.runs = runState.runs.filter((r) => r.id !== runId)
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
