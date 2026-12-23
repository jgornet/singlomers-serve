import { leaderboardFromCsv } from './cohort'
import type { BatchCompare, BatchGeneRow, ClassificationCompare, ClassifierInfo, Sample } from './types'

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message)
  }
}

let unauthorizedHandler: (() => void) | null = null

export function setUnauthorizedHandler(fn: (() => void) | null): void {
  unauthorizedHandler = fn
}

async function checked(response: Response): Promise<Response> {
  if (response.ok) return response
  let message = `${response.status} ${response.statusText}`
  try {
    message = (await response.json()).error ?? message
  } catch {
    /* the answer is not JSON */
  }
  if (response.status === 401) {
    unauthorizedHandler?.()
  }
  throw new ApiError(response.status, message)
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  return (await checked(await (signal ? fetch(`/api${path}`, { signal }) : fetch(`/api${path}`)))).json()
}

// The rows of a list route that answers {"<key>": [...]}, or a bare array from a server of an older release.
export function rowsOf<T>(answer: unknown, key: string): T[] {
  if (Array.isArray(answer)) return answer as T[]
  const rows = (answer as Record<string, unknown> | null | undefined)?.[key]
  if (!Array.isArray(rows)) throw new ApiError(500, `The answer of the server has no list "${key}"`)
  return rows as T[]
}

export async function getList<T>(path: string, key: string): Promise<T[]> {
  let answer: unknown
  try {
    answer = await getJson<unknown>(path)
  } catch (cause) {
    if (cause instanceof ApiError) throw cause
    throw new ApiError(500, `The answer of ${path} is not JSON`)
  }
  return rowsOf<T>(answer, key)
}

export interface CPUJobStatus<T = unknown> {
  job_id: string
  kind?: string
  lane?: string
  state: 'queued' | 'launching' | 'running' | 'done' | 'failed' | 'cancelled'
  attempt?: number
  result?: T
  http_code?: number
  error?: string
  created_at?: string
  finished_at?: string | null
}

function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'))
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer)
      reject(new DOMException('Aborted', 'AbortError'))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

export async function pollJob<T>(
  jobId: string,
  signal?: AbortSignal,
  onState?: (state: CPUJobStatus['state']) => void,
): Promise<T> {
  for (let attempt = 0; attempt < 3600; attempt++) {
    const job = await getJson<CPUJobStatus<T>>(`/jobs/${encodeURIComponent(jobId)}`, signal)
    onState?.(job.state)
    if (job.state === 'done') return job.result as T
    if (job.state === 'failed' || job.state === 'cancelled') {
      throw new ApiError(job.http_code ?? 500, job.error || `Job ${job.state}`)
    }
    await sleepAbortable(Math.min(1000 + attempt * 250, 3000), signal)
  }
  throw new ApiError(504, 'Timed out waiting for background job')
}

export async function downloadAnnotated(path: string, signal?: AbortSignal): Promise<void> {
  const res = await checked(await fetch(path, { headers: { 'X-Singlomers-Web': '1' }, signal }))
  if (res.status === 202) {
    const { job_id } = (await res.json()) as { job_id: string }
    const done = await pollJob<{ download_url: string }>(job_id, signal)
    window.location.assign(done.download_url)
    return
  }
  const ct = res.headers.get('content-type') ?? ''
  if (ct.includes('application/json')) {
    const { download_url } = (await res.json()) as { download_url: string }
    window.location.assign(download_url)
    return
  }
  const blob = await res.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = ''
  a.click()
  URL.revokeObjectURL(url)
}

// Each request that changes state has the header that makes it not a simple request.
export async function send<T>(method: 'POST' | 'DELETE', path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const headers: Record<string, string> = { 'X-Singlomers-Web': '1' }
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  const response = await checked(
    await fetch(`/api${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    }),
  )
  if (response.status === 204) return undefined as T
  return response.json()
}

// Like send(), but transparently polls GET /api/jobs/{job_id} when the backend returns 202 Accepted.
export async function sendOrPoll<T>(
  method: 'POST' | 'DELETE',
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  onState?: (state: CPUJobStatus['state']) => void,
): Promise<T> {
  const headers: Record<string, string> = { 'X-Singlomers-Web': '1' }
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  const response = await checked(
    await fetch(`/api${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    }),
  )
  if (response.status === 204) return undefined as T
  const data = (await response.json()) as Record<string, unknown>
  if (response.status === 202 && typeof data?.job_id === 'string') {
    return pollJob<T>(data.job_id, signal, onState)
  }
  return data as unknown as T
}

const ARRAYS = { float32: Float32Array, uint16: Uint16Array } as const

// The bytes are little-endian, as each platform of a current browser is.
export async function column(
  base: string,
  name: string,
  dtype: keyof typeof ARRAYS,
  cells: number,
): Promise<Float32Array | Uint16Array> {
  const response = await checked(await fetch(`/api${base}/columns/${encodeURIComponent(name)}`))
  const values = new ARRAYS[dtype](await response.arrayBuffer())
  if (values.length !== cells) {
    throw new ApiError(500, `The column ${name} has ${values.length} values for ${cells} cells`)
  }
  return values
}

export const MAX_UPLOAD_BYTES = 4 * 2 ** 30

const UPLOAD_TYPES: [string, string][] = [
  ['.h5ad', 'application/x-hdf5'],
  ['.zip', 'application/zip'],
  ['.tar', 'application/x-tar'],
  ['.tar.gz', 'application/gzip'],
  ['.tgz', 'application/gzip'],
]

// The content type of 1 upload, or the reason that the page does not send the file.
export function uploadKind(name: string, bytes: number): { type: string; archive: boolean } | { error: string } {
  const match = UPLOAD_TYPES.filter(([suffix]) => name.toLowerCase().endsWith(suffix)).pop()
  if (!match) return { error: 'Choose an .h5ad file, or a .zip, .tar or .tar.gz archive of a Xenium directory' }
  if (bytes > MAX_UPLOAD_BYTES) return { error: 'The file is larger than 4 GiB' }
  return { type: match[1], archive: match[1] !== 'application/x-hdf5' }
}

export type Outcome<R> = { ok: true; value: R } | { ok: false; error: string }

// Runs 1 task at a time, in the order of the items. A failed task does not stop the next task.
// PUT /api/samples holds matrix_lock on the backend, so 2 uploads at a time only wait on each other.
export async function sequential<T, R>(
  items: readonly T[],
  task: (item: T, index: number) => Promise<R>,
  onSettled?: (index: number, outcome: Outcome<R>) => void,
): Promise<{ done: number; failed: number }> {
  let done = 0
  let failed = 0
  for (let index = 0; index < items.length; index++) {
    try {
      const value = await task(items[index], index)
      done++
      onSettled?.(index, { ok: true, value })
    } catch (cause) {
      failed++
      onSettled?.(index, { ok: false, error: cause instanceof Error ? cause.message : String(cause) })
    }
  }
  return { done, failed }
}

// XMLHttpRequest gives the progress of an upload. A Blob body needs no HTTP/2, which a stream body needs.
export function upload(
  name: string,
  body: Blob,
  type: string,
  minCounts: number | null,
  onProgress: (fraction: number) => void,
  onState?: (state: CPUJobStatus['state']) => void,
  signal?: AbortSignal,
): Promise<Sample> {
  return new Promise((resolve, reject) => {
    const query = new URLSearchParams({ name })
    if (minCounts !== null) query.set('min_counts', String(minCounts))
    const request = new XMLHttpRequest()
    request.open('PUT', `/api/samples?${query}`)
    request.setRequestHeader('Content-Type', type)
    request.setRequestHeader('X-Singlomers-Web', '1')
    const onAbort = () => {
      request.abort()
      reject(new DOMException('Aborted', 'AbortError'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total)
    }
    request.onerror = () => {
      signal?.removeEventListener('abort', onAbort)
      reject(new ApiError(0, 'The upload did not reach the backend'))
    }
    request.onload = () => {
      signal?.removeEventListener('abort', onAbort)
      let answer: Record<string, unknown> | null = null
      try {
        answer = JSON.parse(request.responseText)
      } catch {
        /* not JSON */
      }
      if (request.status === 202 && answer && typeof answer.job_id === 'string') {
        onProgress(1)
        pollJob<Sample & { sample_id?: string }>(answer.job_id, signal, onState)
          .then((result) => {
            if (result && typeof result.id === 'string') return result as Sample
            if (result && typeof result.sample_id === 'string') {
              return getJson<Sample>(`/samples/${encodeURIComponent(result.sample_id)}`, signal)
            }
            return result as Sample
          })
          .then(resolve, reject)
        return
      }
      if (request.status >= 200 && request.status < 300 && answer) resolve(answer as unknown as Sample)
      else {
        if (request.status === 401) unauthorizedHandler?.()
        reject(new ApiError(request.status, String(answer?.error ?? `${request.status} ${request.statusText}`)))
      }
    }
    request.send(body)
  })
}

export async function uploadClassifierSkops(
  file: File,
  name: string,
  baseModel?: string,
  onState?: (state: CPUJobStatus['state']) => void,
  signal?: AbortSignal,
): Promise<ClassifierInfo> {
  const query = new URLSearchParams({ name })
  if (baseModel) query.set('base_model', baseModel)
  const response = await checked(
    await fetch(`/api/classifiers?${query}`, {
      method: 'PUT',
      headers: { 'X-Singlomers-Web': '1', 'Content-Type': 'application/octet-stream' },
      body: file,
      signal,
    }),
  )
  const data = (await response.json()) as Record<string, unknown>
  if (response.status === 202 && typeof data?.job_id === 'string') {
    return pollJob<ClassifierInfo>(data.job_id, signal, onState)
  }
  return data as unknown as ClassifierInfo
}

export async function fetchClassificationCompare(runId: number, obsCol: string): Promise<ClassificationCompare> {
  return getJson<ClassificationCompare>(`/runs/${runId}/compare?obs=${encodeURIComponent(obsCol)}`)
}

// The pooled and per-sample comparison of a classification batch with 1 categorical column of obs.
export function fetchBatchCompare(batchId: number, obs: string): Promise<BatchCompare> {
  return getJson<BatchCompare>(`/batches/${batchId}/compare?obs=${encodeURIComponent(obs.replace(/^obs:/, ''))}`)
}

// The gene leaderboard of step k of a simulation batch. The backend builds it from view["steps"][k - 1] of each
// member run, with the code that builds the leaderboard of the last step for view.json.
export async function fetchBatchGeneTable(batchId: number, step: number, runIds: number[]): Promise<BatchGeneRow[]> {
  const response = await checked(await fetch(`/api/batches/${batchId}/table.csv?step=${step}`))
  return leaderboardFromCsv(await response.text(), runIds)
}
