import type { ClassificationCompare, ClassifierInfo, Sample } from './types'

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

export async function getJson<T>(path: string): Promise<T> {
  return (await checked(await fetch(`/api${path}`))).json()
}

// Each request that changes state has the header that makes it not a simple request.
export async function send<T>(method: 'POST' | 'DELETE', path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { 'X-Singlomers-Web': '1' }
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  const response = await checked(
    await fetch(`/api${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    }),
  )
  if (response.status === 204) return undefined as T
  return response.json()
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

// XMLHttpRequest gives the progress of an upload. A Blob body needs no HTTP/2, which a stream body needs.
export function upload(
  name: string,
  body: Blob,
  type: string,
  minCounts: number | null,
  onProgress: (fraction: number) => void,
): Promise<Sample> {
  return new Promise((resolve, reject) => {
    const query = new URLSearchParams({ name })
    if (minCounts !== null) query.set('min_counts', String(minCounts))
    const request = new XMLHttpRequest()
    request.open('PUT', `/api/samples?${query}`)
    request.setRequestHeader('Content-Type', type)
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total)
    }
    request.onerror = () => reject(new ApiError(0, 'The upload did not reach the backend'))
    request.onload = () => {
      let answer: Record<string, unknown> | null = null
      try {
        answer = JSON.parse(request.responseText)
      } catch {
        /* not JSON */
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
): Promise<ClassifierInfo> {
  const query = new URLSearchParams({ name })
  if (baseModel) query.set('base_model', baseModel)
  const response = await checked(
    await fetch(`/api/classifiers?${query}`, {
      method: 'PUT',
      headers: { 'X-Singlomers-Web': '1', 'Content-Type': 'application/octet-stream' },
      body: file,
    }),
  )
  return response.json()
}

export async function fetchClassificationCompare(runId: number, obsCol: string): Promise<ClassificationCompare> {
  return getJson<ClassificationCompare>(`/runs/${runId}/compare?obs=${encodeURIComponent(obsCol)}`)
}
