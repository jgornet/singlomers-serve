import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, column, downloadAnnotated, getList, pollJob, rowsOf, sendOrPoll } from './api'
import { cn } from './utils'

function collectSvelte(dir: string): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) out.push(...collectSvelte(full))
    else if (entry.name.endsWith('.svelte')) out.push(full)
  }
  return out
}

describe('column reader, cn(), and XSS guard (T12)', () => {
  afterEach(() => vi.restoreAllMocks())

  it('reads float32 and uint16 typed arrays and rejects wrong length', async () => {
    const f32 = new Float32Array([1.5, -2.25, 3.0])
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(f32.buffer.slice(0), { status: 200, headers: { 'Content-Type': 'application/octet-stream' } }),
    )
    const gotFloat = await column('/samples/abc', 'x', 'float32', 3)
    expect(gotFloat).toBeInstanceOf(Float32Array)
    expect(Array.from(gotFloat)).toEqual([1.5, -2.25, 3.0])

    const u16 = new Uint16Array([0, 2, 1, 2])
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(u16.buffer.slice(0), { status: 200, headers: { 'Content-Type': 'application/octet-stream' } }),
    )
    const gotU16 = await column('/runs/1', 'cluster', 'uint16', 4)
    expect(gotU16).toBeInstanceOf(Uint16Array)
    expect(Array.from(gotU16)).toEqual([0, 2, 1, 2])

    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(new Float32Array([1]).buffer, { status: 200 }),
    )
    await expect(column('/runs/1', 'umap_1', 'float32', 3)).rejects.toBeInstanceOf(ApiError)
  })

  it('merges Tailwind classes via cn()', () => {
    expect(cn('px-3 py-2', 'px-4', false && 'hidden', 'text-accent')).toBe('py-2 px-4 text-accent')
  })

  it('contains no {@html in any Svelte component', () => {
    const files = collectSvelte(join(process.cwd(), 'src'))
    expect(files.length).toBeGreaterThan(0)
    for (const file of files) {
      const content = readFileSync(file, 'utf-8')
      expect(content, `${file} must not use {@html`).not.toContain('{@html')
    }
  })
})

describe('202 Accepted job polling and annotated downloads (T18)', () => {
  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('polls until done and returns typed job result', async () => {
    vi.useFakeTimers()
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ job_id: 'j1', state: 'queued' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ job_id: 'j1', state: 'running' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ job_id: 'j1', state: 'done', result: { sample_id: 'abc' } }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
    vi.stubGlobal('fetch', fetchMock)

    const states: string[] = []
    const promise = pollJob<{ sample_id: string }>('j1', undefined, (s) => states.push(s))
    await vi.advanceTimersByTimeAsync(3000)
    const res = await promise
    expect(res).toEqual({ sample_id: 'abc' })
    expect(states).toEqual(['queued', 'running', 'done'])
  })

  it('throws ApiError with job http_code on failure', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(
      new Response(JSON.stringify({ job_id: 'j2', state: 'failed', http_code: 422, error: 'corrupt h5ad' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await expect(pollJob('j2')).rejects.toMatchObject({ status: 422, message: 'corrupt h5ad' })
  })

  it('sendOrPoll polls when backend returns 202 Accepted', async () => {
    vi.useFakeTimers()
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ job_id: 'j3', state: 'queued' }), {
          status: 202,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ job_id: 'j3', state: 'done', result: { ok: true } }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
    vi.stubGlobal('fetch', fetchMock)

    const promise = sendOrPoll<{ ok: boolean }>('POST', '/runs/1/clusters', { resolution: 1.2 })
    await vi.advanceTimersByTimeAsync(1500)
    await expect(promise).resolves.toEqual({ ok: true })
  })

  it('downloadAnnotated polls 202 job and navigates to Wasabi presigned download_url', async () => {
    vi.useFakeTimers()
    const assign = vi.fn()
    vi.stubGlobal('window', { location: { assign } })
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ job_id: 'j4', state: 'queued' }), {
          status: 202,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            job_id: 'j4',
            state: 'done',
            result: { download_url: 'https://s3.wasabisys.com/singlomers-gke/exports/run-1.h5ad?sig=1' },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
      )
    vi.stubGlobal('fetch', fetchMock)

    const promise = downloadAnnotated('/api/runs/1/download')
    await vi.advanceTimersByTimeAsync(1500)
    await promise
    expect(assign).toHaveBeenCalledWith('https://s3.wasabisys.com/singlomers-gke/exports/run-1.h5ad?sig=1')
  })

  it('aborts cleanly when signal is aborted during poll backoff', async () => {
    vi.useFakeTimers()
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ job_id: 'j5', state: 'running' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const ac = new AbortController()
    const promise = pollJob('j5', ac.signal)
    await Promise.resolve()
    ac.abort()
    await expect(promise).rejects.toThrow(/Abort/)
    expect(new ApiError(409, 'conflict').status).toBe(409)
  })
})

describe('named list envelopes (T15)', () => {
  afterEach(() => vi.restoreAllMocks())

  it('takes the named list or a bare array, and refuses each other answer', () => {
    expect(rowsOf({ jobs: [{ id: 1 }] }, 'jobs')).toEqual([{ id: 1 }])
    expect(rowsOf({ jobs: [] }, 'jobs')).toEqual([])
    expect(rowsOf([{ id: 2 }], 'jobs')).toEqual([{ id: 2 }])
    for (const answer of [{ datasets: [] }, { jobs: {} }, { jobs: null }, null, 'text', 3]) {
      expect(() => rowsOf(answer, 'jobs')).toThrow(ApiError)
    }
  })

  it('names the path when the answer is not JSON, and keeps the status of an error answer', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(new Response('<html>', { status: 200 }))
    await expect(getList('/classifiers', 'classifiers')).rejects.toThrow('/classifiers is not JSON')
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(new Response('{"error":"no"}', { status: 403 }))
    await expect(getList('/classifiers', 'classifiers')).rejects.toMatchObject({ status: 403, message: 'no' })
  })
})
