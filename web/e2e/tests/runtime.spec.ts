import { readFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { expect, test, type APIRequestContext } from '@playwright/test'

const FIXTURE = process.env.E2E_FIXTURE ?? '/tmp/singlomers-e2e-sample.h5ad'

test.describe('Go runtime 202 async jobs, health probes, and cancel/retry (T18, T20)', () => {
  test('serves /live and /ready and returns 202 Accepted with pollable job_id on sample upload', async ({ request }) => {
    const live = await request.get('/live')
    expect(live.status()).toBe(200)

    const ready = await request.get('/ready')
    expect(ready.status()).toBe(200)

    const bytes = await readFile(FIXTURE)
    const up = await request.put('/api/samples?name=runtime-test.h5ad', {
      headers: {
        'Content-Type': 'application/x-hdf5',
        'X-Singlomers-Web': '1',
      },
      data: bytes,
    })
    expect([200, 201, 202]).toContain(up.status())
    const body = await up.json()
    if (up.status() === 202) {
      expect(typeof body.job_id).toBe('string')
      const poll = await request.get(`/api/jobs/${encodeURIComponent(body.job_id)}`)
      expect(poll.status()).toBe(200)
      const job = await poll.json()
      expect(job.job_id).toBe(body.job_id)
      expect(['queued', 'launching', 'running', 'done', 'failed']).toContain(job.state)
    }
  })

  test('renders embedded SPA root and rejects internal signer route on public port', async ({ page, request }) => {
    const res = await page.goto('/')
    expect(res?.status()).toBe(200)

    const signerOnPublic = await request.post('/internal/jobs/00000000-0000-0000-0000-000000000000/sign', {
      data: { bucket: 'singlomers-gke-hot', op: 'GET', key: 'gen/x/y' },
    })
    expect([404, 405]).toContain(signerOnPublic.status())
  })
})

const HEADERS = { 'X-Singlomers-Web': '1' }
const MODEL = 'cifm-v1-100m-data-v1-23m'
const CELLS = 48

/** Reads a route until its state is an end state, and expects `done`. A failure prints the row with its error. */
async function untilDone(request: APIRequestContext, path: string, timeout = 120_000) {
  const end = Date.now() + timeout
  let row: any
  do {
    const response = await request.get(path)
    expect(response.status(), path).toBe(200)
    row = await response.json()
    if (['done', 'failed', 'cancelled', 'partial'].includes(row.state)) break
    await new Promise((resolve) => setTimeout(resolve, 250))
  } while (Date.now() < end)
  expect(row.state, `${path}: ${JSON.stringify(row)}`).toBe('done')
  return row
}

async function upload(request: APIRequestContext, path: string, name: string): Promise<string> {
  const response = await request.put(`/api/samples?name=${name}`, {
    headers: { ...HEADERS, 'Content-Type': 'application/x-hdf5' },
    data: await readFile(path),
  })
  expect([200, 201, 202], await response.text()).toContain(response.status())
  const body = await response.json()
  if (response.status() !== 202) return body.id
  const job = await untilDone(request, `/api/jobs/${body.job_id}`)
  return job.result.sample_id
}

/** Reads 1 binary column of a run or a batch. */
async function column(request: APIRequestContext, base: string, name: string): Promise<Buffer> {
  const response = await request.get(`${base}/columns/${encodeURIComponent(name)}`)
  expect(response.status(), `${base} ${name}`).toBe(200)
  return response.body()
}

test.describe('the runtime path from an upload to an annotated download (T24)', () => {
  test.describe.configure({ mode: 'serial', timeout: 300_000 })
  let runId: number

  test('a single run waits for a GPU worker, ends with its artifacts, and gives a new view after a recluster', async ({
    page,
    request,
  }) => {
    const sampleId = await upload(request, FIXTURE, 'runtime-single.h5ad')
    const created = await request.post('/api/runs', {
      headers: HEADERS,
      data: { sample_id: sampleId, model: MODEL, task: 'embedding', arguments: {}, input: {} },
    })
    expect(created.status(), await created.text()).toBe(201)
    runId = (await created.json()).id

    // The fake Switchyard refuses the first call with 503, so the run waits for capacity and tries again.
    const run = await untilDone(request, `/api/runs/${runId}`)
    expect(run.wait_seconds).toBeGreaterThan(0)
    expect(run.derive_error ?? null).toBeNull()

    const base = `/api/runs/${runId}`
    const view = await (await request.get(`${base}/view`)).json()
    expect(view.cells).toBe(CELLS)
    expect(view.clusters.count).toBeGreaterThan(1)
    expect((await column(request, base, 'cluster')).byteLength).toBe(CELLS * 2)
    expect((await column(request, base, 'umap_1')).byteLength).toBe(CELLS * 4)
    expect((await column(request, base, 'obs:score')).byteLength).toBe(CELLS * 4)
    const table = await request.get(`${base}/table.csv`)
    expect(table.status()).toBe(200)
    expect((await table.text()).trim().split('\n')).toHaveLength(CELLS + 1)

    const recluster = await request.post(`${base}/clusters`, { headers: HEADERS, data: { resolution: 4 } })
    expect(recluster.status(), await recluster.text()).toBe(202)
    await untilDone(request, `/api/jobs/${(await recluster.json()).job_id}`)
    const again = await (await request.get(`${base}/view`)).json()
    expect(again.clusters.resolution).toBe(4)
    expect(again.clusters.count).toBeGreaterThan(view.clusters.count)
    const codes = await column(request, base, 'cluster')
    const largest = Math.max(...Array.from({ length: CELLS }, (_, i) => codes.readUInt16LE(i * 2)))
    expect(largest).toBe(again.clusters.count - 1)

    await page.goto('/')
    await page.getByRole('button', { name: 'Runs', exact: true }).click()
    const row = page.locator('tbody tr', { has: page.getByRole('cell', { name: String(runId), exact: true }) }).first()
    await expect(row).toContainText('done')
    await row.getByRole('button', { name: 'Open' }).click()
    await expect(page.getByText(`Leiden · ${again.clusters.count} clusters`)).toBeVisible()
  })

  test('an annotated download is made 1 time and is an HDF5 file', async ({ request }) => {
    const first = await request.get(`/api/runs/${runId}/download`)
    expect(first.status(), await first.text()).toBe(202)
    await untilDone(request, `/api/jobs/${(await first.json()).job_id}`)

    const second = await request.get(`/api/runs/${runId}/download`)
    expect(second.status()).toBe(200)
    const link = await second.json()
    expect(link.ready).toBe(true)
    const file = await request.get(link.download_url)
    expect(file.status()).toBe(200)
    expect((await file.body()).subarray(0, 8)).toEqual(Buffer.from('\x89HDF\r\n\x1a\n', 'latin1'))
  })

  test('a batch ends with a joint view of its samples', async ({ request }) => {
    const sampleIds: string[] = []
    for (const index of [1, 2, 3]) {
      const path = join(dirname(FIXTURE), `singlomers-e2e-cohort-${index}.h5ad`)
      sampleIds.push(await upload(request, path, `runtime-cohort-${index}.h5ad`))
    }
    const created = await request.post('/api/batches', {
      headers: HEADERS,
      data: {
        name: 'runtime cohort',
        model: MODEL,
        task: 'embedding',
        sample_ids: sampleIds,
        arguments: {},
        input_policy: { min_cells_per_sample: 10 },
      },
    })
    expect(created.status(), await created.text()).toBe(201)
    const base = `/api/batches/${(await created.json()).id}`
    await untilDone(request, base, 240_000)

    const view = await (await request.get(`${base}/view`)).json()
    expect(view.samples).toHaveLength(3)
    expect(view.clusters.count).toBeGreaterThan(0)
    expect((await column(request, base, 'cluster')).byteLength).toBe(3 * CELLS * 2)
    expect((await column(request, base, 'umap_1')).byteLength).toBe(3 * CELLS * 4)
  })
})
