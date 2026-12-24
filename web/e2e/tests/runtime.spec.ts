import { readFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { expect, test, type APIRequestContext, type Page } from '@playwright/test'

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

test('the list of samples shows that it loads, has no previews, and reads 1 preview for the selected sample', async ({ page }) => {
  let release = () => {}
  const held = new Promise<void>((resolve) => (release = resolve))
  const row = (id: string) => ({
    id, name: `${id}.h5ad`, source: 'h5ad', bytes: 1, cells: 3, genes: 2, storage_bytes: 1, run_count: 0,
    created_at: '2026-12-17T00:00:00Z',
    summary: { cells: 3, genes: 2, nnz: 6, coordinates: ['spatial'], obs: [], var: [], gene_key: 'index', checks: [] },
  })
  const listed: string[] = []
  const single: string[] = []
  await page.route(/\/api\/samples(\?|$)/, async (route) => {
    listed.push(new URL(route.request().url()).search)
    await held
    await route.fulfill({ json: [row('one'), row('two')] })
  })
  await page.route(/\/api\/samples\/(one|two)$/, async (route) => {
    const id = route.request().url().split('/').pop() as string
    single.push(id)
    const full = row(id)
    await route.fulfill({ json: { ...full, summary: { ...full.summary, preview: [[0, 0], [1, 1], [2, 0]] } } })
  })
  await page.goto('/')
  await expect(page.getByText('Loading the samples…')).toBeVisible()
  await expect(page.getByText('No samples uploaded yet.')).toHaveCount(0)
  release()
  await expect(page.getByRole('cell', { name: 'two.h5ad', exact: true })).toBeVisible()
  await expect(page.locator('svg[viewBox="0 0 400 240"] circle')).toHaveCount(3)
  await page.getByRole('cell', { name: 'two.h5ad', exact: true }).click()
  await expect(page.locator('svg[viewBox="0 0 400 240"] circle')).toHaveCount(3)
  expect(listed.every((query) => query === '?compact=1')).toBe(true)
  expect(single).toEqual(['one', 'two'])
})

const HEADERS = { 'X-Singlomers-Web': '1' }
const MODEL = 'cifm-v1-100m-data-v1-23m'
const CELLS = 48
const fixture = (name: string) => join(dirname(FIXTURE), name)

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

  test('a batch ends with a joint view of its samples, and a delete removes it', async ({ request }) => {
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
        arguments: { min_cells_per_sample: 10 },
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

    const deleted = await request.delete(base, { headers: HEADERS })
    expect(deleted.status(), await deleted.text()).toBe(200)
    expect((await request.get(base)).status()).toBe(404)
  })
})

// The browser cases of designs/web-runtime-parity.org (T17). They run after the case that needs the first 503.

/** Clicks a link or a button that starts a download, and gives its name, its address and its bytes. */
async function download(page: Page, click: () => Promise<void>): Promise<{ name: string; url: string; body: Buffer }> {
  const started = page.waitForEvent('download')
  await click()
  const file = await started
  return { name: file.suggestedFilename(), url: file.url(), body: await readFile(await file.path()) }
}

/** The rows of a CSV file. `step` is the step that the address of the file must have. */
async function csv(page: Page, link: string, step?: number): Promise<string[][]> {
  const { url, body } = await download(page, () => page.getByRole('link', { name: link, exact: true }).click())
  if (step) expect(new URL(url).searchParams.get('step')).toBe(String(step))
  return body.toString('utf8').trim().split('\n').map((line) => line.trim().split(','))
}

/** The names of the files of a tar archive. */
function tarNames(body: Buffer): string[] {
  const names: string[] = []
  for (let at = 0; at + 512 <= body.length && body[at] !== 0; ) {
    const text = (from: number, length: number) => body.toString('latin1', at + from, at + from + length).replace(/\0.*$/s, '')
    names.push(text(0, 100))
    at += 512 + Math.ceil(parseInt(text(124, 12).trim(), 8) / 512) * 512
  }
  return names
}

async function openRun(page: Page, task: string): Promise<void> {
  const row = page.locator('tbody tr', { hasText: task }).filter({ hasText: 'singlomers-e2e-browser' }).filter({ hasText: 'done' }).first()
  await expect(row).toBeVisible({ timeout: 90_000 })
  await row.getByRole('button', { name: 'Open' }).click()
}

async function selectSample(page: Page, name: string): Promise<void> {
  await page.goto('/')
  await page.getByRole('cell', { name, exact: true }).click()
  await expect(page.getByRole('heading', { name, exact: true })).toBeVisible()
}

test.describe('the functions of 1 sample in the browser (T17)', () => {
  test.describe.configure({ mode: 'serial', timeout: 240_000 })
  const NAME = 'singlomers-e2e-browser.h5ad'

  test('an upload shows a column name with markup as text, and an embedding has maps, a lasso and a table', async ({ page }) => {
    await page.goto('/')
    const logo = page.locator('header img[alt="cedana"]')
    await expect(logo).toBeVisible()
    expect(await logo.evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth > 0)).toBe(true)
    await page.getByTestId('file-input').setInputFiles(fixture(NAME))
    await expect(page.getByRole('heading', { name: NAME, exact: true })).toBeVisible()
    await expect(page.getByText('<img src=x onerror=window.__xss=1>')).toBeVisible()
    expect(await page.evaluate(() => (window as unknown as { __xss?: unknown }).__xss)).toBeUndefined()

    await page.getByRole('button', { name: 'New run', exact: true }).click()
    await page.getByLabel(/with_centre_cells/).uncheck() // the fit of a classifier needs the embedding without them
    await page.getByRole('button', { name: 'Start the run' }).click()
    await openRun(page, 'embedding')

    const tissue = page.getByTestId('map-tissue')
    await expect(tissue).toBeVisible()
    await expect(page.getByTestId('map-layout')).toBeVisible()
    await expect(page.getByTestId('selection-count')).toContainText(`0 of ${CELLS} cells`)
    await page.waitForTimeout(400) // the first frame of the maps
    const { x, y, width, height } = (await tissue.boundingBox())!
    await page.keyboard.down('Shift')
    await page.mouse.move(x + 15, y + 15)
    await page.mouse.down()
    for (const [px, py] of [[width - 15, 15], [width - 15, height - 15], [15, height - 15], [15, 15]]) {
      await page.mouse.move(x + px, y + py, { steps: 6 })
    }
    await page.mouse.up()
    await page.keyboard.up('Shift')
    await expect(page.getByTestId('selection-count')).not.toContainText(/^0 of/)

    const table = await csv(page, 'Table (CSV)')
    expect(table[0].slice(0, 2)).toEqual(['cell_id', 'x'])
    expect(table).toHaveLength(CELLS + 1)
  })

  test('a simulation takes 2 perturbations and 3 steps, and each step has its table', async ({ page }) => {
    await selectSample(page, NAME)
    await page.getByRole('button', { name: 'New run', exact: true }).click()
    await page.getByLabel('Simulation').check()
    await page.getByTestId('sim-num-steps').fill('3')
    for (const [index, gene] of ['GENE0', 'GENE1'].entries()) {
      await page.getByTestId('add-clamp-btn').click()
      await page.getByTestId('clamp-gene-input').nth(index).fill(gene)
      await page.getByTestId('clamp-gene-dropdown').getByRole('button', { name: new RegExp(gene) }).click()
    }
    await page.getByTestId('clamp-mode-select').nth(1).selectOption('overexpress')
    await expect(page.getByTestId('clamp-spec-preview')).toContainText('ENSG00000000000:NKD+ENSG00000000001:1e4')
    await page.getByRole('button', { name: 'Start the run' }).click()
    await openRun(page, 'simulation')

    await expect(page.getByTestId('sim-clamps-badges')).toContainText('GENE0: NKD')
    await expect(page.getByTestId('sim-clamps-badges')).toContainText('GENE1: 1e4')
    for (const map of ['map-measured', 'map-simulated', 'map-diff', 'sim-histogram']) {
      await expect(page.getByTestId(map)).toBeVisible()
    }
    await expect(page.getByTestId('step-label')).toHaveText('Step 3 / 3')
    const last = await csv(page, 'Table (CSV)', 3)
    await page.getByTestId('step-prev').click()
    await expect(page.getByTestId('step-label')).toHaveText('Step 2 / 3')
    await page.getByTestId('step-prev').click()
    await expect(page.getByTestId('step-label')).toHaveText('Step 1 / 3')
    const first = await csv(page, 'Table (CSV)', 1)
    for (const table of [first, last]) {
      expect(table[0]).toEqual(['gene_id', 'symbol', 'r_model', 'r_baseline', 'mean'])
      expect(table).toHaveLength(8 + 1) // 1 row for each gene
    }
  })

  test('a classifier of the embedding gives a classification that the page compares with a truth column', async ({ page, request }) => {
    const samples = await (await request.get('/api/samples?compact=1')).json()
    const sampleId = samples.find((sample: { name: string }) => sample.name === NAME).id
    const runs = await (await request.get('/api/runs')).json()
    const list = Array.isArray(runs) ? runs : runs.runs
    const embedding = list.find((run: any) => run.sample_id === sampleId && run.task === 'embedding' && run.state === 'done')
    const fit = await request.post('/api/training', {
      headers: HEADERS,
      data: {
        name: 'cell types',
        recipe: 'classifier-fit',
        base_model: MODEL,
        hyperparams: { embedding_run_id: embedding.id, label_key: 'cell_type' },
      },
    })
    expect(fit.status(), await fit.text()).toBe(201)
    await untilDone(request, `/api/training/${(await fit.json()).id}`)

    await selectSample(page, NAME)
    await page.getByRole('button', { name: 'New run', exact: true }).click()
    await page.getByLabel('Classification').check()
    await page.getByRole('button', { name: 'Start the run' }).click()
    await openRun(page, 'classification')
    await page.getByLabel('Compare against ground-truth obs').selectOption('obs:cell_type')
    await expect(page.getByText('93.8%').first()).toBeVisible() // the fake model is wrong for 3 of 48 cells
    await expect(page.getByText('True \\ Pred')).toBeVisible()
    expect((await csv(page, 'Table (CSV)'))[0]).toEqual(expect.arrayContaining(['cell_id', 'pred_class', 'confidence']))
  })

  test('a sample gives a coordinate, a column of obs and a gene by its ID as colours', async ({ request }) => {
    const samples = await (await request.get('/api/samples?compact=1')).json()
    const base = `/api/samples/${samples.find((sample: { name: string }) => sample.name === NAME).id}`
    for (const name of ['x', 'y', 'obs:score', 'gene:ENSG00000000003']) {
      expect((await column(request, base, name)).byteLength, name).toBe(CELLS * 4)
    }
    expect((await column(request, base, 'x')).readFloatLE(0)).toBe(10)
    expect((await request.get(`${base}/columns/${encodeURIComponent('gene:3')}`)).status()).toBe(404)
  })

  test('the inputs of a GPU training job are prepared', async ({ request }) => {
    const samples = await (await request.get('/api/samples?compact=1')).json()
    const created = await request.post('/api/training', {
      headers: HEADERS,
      data: {
        name: 'inputs only',
        recipe: 'fine-tune',
        base_model: MODEL,
        sample_ids: [samples.find((sample: { name: string }) => sample.name === NAME).id],
      },
    })
    expect(created.status(), await created.text()).toBe(201)
    const path = `/api/training/${(await created.json()).id}`
    await expect
      .poll(async () => (await (await request.get(path)).json()).inputs_prepared_at, { timeout: 60_000 })
      .toBeTruthy()
    await request.post(`${path}/cancel`, { headers: HEADERS }) // this server has no cluster for the training
  })
})

test.describe('Preprocess & QC and Xenium in the browser (T17)', () => {
  test.describe.configure({ timeout: 180_000 })

  test('Preprocess & QC previews its effect, makes a derived sample and selects it', async ({ page }) => {
    await page.goto('/')
    await page.getByTestId('file-input').setInputFiles(fixture('singlomers-e2e-raw.h5ad'))
    await expect(page.getByRole('heading', { name: 'singlomers-e2e-raw.h5ad', exact: true })).toBeVisible()
    await page.getByTestId('open-preprocess').click()
    const dialog = page.getByRole('dialog', { name: 'Preprocess and QC' })
    await dialog.getByRole('radio', { name: 'Minimal' }).click()
    await dialog.getByTestId('min-counts').fill('10')
    await dialog.getByRole('button', { name: 'Preview impact' }).click()
    await expect(dialog.getByTestId('preview')).toContainText('56 of 60 cells')
    await expect(dialog.getByTestId('preview')).toContainText('10 of the model')
    await dialog.getByTestId('derived-name').fill('e2e derived')
    await dialog.getByRole('button', { name: 'Create the sample' }).click()
    await expect(dialog).toHaveCount(0, { timeout: 90_000 })
    await expect(page.getByRole('heading', { name: /^e2e derived/ })).toBeVisible()
    await expect(page.getByTestId('open-preprocess')).toHaveText(/Edit QC/)
    await expect(page.locator('tbody tr', { hasText: 'e2e derived' })).toContainText('singlomers-e2e-raw.h5ad')
    await expect(page.getByRole('button', { name: 'New run', exact: true })).toBeEnabled()
  })

  test('an upload of a Xenium archive makes a sample without the cells below the minimum of counts', async ({ page }) => {
    await page.goto('/')
    await page.getByTestId('file-input').setInputFiles(fixture('singlomers-e2e-xenium.zip'))
    await expect(page.getByRole('heading', { name: /^singlomers-e2e-xenium/ })).toBeVisible()
    await expect(page.getByText(/· 13 cells · 6\s+genes/)).toBeVisible() // 3 of the 16 cells have less than 20 counts
  })
})

test.describe('the functions of a batch in the browser (T17)', () => {
  test.describe.configure({ mode: 'serial', timeout: 300_000 })
  const NAMES = [1, 2, 3].map((index) => `singlomers-e2e-slide-${index}.h5ad`)

  async function newBatch(page: Page, uploadFirst = false): Promise<void> {
    await page.goto('/')
    if (uploadFirst) await page.getByTestId('file-input').setInputFiles(NAMES.map(fixture)) // 1 pick of 3 files
    for (const name of NAMES) {
      const row = page.locator('tbody tr', { hasText: name }).first()
      await expect(row).toBeVisible()
      await row.getByTestId('sample-check').check()
    }
    await expect(page.getByTestId('upload-summary')).toHaveCount(0)
    await page.getByRole('button', { name: 'New run (3)' }).click()
    await expect(page.getByRole('radio', { name: 'Batch (3 samples)' })).toHaveAttribute('aria-checked', 'true')
  }

  async function startBatch(page: Page, task: string): Promise<void> {
    await expect(page.getByTestId('batch-preflight')).toContainText('3 of 3 samples pass')
    await page.getByRole('button', { name: 'Start 3 runs' }).click()
    const row = page.getByTestId('batch-row').filter({ hasText: `${task} · 3 samples` }).filter({ hasText: 'done 3/3' }).first()
    await expect(row).toBeVisible({ timeout: 150_000 })
    await row.getByRole('button', { name: 'Open batch' }).click()
  }

  test('an embedding batch has tiles, 2 different CSV files and an archive of its outputs', async ({ page }) => {
    await newBatch(page, true)
    await startBatch(page, 'embedding')
    await expect(page.getByTestId('tile-caption')).toHaveCount(3)
    await expect(page.getByTestId('cluster-sample-table')).toContainText('Mix H')
    await page.getByTestId('tile-caption').first().click()
    await expect(page.getByTestId('all-tiles')).toHaveText('All 3 tiles')
    await page.getByTestId('all-tiles').click()

    const summary = await csv(page, 'Summary CSV')
    const cells = summary[0].indexOf('cells')
    expect(summary.slice(1).reduce((sum, row) => sum + Number(row[cells]), 0)).toBe(3 * CELLS) // 1 row for each cluster of a sample
    const table = await csv(page, 'Table CSV')
    expect(table[0].slice(0, 4)).toEqual(['run_id', 'sample_id', 'sample_name', 'cell_id'])
    expect(table).toHaveLength(3 * CELLS + 1)

    await page.getByRole('button', { name: '← Runs' }).click()
    const row = page.getByTestId('batch-row').filter({ hasText: 'embedding · 3 samples' }).first()
    const archive = await download(page, () => row.getByRole('link', { name: 'Archive', exact: true }).click())
    expect(archive.name).toMatch(/\.tar$/)
    const names = tarNames(archive.body)
    expect(names.filter((name) => name.endsWith('.npy'))).toHaveLength(3)
  })

  test('a simulation batch has a leaderboard and a table for each step', async ({ page }) => {
    await newBatch(page)
    await page.getByLabel('Simulation').check()
    await page.getByTestId('sim-num-steps').fill('2')
    await startBatch(page, 'simulation')
    await expect(page.getByTestId('batch-tiles')).toContainText('Median r of a gene, model')
    await expect(page.getByTestId('batch-step-label')).toHaveText('Step 2 / 2')
    await expect(page.getByTestId('gene-row').first()).toBeVisible()
    await page.getByTestId('batch-step-prev').click()
    await expect(page.getByTestId('batch-step-label')).toHaveText('Step 1 / 2')
    await expect(page.getByTestId('gene-row').first()).toBeVisible() // the rows of table.csv?step=1
    const table = await csv(page, 'Table CSV (Genes)', 1)
    expect(table[0].slice(0, 3)).toEqual(['gene_id', 'symbol', 'samples_present'])
    expect(table).toHaveLength(8 + 1)
  })

  test('a classification batch compares its samples with a truth column', async ({ page }) => {
    await newBatch(page)
    await page.getByLabel('Classification').check()
    await startBatch(page, 'classification')
    await page.getByLabel('Compare against ground-truth obs').selectOption('cell_type')
    await expect(page.getByTestId('batch-compare')).toContainText('Pooled: accuracy 93.8%')
    await expect(page.getByTestId('batch-compare')).toContainText('3 samples')
    await expect(page.getByTestId('pooled-matrix')).toContainText('tumour')
  })
})
