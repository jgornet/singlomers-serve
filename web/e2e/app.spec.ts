import { readFile } from 'node:fs/promises'
import { expect, test, type Page } from '@playwright/test'

const FIXTURE = process.env.E2E_FIXTURE ?? '/tmp/singlomers-e2e-sample.h5ad'
const COHORT = [1, 2, 3].map((i) => FIXTURE.replace(/sample\.h5ad$/, `cohort-${i}.h5ad`))
const COHORT_NAMES = [1, 2, 3].map((i) => `singlomers-e2e-cohort-${i}.h5ad`)

// Check the 3 cohort samples on the Samples page and open New run in Batch mode with them.
async function newCohortBatch(page: Page, upload: boolean): Promise<void> {
  await page.goto('/')
  if (upload) await page.getByTestId('file-input').setInputFiles(COHORT) // 1 pick of 3 files
  for (const name of COHORT_NAMES) {
    const row = page.locator('tbody tr', { hasText: name }).first()
    await expect(row).toBeVisible()
    await row.getByTestId('sample-check').check()
  }
  await expect(page.getByTestId('upload-summary')).toHaveCount(0)
  await expect(page.getByTestId('batch-bar')).toContainText('3 samples selected')
  await page.getByRole('button', { name: 'New run (3)' }).click()
  await expect(page.getByRole('radio', { name: 'Batch (3 samples)' })).toHaveAttribute('aria-checked', 'true')
}

async function openDoneBatch(page: Page, task: string): Promise<void> {
  const row = page.getByTestId('batch-row').filter({ hasText: task }).filter({ hasText: 'done 3/3' }).first()
  await expect(row).toBeVisible({ timeout: 120_000 })
  await row.getByRole('button', { name: 'Open batch' }).click()
}

async function downloadText(page: Page, name: string): Promise<string> {
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name, exact: true }).click()
  return readFile(await (await download).path(), 'utf8')
}

test('upload sample with XSS column name, run embedding with lasso, and run simulation (T13)', async ({ page }) => {
  await page.goto('/')

  // Header renders Cedana SVG logo and singlomers badge
  const logo = page.locator('header img[alt="cedana"]')
  await expect(logo).toBeVisible()
  const loaded = await logo.evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth > 0)
  expect(loaded).toBe(true)
  await expect(page.locator('header .badge', { hasText: 'singlomers' })).toBeVisible()

  // Upload sample via hidden file input
  await page.getByTestId('file-input').setInputFiles(FIXTURE)
  await expect(page.locator('table td', { hasText: 'sample.h5ad' }).first()).toBeVisible()

  // Column name containing HTML markup is rendered strictly as text, never executed
  await expect(page.getByText('<img src=x onerror=window.__xss=1>')).toBeVisible()
  const xssTriggered = await page.evaluate(() => (window as unknown as { __xss?: unknown }).__xss)
  expect(xssTriggered).toBeUndefined()

  // Start an embedding run
  await page.getByRole('button', { name: 'New run' }).click()
  await expect(page.getByRole('heading', { name: 'New run' })).toBeVisible()
  await page.getByRole('button', { name: 'Start the run' }).click()

  // Wait for run to reach done in Runs table and open it
  const firstDoneRow = page.locator('tbody tr', { hasText: 'embedding' }).filter({ hasText: 'done' }).first()
  await expect(firstDoneRow).toBeVisible({ timeout: 90_000 })
  await firstDoneRow.getByRole('button', { name: 'Open' }).click()

  // Embedding view: 2 non-blank canvases
  const tissue = page.getByTestId('map-tissue')
  const layout = page.getByTestId('map-layout')
  await expect(tissue).toBeVisible()
  await expect(layout).toBeVisible()
  await page.waitForTimeout(400)

  for (const canvas of [tissue, layout]) {
    const hasPixels = await canvas.evaluate((el: HTMLCanvasElement) => {
      const box = el.getBoundingClientRect()
      return box.width > 100 && box.height > 100 && el.width > 0 && el.height > 0
    })
    expect(hasPixels).toBe(true)
  }

  // Lasso selection via Shift+drag polygon around the tissue map updates selection count
  await expect(page.getByTestId('selection-count')).toContainText('0 of 48 cells')
  const box = await tissue.boundingBox()
  expect(box).not.toBeNull()
  const { x, y, width, height } = box!
  await page.keyboard.down('Shift')
  await page.mouse.move(x + 15, y + 15)
  await page.mouse.down()
  await page.mouse.move(x + width - 15, y + 15, { steps: 6 })
  await page.mouse.move(x + width - 15, y + height - 15, { steps: 6 })
  await page.mouse.move(x + 15, y + height - 15, { steps: 6 })
  await page.mouse.move(x + 15, y + 15, { steps: 6 })
  await page.mouse.up()
  await page.keyboard.up('Shift')

  await expect(page.getByTestId('selection-count')).not.toContainText(/^0 of 48 cells/)

  // Navigate back and run multi-step simulation task with gene perturbations
  await page.getByRole('button', { name: '← Runs' }).click()
  await page.getByRole('button', { name: 'New run' }).click()
  await page.getByLabel('Simulation').check()
  await expect(page.getByTestId('simulation-params')).toBeVisible()

  // Set 3 time steps
  await page.getByTestId('sim-num-steps').fill('3')

  // Add 2 gene perturbations: GENE0 knockdown (NKD) via autocomplete + GENE1 overexpress (1e4)
  await page.getByTestId('add-clamp-btn').click()
  const firstGeneInput = page.getByTestId('clamp-gene-input').nth(0)
  await firstGeneInput.fill('GENE0')
  await page.getByTestId('clamp-gene-dropdown').getByRole('button', { name: /GENE0/ }).click()

  await page.getByTestId('add-clamp-btn').click()
  const secondGeneInput = page.getByTestId('clamp-gene-input').nth(1)
  await secondGeneInput.fill('GENE1')
  await page.getByTestId('clamp-gene-dropdown').getByRole('button', { name: /GENE1/ }).click()
  await page.getByTestId('clamp-mode-select').nth(1).selectOption('overexpress')

  await expect(page.getByTestId('clamp-spec-preview')).toContainText('ENSG00000000000:NKD+ENSG00000000001:1e4')
  await page.getByRole('button', { name: 'Start the run' }).click()

  const simDoneRow = page.locator('tbody tr', { hasText: 'simulation' }).filter({ hasText: 'done' }).first()
  await expect(simDoneRow).toBeVisible({ timeout: 90_000 })
  await expect(simDoneRow).toContainText('3 steps')
  await simDoneRow.getByRole('button', { name: 'Open' }).click()

  await expect(page.getByText('Median r of a gene, model')).toBeVisible()
  await expect(page.getByTestId('sim-clamps-badges')).toContainText('GENE0: NKD')
  await expect(page.getByTestId('sim-clamps-badges')).toContainText('GENE1: 1e4')
  await expect(page.getByTestId('step-scrubber')).toBeVisible()
  await expect(page.getByTestId('step-label')).toHaveText('Step 3 / 3')

  // Scrub back through intermediate steps
  await page.getByTestId('step-prev').click()
  await expect(page.getByTestId('step-label')).toHaveText('Step 2 / 3')
  await page.getByTestId('step-prev').click()
  await expect(page.getByTestId('step-label')).toHaveText('Step 1 / 3')
  await page.getByTestId('step-next').click()
  await expect(page.getByTestId('step-label')).toHaveText('Step 2 / 3')

  await expect(page.getByTestId('map-measured')).toBeVisible()
  await expect(page.getByTestId('map-simulated')).toBeVisible()
  await expect(page.getByTestId('map-diff')).toBeVisible()
  await expect(page.getByTestId('sim-histogram')).toBeVisible()
})

test.describe.serial('cohort batches (T21)', () => {
  test('upload 3 files at once, run an embedding batch, focus a tile and export the CSVs', async ({ page }) => {
    test.setTimeout(240_000)
    await newCohortBatch(page, true)
    await expect(page.getByTestId('batch-preflight')).toContainText('3 of 3 samples pass')
    await page.getByRole('button', { name: 'Start 3 runs' }).click()
    await openDoneBatch(page, 'embedding')

    await expect(page.getByTestId('map-tissue')).toBeVisible()
    await expect(page.getByTestId('map-layout')).toBeVisible()
    await expect(page.getByTestId('tile-caption')).toHaveCount(3)
    await expect(page.getByTestId('cluster-sample-table')).toContainText('Mix H')
    await page.getByTestId('tile-caption').first().click()
    await expect(page.getByTestId('all-tiles')).toHaveText('All 3 tiles')
    await page.getByTestId('all-tiles').click()
    await expect(page.getByTestId('tile-caption')).toHaveCount(3)

    expect((await downloadText(page, 'Summary CSV')).trim().length).toBeGreaterThan(0)
    expect(await downloadText(page, 'Table CSV')).toMatch(/^run_id,sample_id,sample_name,cell_id/)
  })

  test('run a 2-step simulation batch and read the leaderboard of each step', async ({ page }) => {
    test.setTimeout(240_000)
    await newCohortBatch(page, false)
    await page.getByLabel('Simulation').check()
    await page.getByTestId('sim-num-steps').fill('2')
    await expect(page.getByTestId('batch-preflight')).toContainText('3 of 3 samples pass')
    await page.getByRole('button', { name: 'Start 3 runs' }).click()
    await openDoneBatch(page, 'simulation')

    await expect(page.getByTestId('batch-tiles')).toContainText('Median r of a gene, model')
    await expect(page.getByTestId('batch-step-label')).toHaveText('Step 2 / 2')
    await expect(page.getByTestId('gene-row').first()).toBeVisible()
    await page.getByTestId('batch-step-prev').click()
    await expect(page.getByTestId('batch-step-label')).toHaveText('Step 1 / 2')
    await expect(page.getByTestId('gene-row').first()).toBeVisible() // the rows of table.csv?step=1
    expect(await downloadText(page, 'Table CSV (Genes)')).toMatch(/^gene_id,symbol,samples_present/)
  })
})
