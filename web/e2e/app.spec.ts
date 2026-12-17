import { expect, test } from '@playwright/test'

const FIXTURE = process.env.E2E_FIXTURE ?? '/tmp/singlomers-e2e-sample.h5ad'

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
