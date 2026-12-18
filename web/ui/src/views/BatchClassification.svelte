<script lang="ts">
  import { Download } from 'lucide-svelte'
  import { column, downloadAnnotated, fetchBatchCompare, getJson } from '../lib/api'
  import { categoryPalette, SEQUENTIAL } from '../lib/colors'
  import { sortBy } from '../lib/cohort'
  import {
    applyFrame,
    cellRange,
    countByCategory,
    fitFrame,
    IDENTITY_VIEW,
    singleMap,
    type Colour,
    type Frame,
    type PlotController,
  } from '../lib/maps'
  import type {
    Batch,
    BatchClassificationView,
    BatchCompare,
    BatchShareRow,
    ClassificationColorMode,
  } from '../lib/types'
  import { cn } from '../lib/utils'
  import TileOverlay from './TileOverlay.svelte'

  interface Props {
    batch: Batch
    onBack: () => void
  }

  let { batch, onBack }: Props = $props()
  const base = $derived(`/batches/${batch.id}`)

  let view = $state<BatchClassificationView | null>(null)
  let error = $state('')
  let downloading = $state(false)
  let colourMode = $state<ClassificationColorMode>('pred_class')
  let probIndex = $state(0)
  let sortKey = $state('cells') // 'cells', 'mean_confidence' or 'share:<k>'
  let descending = $state(true)
  let focused = $state<number | null>(null)
  let selection = $state<number[]>([])
  let frame = $state<Frame | null>(null)
  let camera = $state<{ view: ArrayLike<number>; width: number; height: number }>({ view: IDENTITY_VIEW, width: 0, height: 0 })
  let posTissue = $state<[Float32Array, Float32Array] | null>(null)
  let predCodes = $state<Uint16Array | null>(null)
  let confValues = $state<Float32Array | null>(null)
  let marginValues = $state<Float32Array | null>(null)
  let compareObs = $state('')
  let compare = $state<BatchCompare | null>(null)
  let compareError = $state('')
  let canvas: HTMLCanvasElement | undefined
  let controller: PlotController | null = null

  const labels = $derived(view?.classification.labels ?? [])
  const palette = $derived(categoryPalette(Math.max(labels.length, 1)))
  const shareRows = $derived(view ? sortBy(view.classification.per_sample, (row) => shareValue(row, sortKey), descending) : [])
  const counts = $derived(predCodes && labels.length ? countByCategory(predCodes, labels.length, selection) : null)
  const activeCounts = $derived(counts ? (selection.length > 0 ? counts.selected : counts.all) : null)
  const totalSelected = $derived.by(() => {
    if (!activeCounts) return view?.cells ?? 0
    let sum = 0
    for (let i = 0; i < activeCounts.length; i++) sum += activeCounts[i]
    return sum
  })
  const worstF1 = $derived(compare?.per_sample.length ? Math.min(...compare.per_sample.map((s) => s.macro_f1)) : null)

  function shareValue(row: BatchShareRow, key: string): number {
    if (key === 'cells' || key === 'mean_confidence') return row[key]
    return row.shares[Number(key.slice('share:'.length))] ?? 0
  }

  function sortOn(key: string) {
    descending = sortKey === key ? !descending : true
    sortKey = key
  }

  async function loadAll() {
    error = ''
    try {
      const v = await getJson<BatchClassificationView>(`${base}/view`)
      const [x, y, conf, marg] = (await Promise.all(['x', 'y', 'confidence', 'margin'].map((n) => column(base, n, 'float32', v.cells)))) as Float32Array[]
      predCodes = (await column(base, 'pred_class', 'uint16', v.cells)) as Uint16Array
      view = v
      frame = fitFrame(x, y)
      posTissue = applyFrame(frame, x, y)
      confValues = conf
      marginValues = marg
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    }
  }

  async function focus(index: number | null) {
    focused = index
    selection = []
    controller?.deselect()
    const s = index === null || !view ? null : view.samples[index]
    await controller?.isolate(s ? cellRange(s.offset, s.cells) : null)
  }

  async function runCompare(name: string) {
    compareObs = name
    compare = null
    compareError = ''
    if (!name) return
    try {
      compare = await fetchBatchCompare(batch.id, name)
    } catch (cause) {
      compareError = cause instanceof Error ? cause.message : String(cause)
    }
  }

  $effect(() => {
    if (!canvas) return
    controller = singleMap(canvas, (cells) => (selection = cells))
    const stopView = controller.onView((v, width, height) => (camera = { view: Array.from(v), width, height }))
    void loadAll()
    return () => {
      stopView()
      controller?.destroy()
      controller = null
    }
  })

  function clamp01(values: Float32Array): Float32Array {
    const out = new Float32Array(values.length)
    for (let i = 0; i < values.length; i++) {
      const v = values[i]
      out[i] = Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0
    }
    return out
  }

  async function resolveColour(): Promise<Colour | null> {
    if (!view) return null
    if (colourMode === 'pred_class' && predCodes) {
      return { kind: 'category', codes: predCodes, palette: categoryPalette(Math.max(labels.length, 1)) }
    }
    if (colourMode === 'confidence' && confValues) {
      return { kind: 'number', values: clamp01(confValues), scale: SEQUENTIAL }
    }
    if (colourMode === 'margin' && marginValues) {
      return { kind: 'number', values: clamp01(marginValues), scale: SEQUENTIAL }
    }
    if (colourMode.startsWith('prob:')) {
      const arr = (await column(base, colourMode, 'float32', view.cells)) as Float32Array
      return { kind: 'number', values: clamp01(arr), scale: SEQUENTIAL }
    }
    return null
  }

  async function redraw() {
    if (!controller || !posTissue) return
    const colour = await resolveColour()
    if (!colour) return
    await controller.draw(posTissue, colour)
  }

  async function handleDownloadArchive() {
    error = ''
    downloading = true
    try {
      await downloadAnnotated(`/api/batches/${batch.id}/archive.tar?kind=annotated`)
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    } finally {
      downloading = false
    }
  }

  $effect(() => {
    void posTissue
    void predCodes
    void confValues
    void marginValues
    void colourMode
    void redraw()
  })
</script>

<div class="space-y-4">
  <div class="flex flex-wrap items-center gap-3">
    <button type="button" class="btn" onclick={onBack}>← Runs</button>
    <h1 class="text-base font-semibold">Batch B{batch.id} · {batch.name} · classification</h1>
    <span class="text-xs text-muted-foreground">
      {view?.num_samples ?? batch.total_runs} samples · {view?.cells.toLocaleString() ?? '—'} cells
    </span>
    <div class="ml-auto flex flex-wrap items-center gap-2">
      <a class="btn" href={`/api/batches/${batch.id}/summary.csv`} download>
        <Download class="h-4 w-4" />
        Summary CSV
      </a>
      <a class="btn" href={`/api/batches/${batch.id}/table.csv`} download>
        <Download class="h-4 w-4" />
        Table CSV
      </a>
      <button type="button" class="btn" disabled={downloading} onclick={handleDownloadArchive}>
        <Download class="h-4 w-4" />
        {downloading ? 'Preparing archive…' : 'Archive'}
      </button>
    </div>
  </div>

  {#if error}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800" role="alert">{error}</div>
  {/if}

  <div class="card space-y-2 overflow-x-auto">
    <h2 class="text-sm font-semibold">Class shares of each sample</h2>
    <table class="w-full border-collapse text-xs" data-testid="share-table">
      <thead class="border-b border-border bg-muted/50">
        <tr>
          <th class="th">Sample</th>
          <th class="th cursor-pointer text-right" onclick={() => sortOn('cells')}>Cells</th>
          <th class="th">Class shares</th>
          {#each labels as label, k (label)}<th class="th cursor-pointer text-right" onclick={() => sortOn(`share:${k}`)}>{label}</th>{/each}
          <th class="th cursor-pointer text-right" onclick={() => sortOn('mean_confidence')}>Mean confidence</th>
        </tr>
      </thead>
      <tbody>
        {#each shareRows as row (row.run_id)}
          <tr class="cursor-pointer border-b border-border hover:bg-muted/30" onclick={() => focus(view?.samples.findIndex((s) => s.run_id === row.run_id) ?? null)}>
            <td class="td">{row.sample_name}</td>
            <td class="td text-right tabular-nums">{row.cells.toLocaleString()}</td>
            <td class="td"><div class="flex h-2 w-40 overflow-hidden rounded-full bg-border">{#each row.shares as share, k (k)}<div style:width="{share * 100}%" style:background={palette[k]}></div>{/each}</div></td>
            {#each row.shares as share, k (k)}<td class="td text-right tabular-nums">{(share * 100).toFixed(1)}%</td>{/each}
            <td class="td text-right tabular-nums">{row.mean_confidence.toFixed(2)}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>

  <div class="grid grid-cols-1 gap-5 lg:grid-cols-12">
    <div class="space-y-3 lg:col-span-8">
      <div class="flex flex-wrap items-center gap-3 text-sm">
        <span class="text-muted-foreground">Colour</span>
        <div class="inline-flex overflow-hidden rounded-md border border-border bg-white">
          {#each [
            { id: 'pred_class', label: 'Predicted class' },
            { id: 'confidence', label: 'Confidence' },
            { id: 'margin', label: 'Margin' },
          ] as opt (opt.id)}
            <button
              type="button"
              class={cn(
                'border-r border-border px-2.5 py-1 text-xs font-medium last:border-r-0',
                colourMode === opt.id ? 'bg-accent text-white' : 'text-muted-foreground hover:bg-muted',
              )}
              onclick={() => (colourMode = opt.id as ClassificationColorMode)}
            >
              {opt.label}
            </button>
          {/each}
          <button
            type="button"
            class={cn(
              'px-2.5 py-1 text-xs font-medium',
              colourMode.startsWith('prob:') ? 'bg-accent text-white' : 'text-muted-foreground hover:bg-muted',
            )}
            onclick={() => (colourMode = `prob:${probIndex}`)}
          >
            Class prob
          </button>
        </div>

        {#if colourMode.startsWith('prob:') && labels.length > 0}
          <select
            class="rounded-md border border-border bg-white px-2.5 py-1 text-xs"
            value={probIndex}
            onchange={(e) => {
              probIndex = Number((e.currentTarget as HTMLSelectElement).value)
              colourMode = `prob:${probIndex}`
            }}
          >
            {#each labels as lbl, idx (lbl)}
              <option value={idx}>{lbl}</option>
            {/each}
          </select>
        {/if}
        <span class="ml-auto text-xs text-muted-foreground">Lasso: drag with Shift.</span>
      </div>

      <div class="relative h-[480px] overflow-hidden rounded-lg border border-border bg-muted/40">
        <canvas bind:this={canvas} class="h-full w-full" data-testid="map-tissue"></canvas>
        {#if view}
          <TileOverlay samples={view.samples} pitch={view.tile_pitch} {frame} view={camera.view} width={camera.width}
            height={camera.height} {focused} onFocus={(index) => void focus(index)} />
        {/if}
        {#if focused !== null}
          <button type="button" class="absolute right-2 top-2 z-20 rounded-full border border-accent bg-white px-2.5 py-0.5 text-xs font-semibold text-accent"
            data-testid="all-tiles" onclick={() => focus(null)}>All {view?.samples.length} tiles</button>
        {/if}
      </div>
    </div>

    <div class="space-y-4 lg:col-span-4">
      <div class="card">
        <h2 class="text-sm font-semibold">
          Class distribution {selection.length > 0 ? `(lasso: ${selection.length})` : ''}
        </h2>
        <table class="mt-2 w-full border-collapse text-xs">
          <thead>
            <tr class="border-b border-border text-left text-muted-foreground">
              <th class="py-1">Class</th>
              <th class="py-1 text-right">Cells</th>
              <th class="py-1 text-right">Share</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-border">
            {#each labels as lbl, idx (lbl)}
              {@const count = activeCounts ? activeCounts[idx] : 0}
              {@const pct = totalSelected > 0 ? (100 * count) / totalSelected : 0}
              <tr>
                <td class="py-1.5">
                  <span class="inline-flex items-center gap-1.5">
                    <span class="inline-block h-2.5 w-2.5 rounded-full" style="background:{palette[idx]}"></span>
                    <span>{lbl}</span>
                  </span>
                </td>
                <td class="py-1.5 text-right font-mono">{count.toLocaleString()}</td>
                <td class="py-1.5 text-right font-mono">{pct.toFixed(1)}%</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>

      <div class="card space-y-3" data-testid="batch-compare">
        <label for="batch-compare-obs" class="text-sm font-semibold">Compare against ground-truth obs</label>
        <select id="batch-compare-obs" class="w-full rounded-md border border-border bg-white px-2.5 py-1 text-xs" value={compareObs}
          onchange={(e) => void runCompare(e.currentTarget.value)}>
          <option value="">Select a column of obs</option>
          {#each view?.obs_candidates ?? [] as c (c.name)}<option value={c.name}>{c.name} ({c.samples_with_column}/{view?.num_samples} samples)</option>{/each}
        </select>
        {#if compareError}<p class="text-xs text-red-700">{compareError}</p>{/if}
        {#if compare}
          <p class="text-xs">Pooled: accuracy {(compare.accuracy * 100).toFixed(1)}% · macro F1 {(compare.macro_f1 * 100).toFixed(1)}% ·
            {compare.evaluated_samples} samples{compare.skipped_samples.length ? ` · skipped (no column): ${compare.skipped_samples.join(', ')}` : ''}</p>
          <div class="overflow-x-auto">
            <table class="w-full border-collapse text-[11px]" data-testid="pooled-matrix">
              <thead>
                <tr class="border-b border-border text-muted-foreground">
                  <th class="p-1 text-left">True \ Pred</th>
                  {#each compare.labels as lbl (lbl)}
                    <th class="p-1 text-right">{lbl}</th>
                  {/each}
                </tr>
              </thead>
              <tbody class="divide-y divide-border font-mono">
                {#each compare.labels as rowLbl, rIdx (rowLbl)}
                  <tr>
                    <td class="p-1 font-sans font-medium">{rowLbl}</td>
                    {#each compare.matrix[rIdx] as val, cIdx (cIdx)}
                      <td class={cn('p-1 text-right', rIdx === cIdx ? 'bg-emerald-50 font-semibold' : '')}>{val}</td>
                    {/each}
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
          <table class="w-full border-collapse text-xs">
            <thead><tr><th class="th">Sample</th><th class="th text-right">Cells</th><th class="th text-right">Accuracy</th><th class="th text-right">Macro F1</th></tr></thead>
            <tbody>
              {#each compare.per_sample as s (s.run_id)}
                <tr class={cn('border-b border-border', s.macro_f1 === worstF1 && compare.per_sample.length > 1 && 'bg-amber-50')}>
                  <td class="td">{s.sample_name}</td><td class="td text-right tabular-nums">{s.cells.toLocaleString()}</td>
                  <td class="td text-right tabular-nums">{(s.accuracy * 100).toFixed(1)}%</td><td class="td text-right tabular-nums">{(s.macro_f1 * 100).toFixed(1)}%</td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
      </div>
    </div>
  </div>
</div>
