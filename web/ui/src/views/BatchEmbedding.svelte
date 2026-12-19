<script lang="ts">
  import { Download, RefreshCw } from 'lucide-svelte'
  import { column, downloadAnnotated, getJson, sendOrPoll } from '../lib/api'
  import { categoryPalette, SEQUENTIAL } from '../lib/colors'
  import { clusterRows, downloadText, selectionCsv } from '../lib/cohort'
  import {
    applyFrame, binned, cellRange, fit, fitFrame, focusMask, IDENTITY_VIEW, linkedMaps, paletteWithMissing, scopeTo,
    type Colour, type Frame,
  } from '../lib/maps'
  import type { Batch, BatchEmbeddingView } from '../lib/types'
  import { cn } from '../lib/utils'
  import TileOverlay from './TileOverlay.svelte'

  interface Props {
    batch: Batch
    onBack: () => void
    onFitClassifier?: (batchId: number) => void // opens NewTrainingJob.svelte bound to the batch
  }

  let { batch, onBack, onFitClassifier }: Props = $props()
  const base = $derived(`/batches/${batch.id}`)

  let view = $state<BatchEmbeddingView | null>(null)
  let error = $state('')
  let colourMode = $state<'cluster' | 'sample' | 'obs' | 'gene'>('cluster')
  let layoutMode = $state<'umap' | 'pca'>('umap')
  let selectedObs = $state('')
  let selectedGene = $state('')
  let resolution = $state('1.0')
  let recomputing = $state(false)
  let downloading = $state(false)
  let focused = $state<number | null>(null) // the index of the focused slide in view.samples
  let selection = $state<number[]>([])
  let frame = $state<Frame | null>(null)
  let camera = $state<{ view: ArrayLike<number>; width: number; height: number }>({ view: IDENTITY_VIEW, width: 0, height: 0 })
  let posTissue = $state<[Float32Array, Float32Array] | null>(null)
  let posUmap = $state<[Float32Array, Float32Array] | null>(null)
  let posPca = $state<[Float32Array, Float32Array] | null>(null)
  let clusterCodes = $state<Uint16Array | null>(null)
  let sampleCodes = $state<Uint16Array | null>(null)
  let drawToken = 0

  let tissueCanvas: HTMLCanvasElement | undefined
  let layoutCanvas: HTMLCanvasElement | undefined
  let controller: ReturnType<typeof linkedMaps> | null = null

  const focusedSample = $derived(view && focused !== null ? (view.samples[focused] ?? null) : null)
  const obsColumns = $derived((view?.columns ?? []).filter((c) => c.name.startsWith('obs:')))
  const clusters = $derived(view ? clusterRows(view) : [])
  const clusterPalette = $derived(categoryPalette(Math.max(clusters.length, 1)))
  const samplePalette = $derived(categoryPalette(Math.max(view?.samples.length ?? 1, 1)))

  async function loadAll() {
    error = ''
    try {
      const v = await getJson<BatchEmbeddingView>(`${base}/view`)
      const floats = ['x', 'y', 'umap_1', 'umap_2', 'pca_1', 'pca_2'].map((name) => column(base, name, 'float32', v.cells))
      const codes = ['cluster', 'sample'].map((name) => column(base, name, 'uint16', v.cells))
      const [x, y, u1, u2, p1, p2] = (await Promise.all(floats)) as Float32Array[]
      const [cl, sm] = (await Promise.all(codes)) as Uint16Array[]
      view = v
      resolution = String(v.clusters.resolution)
      if (!selectedObs) selectedObs = v.columns.find((c) => c.name.startsWith('obs:'))?.name ?? ''
      if (!selectedGene) selectedGene = v.genes[0]?.id ?? ''
      frame = fitFrame(x, y)
      posTissue = applyFrame(frame, x, y)
      posUmap = fit(u1, u2)
      posPca = fit(p1, p2)
      clusterCodes = cl
      sampleCodes = sm
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    }
  }

  async function resolveColour(): Promise<Colour | null> {
    if (!view) return null
    if (colourMode === 'cluster' && clusterCodes) return { kind: 'category', codes: clusterCodes, palette: clusterPalette }
    if (colourMode === 'sample' && sampleCodes) return { kind: 'category', codes: sampleCodes, palette: samplePalette }
    if (colourMode === 'obs' && selectedObs) {
      const meta = obsColumns.find((c) => c.name === selectedObs)
      if (!meta) return null
      const values = await column(base, meta.name, meta.dtype, view.cells)
      return meta.kind === 'category'
        ? { kind: 'category', codes: values as Uint16Array, palette: paletteWithMissing(meta.categories ?? []) }
        : binned(values as Float32Array, SEQUENTIAL)
    }
    if (colourMode === 'gene' && selectedGene) {
      // NaN for a slide whose panel lacks the gene: the colour of a missing value (open question 38).
      return binned((await column(base, `gene:${selectedGene}`, 'float32', view.cells)) as Float32Array, SEQUENTIAL)
    }
    return null
  }

  async function redraw() {
    if (!controller || !posTissue || !view) return
    const token = ++drawToken
    const right = layoutMode === 'umap' ? posUmap : posPca
    const s = focusedSample
    try {
      const colour = await resolveColour()
      if (!colour || !right || token !== drawToken || !controller) return
      // The tissue canvas shows only the focused slide. The Joint UMAP/PCA keeps the cohort and dims it.
      await controller.draw([posTissue, right], colour, [null, s ? focusMask(view.cells, s.offset, s.cells) : null])
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    }
  }

  // Focus 1 slide: the tissue canvas shows only it, the Joint UMAP/PCA dims the other slides, and the lasso keeps
  // only the cells of the focused slide (open questions 17 and 23). null is the All M tiles mode.
  async function focus(index: number | null) {
    focused = index
    controller?.clearSelection()
    const s = index === null || !view ? null : view.samples[index]
    await controller?.isolate(0, s ? cellRange(s.offset, s.cells) : null)
    await redraw()
  }

  function scope(cells: number[]): number[] {
    const s = focusedSample
    return s ? scopeTo(cells, s.offset, s.cells) : cells
  }

  async function recomputeClusters() {
    const value = Number(resolution)
    if (!view || !Number.isFinite(value) || value < 0.1 || value > 5) {
      error = 'Resolution must be between 0.1 and 5'
      return
    }
    error = ''
    recomputing = true
    try {
      await sendOrPoll('POST', `${base}/clusters`, { resolution: value })
      const v = await getJson<BatchEmbeddingView>(`${base}/view`)
      clusterCodes = (await column(base, 'cluster', 'uint16', v.cells)) as Uint16Array
      view = v
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    } finally {
      recomputing = false
    }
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

  function savePng(index: 0 | 1, label: string) {
    if (!controller) return
    const a = document.createElement('a')
    a.href = controller.png(index)
    a.download = `batch-${batch.id}-${label}.png`
    a.click()
  }

  function saveSelection() {
    if (!view || !sampleCodes || !clusterCodes) return
    const codes = clusterCodes
    const labels = clusters.map((row) => row.label)
    const value = (cell: number) => labels[codes[cell]] ?? String(codes[cell])
    downloadText(`batch-${batch.id}-selection.csv`, selectionCsv(view, sampleCodes, selection, { name: 'cluster', value }))
  }

  $effect(() => {
    if (!tissueCanvas || !layoutCanvas) return
    controller = linkedMaps([tissueCanvas, layoutCanvas], (cells) => (selection = cells), scope)
    // regl-scatterplot changes its view matrix in place, so the copy makes a new value for Svelte.
    const stopView = controller.onView(0, (v, width, height) => (camera = { view: Array.from(v), width, height }))
    void loadAll()
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && controller?.clearSelection()
    window.addEventListener('keydown', onKey)
    return () => {
      stopView()
      window.removeEventListener('keydown', onKey)
      controller?.destroy()
      controller = null
    }
  })

  $effect(() => {
    void [posTissue, posUmap, posPca, clusterCodes, sampleCodes, colourMode, layoutMode, selectedObs, selectedGene]
    void redraw()
  })
</script>

<div class="space-y-4">
  <div class="flex flex-wrap items-center gap-3">
    <button type="button" class="btn" onclick={onBack}>← Runs</button>
    <h1 class="text-base font-semibold">Batch B{batch.id} · {batch.name} · embedding</h1>
    <span class="text-xs text-muted-foreground">
      {view?.num_samples ?? batch.total_runs} samples · {view?.cells.toLocaleString() ?? '—'} cells
      {#if view?.subsampled_from}· layout fitted on landmarks of {view.subsampled_from.toLocaleString()} cells{/if}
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
  {#if error}<div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800" role="alert">{error}</div>{/if}

  <div class="flex flex-wrap items-center gap-3 text-sm">
    <span class="text-muted-foreground">Colour</span>
    <div class="inline-flex overflow-hidden rounded-md border border-border bg-white">
      {#each [['cluster', 'Joint cluster'], ['sample', 'Sample'], ['obs', 'Column of obs'], ['gene', 'Gene']] as [id, label] (id)}
        <button type="button" onclick={() => (colourMode = id as typeof colourMode)}
          class={cn('border-r border-border px-2.5 py-1 text-xs font-medium last:border-r-0', colourMode === id ? 'bg-accent text-white' : 'text-muted-foreground hover:bg-muted')}>
          {label}
        </button>
      {/each}
    </div>
    {#if colourMode === 'obs'}
      <select bind:value={selectedObs} class="rounded-md border border-border bg-white px-2.5 py-1 text-xs">
        {#each obsColumns as col (col.name)}<option value={col.name}>{col.name.replace(/^obs:/, '')}</option>{/each}
      </select>
    {:else if colourMode === 'gene'}
      <select bind:value={selectedGene} class="rounded-md border border-border bg-white px-2.5 py-1 font-mono text-xs" data-testid="gene-select">
        {#each view?.genes ?? [] as g (g.id)}
          <option value={g.id}>{g.symbol ?? g.id} ({g.samples_present}/{view?.num_samples} samples)</option>
        {/each}
      </select>
    {/if}
    <span class="ml-2 text-muted-foreground">Layout</span>
    <div class="inline-flex overflow-hidden rounded-md border border-border bg-white">
      <button
        type="button"
        class={cn(
          'border-r border-border px-2.5 py-1 text-xs font-medium',
          layoutMode === 'umap' ? 'bg-accent text-white' : 'text-muted-foreground hover:bg-muted',
        )}
        onclick={() => (layoutMode = 'umap')}
      >
        UMAP
      </button>
      <button
        type="button"
        class={cn(
          'px-2.5 py-1 text-xs font-medium',
          layoutMode === 'pca' ? 'bg-accent text-white' : 'text-muted-foreground hover:bg-muted',
        )}
        onclick={() => (layoutMode = 'pca')}
      >
        PCA
      </button>
    </div>
    <span class="ml-2 text-muted-foreground">Tissue</span>
    <select class="rounded-md border border-border bg-white px-2.5 py-1 text-xs" data-testid="tissue-focus" value={focused ?? ''}
      onchange={(e) => void focus(e.currentTarget.value === '' ? null : Number(e.currentTarget.value))}>
      <option value="">All {view?.samples.length ?? 0} tiles</option>
      {#each view?.samples ?? [] as s, idx (s.run_id)}<option value={idx}>{s.sample_name}</option>{/each}
    </select>
    {#if focused !== null}
      <button type="button" class="rounded-full border border-accent bg-accent/10 px-2.5 py-0.5 text-xs font-semibold text-accent"
        data-testid="all-tiles" onclick={() => focus(null)}>All {view?.samples.length} tiles</button>
    {/if}
    <span class="ml-auto text-xs text-muted-foreground">Lasso: drag with Shift. Clear: Esc.</span>
  </div>

  <div class="grid grid-cols-1 gap-4 md:grid-cols-2">
    <div class="relative h-[440px] overflow-hidden rounded-lg border border-border bg-muted/40">
      <button
        type="button"
        class="absolute right-2 top-2 z-20 rounded border border-border bg-white/90 px-2 py-0.5 text-xs text-muted-foreground hover:bg-muted"
        onclick={() => savePng(0, 'tissue')}
      >
        Save PNG
      </button>
      <canvas bind:this={tissueCanvas} class="h-full w-full" data-testid="map-tissue"></canvas>
      {#if view}
        <TileOverlay samples={view.samples} pitch={view.tile_pitch} {frame} view={camera.view} width={camera.width}
          height={camera.height} {focused} onFocus={(index) => void focus(index)} />
      {/if}
    </div>
    <div class="relative h-[440px] overflow-hidden rounded-lg border border-border bg-muted/40">
      <span class="pointer-events-none absolute left-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs font-semibold">
        Joint {layoutMode.toUpperCase()}{focusedSample ? ` · ${focusedSample.sample_name} in front` : ''}
      </span>
      <button
        type="button"
        class="absolute right-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs text-muted-foreground hover:bg-muted"
        onclick={() => savePng(1, layoutMode)}
      >
        Save PNG
      </button>
      <canvas bind:this={layoutCanvas} class="h-full w-full" data-testid="map-layout"></canvas>
    </div>
  </div>
  <div class="grid grid-cols-1 gap-5 lg:grid-cols-12">
    <div class="card space-y-3 lg:col-span-8" data-testid="cluster-sample-table">
      <div class="flex flex-wrap items-center gap-2">
        <h2 class="text-sm font-semibold">Cluster x Sample</h2>
        {#if view}<span class="text-xs text-muted-foreground">{view.clusters.method} · {view.clusters.count} clusters</span>{/if}
        <label for="batch-res" class="ml-auto text-xs text-muted-foreground">Resolution</label>
        <input id="batch-res" type="text" bind:value={resolution} class="w-16 rounded-md border border-border px-2 py-1 text-xs" />
        <button type="button" class="btn px-2.5 py-1 text-xs" disabled={recomputing} onclick={recomputeClusters}>
          <RefreshCw class="h-3.5 w-3.5" />
          {recomputing ? 'Computing…' : 'Compute again'}
        </button>
      </div>
      <table class="w-full border-collapse text-xs">
        <thead class="border-b border-border bg-muted/50">
          <tr><th class="th">Cluster</th><th class="th text-right">Cells</th><th class="th text-right">Samples</th>
            <th class="th">Cells of each sample</th><th class="th text-right" title="0: 1 slide. 1: an equal mix of the slides.">Mix H</th></tr>
        </thead>
        <tbody>
          {#each clusters as row, k (k)}
            <tr class="border-b border-border last:border-0">
              <td class="td"><span class="mr-1.5 inline-block h-3 w-3 rounded-sm align-middle" style:background={clusterPalette[k]}></span>{row.label}</td>
              <td class="td text-right tabular-nums">{row.total.toLocaleString()}</td>
              <td class="td text-right tabular-nums">{row.samples}/{row.counts.length}</td>
              <td class="td">
                <div class="flex h-2 w-40 overflow-hidden rounded-full bg-border">
                  {#each row.counts as n, m (m)}
                    {#if n > 0}<div style:width="{(n / Math.max(row.total, 1)) * 100}%" style:background={samplePalette[m]} title="{view?.samples[m]?.sample_name}: {n}"></div>{/if}
                  {/each}
                </div>
              </td>
              <td class="td text-right tabular-nums">{row.entropy.toFixed(2)}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>

    <div class="space-y-4 lg:col-span-4">
      <div class="card space-y-2">
        <h2 class="text-sm font-semibold">Selection</h2>
        <p class="text-sm tabular-nums" data-testid="selection-count">
          {selection.length.toLocaleString()} of {(view?.cells ?? 0).toLocaleString()} cells{focusedSample ? ` of ${focusedSample.sample_name}` : ''}
        </p>
        <button type="button" class="btn text-xs" disabled={selection.length === 0} onclick={saveSelection}>
          <Download class="h-3.5 w-3.5" />
          Selection (CSV)
        </button>
      </div>
      {#if batch.arguments.with_centre_cells === 'false' && onFitClassifier}
        <div class="card space-y-2">
          <h2 class="text-sm font-semibold">Classifier</h2>
          <p class="text-xs text-muted-foreground">Fit a CPU classifier on the embeddings of each slide, with slide-grouped validation.</p>
          <button type="button" class="btn btn-accent text-xs" data-testid="fit-classifier" onclick={() => onFitClassifier(batch.id)}>
            Fit classifier on batch
          </button>
        </div>
      {/if}
    </div>
  </div>
</div>
