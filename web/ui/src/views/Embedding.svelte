<script lang="ts">
  import { Download, RefreshCw } from 'lucide-svelte'
  import { column, downloadAnnotated, getJson, sendOrPoll } from '../lib/api'
  import { categoryPalette, SEQUENTIAL } from '../lib/colors'
  import { countByCategory, fit, linkedMaps, type Colour } from '../lib/maps'
  import type { Run, RunView } from '../lib/types'
  import { cn, formatBytes } from '../lib/utils'

  interface Props {
    run: Run
    onBack: () => void
  }

  let { run, onBack }: Props = $props()

  let view = $state<RunView | null>(null)
  let error = $state('')
  let colourMode = $state<'cluster' | 'obs' | 'gene'>('cluster')
  let layoutMode = $state<'umap' | 'pca'>('umap')
  let selectedObs = $state('')
  let selectedGene = $state('')
  let resolution = $state('1.0')
  let recomputing = $state(false)
  let downloading = $state(false)

  let selection = $state<number[]>([])
  let clusterCodes = $state<Uint16Array | null>(null)
  let clusterCategories = $state<string[]>([])

  let tissueCanvas: HTMLCanvasElement | undefined
  let layoutCanvas: HTMLCanvasElement | undefined
  let controller: ReturnType<typeof linkedMaps> | null = null

  let posTissue = $state<[Float32Array, Float32Array] | null>(null)
  let posUmap = $state<[Float32Array, Float32Array] | null>(null)
  let posPca = $state<[Float32Array, Float32Array] | null>(null)

  const obsColumns = $derived((view?.columns ?? []).filter((c) => c.name.startsWith('obs:')))
  const counts = $derived(
    clusterCodes && clusterCategories.length
      ? countByCategory(clusterCodes, clusterCategories.length, selection)
      : null,
  )
  const palette = $derived(categoryPalette(Math.max(clusterCategories.length, 1)))

  function normalizeUnit(values: Float32Array): Float32Array {
    let min = Infinity
    let max = -Infinity
    for (let i = 0; i < values.length; i++) {
      if (Number.isFinite(values[i])) {
        if (values[i] < min) min = values[i]
        if (values[i] > max) max = values[i]
      }
    }
    const span = max - min > 1e-9 ? max - min : 1
    const out = new Float32Array(values.length)
    for (let i = 0; i < values.length; i++) {
      out[i] = Number.isFinite(values[i]) ? (values[i] - min) / span : 0
    }
    return out
  }

  async function resolveColour(): Promise<Colour | null> {
    if (!view) return null
    if (colourMode === 'cluster' && clusterCodes) {
      return { kind: 'category', codes: clusterCodes, palette: categoryPalette(clusterCategories.length) }
    }
    if (colourMode === 'obs' && selectedObs) {
      const colMeta = obsColumns.find((c) => c.name === selectedObs)
      if (!colMeta) return null
      const arr = await column(`/runs/${run.id}`, selectedObs, colMeta.dtype, view.cells)
      if (colMeta.kind === 'category') {
        return {
          kind: 'category',
          codes: arr as Uint16Array,
          palette: categoryPalette(colMeta.categories?.length ?? 8),
        }
      }
      return { kind: 'number', values: normalizeUnit(arr as Float32Array), scale: SEQUENTIAL }
    }
    if (colourMode === 'gene' && selectedGene) {
      const arr = (await column(`/runs/${run.id}`, `gene:${selectedGene}`, 'float32', view.cells)) as Float32Array
      return { kind: 'number', values: normalizeUnit(arr), scale: SEQUENTIAL }
    }
    return null
  }

  async function redraw() {
    if (!controller || !posTissue) return
    const right = layoutMode === 'umap' ? posUmap : posPca
    if (!right) return
    const colour = await resolveColour()
    if (!colour) return
    await controller.draw([posTissue, right], colour)
  }

  async function loadAll() {
    error = ''
    try {
      const v = await getJson<RunView>(`/runs/${run.id}/view`)
      view = v
      resolution = String(v.clusters?.resolution ?? 1.0)
      const clusterMeta = v.columns.find((c) => c.name === 'cluster')
      clusterCategories = clusterMeta?.categories ?? []
      if (!selectedObs && v.columns.some((c) => c.name.startsWith('obs:'))) {
        selectedObs = v.columns.find((c) => c.name.startsWith('obs:'))?.name ?? ''
      }
      if (!selectedGene && v.genes.length > 0) {
        selectedGene = v.genes[0].id
      }
      const [x, y, u1, u2, p1, p2, cl] = await Promise.all([
        column(`/runs/${run.id}`, 'x', 'float32', v.cells),
        column(`/runs/${run.id}`, 'y', 'float32', v.cells),
        column(`/runs/${run.id}`, 'umap_1', 'float32', v.cells),
        column(`/runs/${run.id}`, 'umap_2', 'float32', v.cells),
        column(`/runs/${run.id}`, 'pca_1', 'float32', v.cells),
        column(`/runs/${run.id}`, 'pca_2', 'float32', v.cells),
        column(`/runs/${run.id}`, 'cluster', 'uint16', v.cells),
      ])
      posTissue = fit(x as Float32Array, y as Float32Array)
      posUmap = fit(u1 as Float32Array, u2 as Float32Array)
      posPca = fit(p1 as Float32Array, p2 as Float32Array)
      clusterCodes = cl as Uint16Array
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    }
  }

  async function recomputeClusters() {
    if (!view) return
    const value = Number(resolution)
    if (!Number.isFinite(value) || value < 0.1 || value > 5) {
      error = 'Resolution must be between 0.1 and 5'
      return
    }
    error = ''
    recomputing = true
    try {
      await sendOrPoll('POST', `/runs/${run.id}/clusters`, { resolution: value })
      const v = await getJson<RunView>(`/runs/${run.id}/view`)
      view = v
      const clusterMeta = v.columns.find((c) => c.name === 'cluster')
      clusterCategories = clusterMeta?.categories ?? []
      clusterCodes = (await column(`/runs/${run.id}`, 'cluster', 'uint16', v.cells)) as Uint16Array
      await redraw()
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    } finally {
      recomputing = false
    }
  }

  async function handleDownloadAnnotated() {
    error = ''
    downloading = true
    try {
      await downloadAnnotated(`/api/runs/${run.id}/download`)
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    } finally {
      downloading = false
    }
  }

  function savePng(index: 0 | 1, label: string) {
    if (!controller) return
    const url = controller.png(index)
    const a = document.createElement('a')
    a.href = url
    a.download = `run-${run.id}-${label}.png`
    a.click()
  }

  function downloadSelectionCsv() {
    if (!clusterCodes) return
    const lines = ['cell_index,cluster', ...selection.map((idx) => `${idx},${clusterCodes![idx]}`)]
    const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `run-${run.id}-selection.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  $effect(() => {
    if (tissueCanvas && layoutCanvas) {
      controller = linkedMaps([tissueCanvas, layoutCanvas], (cells) => {
        selection = cells
      })
      void loadAll()
      const onKey = (e: KeyboardEvent) => {
        if (e.key === 'Escape') controller?.clearSelection()
      }
      window.addEventListener('keydown', onKey)
      return () => {
        window.removeEventListener('keydown', onKey)
        controller?.destroy()
        controller = null
      }
    }
  })

  $effect(() => {
    void posTissue
    void posUmap
    void posPca
    void clusterCodes
    void colourMode
    void layoutMode
    void selectedObs
    void selectedGene
    void redraw()
  })
</script>

<div class="space-y-4">
  <div class="flex flex-wrap items-center gap-3">
    <button type="button" class="btn" onclick={onBack}>← Runs</button>
    <h1 class="text-base font-semibold">Run {run.id} · embedding</h1>
    <span class="badge bg-emerald-100 font-semibold text-emerald-800">{run.state}</span>
    <span class="text-xs text-muted-foreground">
      {run.sample_name ?? run.sample_id} · {run.cells?.toLocaleString() ?? view?.cells.toLocaleString() ?? '—'} cells
      {#if run.request_seconds != null}· request {Math.round(run.request_seconds)} s{/if}
      {#if run.derive_seconds != null}· derive {Math.round(run.derive_seconds)} s{/if}
    </span>
    <div class="ml-auto flex flex-wrap items-center gap-2">
      <a class="btn" href={`/api/runs/${run.id}/output`} download>
        <Download class="h-4 w-4" />
        Output (.npy, {formatBytes(run.output_bytes)})
      </a>
      <button type="button" class="btn" disabled={downloading} onclick={handleDownloadAnnotated}>
        <Download class="h-4 w-4" />
        {downloading ? 'Preparing h5ad…' : 'Annotated h5ad'}
      </button>
      <a class="btn" href={`/api/runs/${run.id}/table.csv`} download>
        <Download class="h-4 w-4" />
        Table (CSV)
      </a>
    </div>
  </div>

  {#if error}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800" role="alert">
      {error}
    </div>
  {/if}

  <div class="grid grid-cols-1 gap-5 lg:grid-cols-12">
    <div class="space-y-3 lg:col-span-9">
      <div class="flex flex-wrap items-center gap-3 text-sm">
        <span class="text-muted-foreground">Colour</span>
        <div class="inline-flex overflow-hidden rounded-md border border-border bg-white">
          {#each [
            { id: 'cluster', label: 'Cluster' },
            { id: 'obs', label: 'Column of obs' },
            { id: 'gene', label: 'Gene' },
          ] as opt (opt.id)}
            <button
              type="button"
              class={cn(
                'border-r border-border px-2.5 py-1 text-xs font-medium last:border-r-0',
                colourMode === opt.id ? 'bg-accent text-white' : 'text-muted-foreground hover:bg-muted',
              )}
              onclick={() => (colourMode = opt.id as 'cluster' | 'obs' | 'gene')}
            >
              {opt.label}
            </button>
          {/each}
        </div>

        {#if colourMode === 'obs'}
          <select bind:value={selectedObs} class="rounded-md border border-border bg-white px-2.5 py-1 text-xs">
            {#each obsColumns as col (col.name)}
              <option value={col.name}>{col.name.replace(/^obs:/, '')}</option>
            {/each}
          </select>
        {:else if colourMode === 'gene'}
          <select bind:value={selectedGene} class="rounded-md border border-border bg-white px-2.5 py-1 font-mono text-xs">
            {#each view?.genes ?? [] as g (g.id)}
              <option value={g.id}>{g.symbol ? `${g.symbol} (${g.id})` : g.id}</option>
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

        <span class="ml-auto text-xs text-muted-foreground">Lasso: drag with Shift. Clear: Esc.</span>
      </div>

      <div class="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div class="relative h-[440px] overflow-hidden rounded-lg border border-border bg-muted/40">
          <span class="pointer-events-none absolute left-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs font-semibold">
            Tissue
          </span>
          <button
            type="button"
            class="absolute right-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs text-muted-foreground hover:bg-muted"
            onclick={() => savePng(0, 'tissue')}
          >
            Save PNG
          </button>
          <canvas bind:this={tissueCanvas} class="h-full w-full" data-testid="map-tissue"></canvas>
        </div>

        <div class="relative h-[440px] overflow-hidden rounded-lg border border-border bg-muted/40">
          <span class="pointer-events-none absolute left-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs font-semibold">
            Embedding, {layoutMode.toUpperCase()}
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
    </div>

    <div class="space-y-4 lg:col-span-3">
      <div class="card space-y-3">
        <h2 class="text-sm font-semibold">Clusters</h2>
        <div class="flex items-center gap-2">
          <label for="cluster-res" class="text-xs text-muted-foreground">Resolution</label>
          <input
            id="cluster-res"
            type="text"
            bind:value={resolution}
            class="w-16 rounded-md border border-border px-2 py-1 text-xs"
          />
          <button type="button" class="btn px-2.5 py-1 text-xs" disabled={recomputing} onclick={recomputeClusters}>
            <RefreshCw class="h-3.5 w-3.5" />
            {recomputing ? 'Computing…' : 'Compute again'}
          </button>
        </div>
        {#if view?.clusters}
          <p class="text-xs text-muted-foreground">Leiden · {view.clusters.count} clusters</p>
        {/if}

        <div class="max-h-64 space-y-1 overflow-y-auto text-xs">
          {#each clusterCategories as label, idx (label)}
            <div class="flex items-center gap-2">
              <span class="inline-block h-3 w-3 shrink-0 rounded-sm" style:background={palette[idx]}></span>
              <span>{label}</span>
              <span class="ml-auto tabular-nums text-muted-foreground">
                {counts ? counts.all[idx].toLocaleString() : '—'} · {counts ? counts.selected[idx].toLocaleString() : 0}
              </span>
            </div>
          {/each}
        </div>
        <p class="text-xs text-muted-foreground">Cells of the cluster · cells in the selection</p>
      </div>

      <div class="card space-y-2">
        <h2 class="text-sm font-semibold">Selection</h2>
        <p class="text-sm tabular-nums" data-testid="selection-count">
          {selection.length.toLocaleString()} of {(view?.cells ?? run.cells ?? 0).toLocaleString()} cells
        </p>
        <button
          type="button"
          class="btn text-xs"
          disabled={selection.length === 0}
          onclick={downloadSelectionCsv}
        >
          <Download class="h-3.5 w-3.5" />
          Selection (CSV)
        </button>
      </div>
    </div>
  </div>
</div>
