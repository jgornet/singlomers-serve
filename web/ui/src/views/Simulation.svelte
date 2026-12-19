<script lang="ts">
  import { ChevronLeft, ChevronRight, Download, Pause, Play } from 'lucide-svelte'
  import { column, downloadAnnotated, getJson } from '../lib/api'
  import { formatClampToken } from '../lib/clamps'
  import { DIVERGING, SEQUENTIAL } from '../lib/colors'
  import { fit, singleMap, type PlotController } from '../lib/maps'
  import { difference, histogram2d, sortGenes, unit, type GeneRow } from '../lib/simulation'
  import type { Run, RunView } from '../lib/types'
  import { cn, formatBytes } from '../lib/utils'

  interface Props {
    run: Run
    onBack: () => void
  }

  let { run, onBack }: Props = $props()

  let view = $state<RunView | null>(null)
  let error = $state('')
  let downloading = $state(false)
  let query = $state('')
  let sortKey = $state<'model' | 'baseline' | 'gain'>('model')
  let descending = $state(true)
  let selectedGeneId = $state('')
  let selectedStep = $state(1)
  let playing = $state(false)
  let drawToken = 0

  let exprLimit = $state(1)
  let diffLimit = $state(1)
  let histBins = $state<Uint32Array>(new Uint32Array(0))
  const BINS = 32

  let measuredCanvas: HTMLCanvasElement | undefined
  let simulatedCanvas: HTMLCanvasElement | undefined
  let diffCanvas: HTMLCanvasElement | undefined
  let plots: [PlotController, PlotController, PlotController] | null = null
  let posTissue = $state<[Float32Array, Float32Array] | null>(null)

  const numSteps = $derived(view?.num_steps ?? 1)
  const activeStepInfo = $derived(view?.steps?.find((s) => s.step === selectedStep) ?? null)
  const activeScores = $derived(activeStepInfo?.scores ?? view?.scores ?? null)
  const activeGeneModelR = $derived(activeStepInfo?.gene_r?.model ?? view?.gene_r?.model ?? [])
  const clampedById = $derived(new Map((view?.clamps ?? []).map((c) => [c.id, c])))

  const allGenes = $derived<GeneRow[]>(
    (view?.genes ?? []).map((g, i) => ({
      id: g.id,
      symbol: g.symbol,
      model: activeGeneModelR[i] ?? null,
      baseline: view?.gene_r?.baseline?.[i] ?? null,
      mean: view?.gene_r?.mean?.[i] ?? null,
    })),
  )

  const filteredGenes = $derived.by(() => {
    const q = query.trim().toLowerCase()
    const base = q
      ? allGenes.filter((g) => g.id.toLowerCase().includes(q) || (g.symbol ?? '').toLowerCase().includes(q))
      : allGenes
    return sortGenes(base, sortKey, descending)
  })

  const currentGene = $derived(allGenes.find((g) => g.id === selectedGeneId) ?? filteredGenes[0] ?? null)

  function toggleSort(key: 'model' | 'baseline' | 'gain') {
    if (sortKey === key) descending = !descending
    else {
      sortKey = key
      descending = true
    }
  }

  function fmtScore(value: number | null | undefined): string {
    return value == null || !Number.isFinite(value) ? '—' : value.toFixed(2)
  }

  async function drawGene(geneId: string, step: number) {
    if (!view || !plots || !posTissue || !geneId) return
    const token = ++drawToken
    error = ''
    try {
      const simCol = (view.num_steps ?? 1) > 1 ? `sim:step:${step}:${geneId}` : `sim:${geneId}`
      const [measured, simulated] = (await Promise.all([
        column(`/runs/${run.id}`, `gene:${geneId}`, 'float32', view.cells),
        column(`/runs/${run.id}`, simCol, 'float32', view.cells),
      ])) as [Float32Array, Float32Array]
      if (token !== drawToken || !plots || !posTissue) return
      let top = 0
      for (let i = 0; i < measured.length; i++) {
        if (measured[i] > top) top = measured[i]
        if (simulated[i] > top) top = simulated[i]
      }
      exprLimit = top > 0 ? top : 1
      const diff = difference(simulated, measured)
      diffLimit = diff.limit
      histBins = histogram2d(measured, simulated, exprLimit, BINS)

      await Promise.all([
        plots[0].draw(posTissue, { kind: 'number', values: unit(measured, exprLimit), scale: SEQUENTIAL }),
        plots[1].draw(posTissue, { kind: 'number', values: unit(simulated, exprLimit), scale: SEQUENTIAL }),
        plots[2].draw(posTissue, { kind: 'number', values: diff.values, scale: DIVERGING }),
      ])
    } catch (cause) {
      if (token === drawToken) error = cause instanceof Error ? cause.message : String(cause)
    }
  }

  async function loadView() {
    error = ''
    try {
      const v = await getJson<RunView>(`/runs/${run.id}/view`)
      view = v
      selectedStep = v.num_steps ?? 1
      const [x, y] = (await Promise.all([
        column(`/runs/${run.id}`, 'x', 'float32', v.cells),
        column(`/runs/${run.id}`, 'y', 'float32', v.cells),
      ])) as [Float32Array, Float32Array]
      posTissue = fit(x, y)
      const sorted = sortGenes(
        v.genes.map((g, i) => ({
          id: g.id,
          symbol: g.symbol,
          model: v.gene_r?.model?.[i] ?? null,
          baseline: v.gene_r?.baseline?.[i] ?? null,
          mean: v.gene_r?.mean?.[i] ?? null,
        })),
        'model',
        true,
      )
      selectedGeneId = sorted[0]?.id ?? ''
      if (selectedGeneId) await drawGene(selectedGeneId, selectedStep)
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    }
  }

  const histCells = $derived.by(() => {
    if (!histBins.length) return []
    let maxCount = 0
    for (let i = 0; i < histBins.length; i++) {
      if (histBins[i] > maxCount) maxCount = histBins[i]
    }
    if (maxCount === 0) return []
    const out: { r: number; c: number; opacity: number }[] = []
    for (let r = 0; r < BINS; r++) {
      for (let c = 0; c < BINS; c++) {
        const v = histBins[r * BINS + c]
        if (v > 0) out.push({ r, c, opacity: 0.15 + 0.85 * Math.log1p(v) / Math.log1p(maxCount) })
      }
    }
    return out
  })

  $effect(() => {
    if (measuredCanvas && simulatedCanvas && diffCanvas) {
      plots = [singleMap(measuredCanvas), singleMap(simulatedCanvas), singleMap(diffCanvas)]
      void loadView()
      return () => {
        plots?.forEach((p) => p.destroy())
        plots = null
      }
    }
  })

  $effect(() => {
    if (selectedGeneId && posTissue && plots) {
      void drawGene(selectedGeneId, selectedStep)
    }
  })

  $effect(() => {
    if (!playing || numSteps <= 1) return
    const timer = setInterval(() => {
      selectedStep = selectedStep >= numSteps ? 1 : selectedStep + 1
    }, 900)
    return () => clearInterval(timer)
  })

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
</script>

<div class="space-y-4">
  <div class="flex flex-wrap items-center gap-3">
    <button type="button" class="btn" onclick={onBack}>← Runs</button>
    <h1 class="text-base font-semibold">Run {run.id} · simulation</h1>
    <span class="badge bg-emerald-100 font-semibold text-emerald-800">{run.state}</span>
    <span class="text-xs text-muted-foreground">
      {run.sample_name ?? run.sample_id} · {(view?.cells ?? run.cells ?? 0).toLocaleString()} cells ·
      {(view?.genes.length ?? 0).toLocaleString()} genes
      {#if numSteps > 1}· {numSteps} steps{/if}
      {#if run.request_seconds != null}· request {Math.round(run.request_seconds)} s{/if}
      {#if run.derive_seconds != null}· derive {Math.round(run.derive_seconds)} s{/if}
    </span>
    {#if (view?.clamps?.length ?? 0) > 0}
      <div class="flex flex-wrap items-center gap-1.5" data-testid="sim-clamps-badges">
        {#each view?.clamps ?? [] as c (c.id)}
          <span class="badge bg-indigo-100 font-mono text-xs font-medium text-indigo-900">
            {c.symbol ?? c.id}: {formatClampToken(c.token)}
          </span>
        {/each}
      </div>
    {/if}
    <div class="ml-auto flex flex-wrap items-center gap-2">
      <a class="btn" href={`/api/runs/${run.id}/output`} download>
        <Download class="h-4 w-4" />
        Output (.h5ad, {formatBytes(run.output_bytes)})
      </a>
      <button type="button" class="btn" disabled={downloading} onclick={handleDownloadAnnotated}>
        <Download class="h-4 w-4" />
        {downloading ? 'Preparing h5ad…' : 'Annotated h5ad'}
      </button>
      <a class="btn" href={numSteps > 1 ? `/api/runs/${run.id}/table.csv?step=${selectedStep}` : `/api/runs/${run.id}/table.csv`} download>
        <Download class="h-4 w-4" />
        Table (CSV)
      </a>
    </div>
  </div>

  {#if numSteps > 1}
    <div class="card flex flex-wrap items-center gap-3 px-4 py-2.5" data-testid="step-scrubber">
      <span class="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Time step</span>
      <div class="flex items-center gap-1">
        <button
          type="button"
          class="btn px-2 py-1"
          data-testid="step-play"
          title={playing ? 'Pause playback' : 'Play across steps'}
          onclick={() => (playing = !playing)}
        >
          {#if playing}
            <Pause class="h-3.5 w-3.5" />
          {:else}
            <Play class="h-3.5 w-3.5" />
          {/if}
        </button>
        <button
          type="button"
          class="btn px-2 py-1"
          data-testid="step-prev"
          disabled={selectedStep <= 1}
          aria-label="Previous step"
          onclick={() => {
            playing = false
            selectedStep = Math.max(1, selectedStep - 1)
          }}
        >
          <ChevronLeft class="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          class="btn px-2 py-1"
          data-testid="step-next"
          disabled={selectedStep >= numSteps}
          aria-label="Next step"
          onclick={() => {
            playing = false
            selectedStep = Math.min(numSteps, selectedStep + 1)
          }}
        >
          <ChevronRight class="h-3.5 w-3.5" />
        </button>
      </div>
      <input
        type="range"
        min="1"
        max={numSteps}
        step="1"
        bind:value={selectedStep}
        oninput={() => (playing = false)}
        data-testid="step-slider"
        class="h-2 min-w-40 flex-1 accent-accent"
        aria-label="Simulation time step"
      />
      <span class="font-mono text-xs font-semibold tabular-nums" data-testid="step-label">
        Step {selectedStep} / {numSteps}
      </span>
    </div>
  {/if}

  {#if error}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800" role="alert">
      {error}
    </div>
  {/if}

  <div class="grid grid-cols-2 gap-3 lg:grid-cols-5">
    <div class="card p-3">
      <div class="text-xs text-muted-foreground">Median r of a gene, model</div>
      <div class="mt-1 text-2xl font-semibold tabular-nums">{fmtScore(activeScores?.model.gene_r)}</div>
    </div>
    <div class="card p-3">
      <div class="text-xs text-muted-foreground">Median r of a gene, mean of the neighbours</div>
      <div class="mt-1 text-2xl font-semibold tabular-nums">{fmtScore(activeScores?.baseline.gene_r)}</div>
    </div>
    <div class="card p-3">
      <div class="text-xs text-muted-foreground">Median r of a cell, model</div>
      <div class="mt-1 text-2xl font-semibold tabular-nums">{fmtScore(activeScores?.model.cell_r)}</div>
    </div>
    <div class="card p-3">
      <div class="text-xs text-muted-foreground">Median r of a cell, mean of the neighbours</div>
      <div class="mt-1 text-2xl font-semibold tabular-nums">{fmtScore(activeScores?.baseline.cell_r)}</div>
    </div>
    <div class="card p-3">
      <div class="text-xs text-muted-foreground">
        Cells with a neighbour within {run.arguments.radius ?? '20'} um
      </div>
      <div class="mt-1 text-2xl font-semibold tabular-nums">
        {activeScores?.cells != null ? activeScores.cells.toLocaleString() : '—'}
      </div>
    </div>
  </div>

  <div class="grid grid-cols-1 gap-5 lg:grid-cols-12">
    <div class="lg:col-span-4">
      <div class="card overflow-hidden p-0">
        <div class="border-b border-border px-4 py-3">
          <h2 class="text-sm font-semibold">
            Genes <span class="font-normal text-muted-foreground">· sorted by {sortKey}</span>
          </h2>
        </div>
        <div class="border-b border-border p-3">
          <input
            type="search"
            bind:value={query}
            placeholder="Find a gene by symbol or ID"
            class="w-full rounded-md border border-border px-3 py-1.5 text-sm"
          />
        </div>
        <div class="max-h-[440px] overflow-y-auto">
          <table class="w-full border-collapse">
            <thead class="sticky top-0 border-b border-border bg-muted/80 backdrop-blur-sm">
              <tr>
                <th class="th">Gene</th>
                <th class="th">
                  <button type="button" class="uppercase hover:text-foreground" onclick={() => toggleSort('model')}>
                    r, model {sortKey === 'model' ? (descending ? '▾' : '▴') : ''}
                  </button>
                </th>
                <th class="th">
                  <button type="button" class="uppercase hover:text-foreground" onclick={() => toggleSort('baseline')}>
                    r, neigh. {sortKey === 'baseline' ? (descending ? '▾' : '▴') : ''}
                  </button>
                </th>
                <th class="th text-right">Mean</th>
              </tr>
            </thead>
            <tbody>
              {#each filteredGenes.slice(0, 200) as g (g.id)}
                <tr
                  class={cn(
                    'cursor-pointer border-b border-border last:border-0 hover:bg-muted/30',
                    currentGene?.id === g.id && 'diff',
                  )}
                  onclick={() => (selectedGeneId = g.id)}
                >
                  <td class="td font-mono text-xs">
                    {g.symbol ?? g.id}
                    {#if clampedById.has(g.id)}
                      <span class="ml-1 rounded bg-indigo-100 px-1 py-0.5 text-[10px] font-semibold text-indigo-900">
                        {clampedById.get(g.id)?.token}
                      </span>
                    {/if}
                  </td>
                  <td class="td whitespace-nowrap tabular-nums">
                    {#if g.model != null}
                      <span class="mr-1.5 inline-block h-2 w-10 overflow-hidden rounded bg-border align-middle">
                        <span
                          class="block h-full bg-accent"
                          style:width="{Math.max(0, Math.min(100, Math.round(g.model * 100)))}%"
                        ></span>
                      </span>
                      {g.model.toFixed(2)}
                    {:else}
                      —
                    {/if}
                  </td>
                  <td class="td tabular-nums">{fmtScore(g.baseline)}</td>
                  <td class="td text-right tabular-nums">{g.mean != null ? g.mean.toFixed(2) : '—'}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="space-y-4 lg:col-span-8">
      {#if currentGene}
        {@const activeClamp = clampedById.get(currentGene.id)}
        <div class="flex flex-wrap items-baseline gap-2 text-sm">
          <span class="font-mono font-semibold">{currentGene.symbol ?? currentGene.id}</span>
          <span class="font-mono text-xs text-muted-foreground">{currentGene.id}</span>
          {#if activeClamp}
            <span class="badge bg-indigo-100 font-mono text-xs font-medium text-indigo-900">
              clamped {formatClampToken(activeClamp.token)}
            </span>
          {/if}
          <span class="text-xs text-muted-foreground">
            · r {fmtScore(currentGene.model)} over {(activeScores?.cells ?? 0).toLocaleString()} cells
          </span>
        </div>
      {/if}

      <div class="grid grid-cols-1 gap-3 md:grid-cols-3">
        <div class="relative h-64 overflow-hidden rounded-lg border border-border bg-muted/40">
          <span class="pointer-events-none absolute left-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs font-semibold">
            Measured
          </span>
          <canvas bind:this={measuredCanvas} class="h-full w-full" data-testid="map-measured"></canvas>
        </div>
        <div class="relative h-64 overflow-hidden rounded-lg border border-border bg-muted/40">
          <span class="pointer-events-none absolute left-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs font-semibold">
            {numSteps > 1 ? `Simulated · step ${selectedStep}` : 'Simulated'}
          </span>
          <canvas bind:this={simulatedCanvas} class="h-full w-full" data-testid="map-simulated"></canvas>
        </div>
        <div class="relative h-64 overflow-hidden rounded-lg border border-border bg-muted/40">
          <span class="pointer-events-none absolute left-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs font-semibold">
            Simulated less measured
          </span>
          <canvas bind:this={diffCanvas} class="h-full w-full" data-testid="map-diff"></canvas>
        </div>
      </div>

      <div class="grid grid-cols-1 gap-4 md:grid-cols-12">
        <div class="relative h-48 overflow-hidden rounded-lg border border-border bg-muted/40 md:col-span-5">
          <span class="absolute left-2 top-2 z-10 rounded border border-border bg-white/90 px-2 py-0.5 text-xs font-semibold">
            Simulated against measured
          </span>
          <svg viewBox="0 0 260 180" class="h-full w-full" data-testid="sim-histogram">
            <line x1="34" y1="156" x2="244" y2="156" stroke="#94a3b8" />
            <line x1="34" y1="156" x2="34" y2="24" stroke="#94a3b8" />
            <line x1="34" y1="156" x2="244" y2="24" stroke="#cbd5e1" stroke-dasharray="4 4" />
            {#each histCells as cell (`${cell.r}-${cell.c}`)}
              <rect
                x={34 + (cell.c / BINS) * 210}
                y={156 - ((cell.r + 1) / BINS) * 132}
                width={210 / BINS + 0.5}
                height={132 / BINS + 0.5}
                fill="#182AFB"
                opacity={cell.opacity}
              />
            {/each}
          </svg>
        </div>
        <div class="space-y-2 md:col-span-7">
          <div class="rounded-md border border-border border-l-4 border-l-slate-400 bg-muted/40 p-3 text-xs text-muted-foreground">
            The baseline is the mean expression of the cells within {run.arguments.radius ?? '20'} um of a cell. It uses
            no model. The model reads the same neighbours, so a score near the baseline is expected for a gene that
            changes slowly over the tissue.
          </div>
          {#if view?.scores?.baseline.gene_r == null}
            <p class="text-xs text-amber-800">
              Baseline scores are unavailable because the request body contained raw counts whose expm1 overflowed.
            </p>
          {/if}
          <p class="text-xs text-muted-foreground">
            Scale of the 2 expression maps: 0 to {exprLimit.toFixed(1)}. Scale of the difference map: -{diffLimit.toFixed(1)}
            to {diffLimit.toFixed(1)}, with 0 at the centre.
          </p>
        </div>
      </div>
    </div>
  </div>
</div>
