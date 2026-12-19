<script lang="ts">
  import { Download } from 'lucide-svelte'
  import { column, downloadAnnotated, fetchClassificationCompare, getJson } from '../lib/api'
  import { categoryPalette, SEQUENTIAL } from '../lib/colors'
  import { countByCategory, fit, singleMap, type Colour, type PlotController } from '../lib/maps'
  import type { ClassificationColorMode, ClassificationCompare, Run, RunView } from '../lib/types'
  import { cn, formatBytes } from '../lib/utils'

  interface Props {
    run: Run
    onBack: () => void
  }

  let { run, onBack }: Props = $props()

  let view = $state<RunView | null>(null)
  let error = $state('')
  let downloading = $state(false)
  let colourMode = $state<ClassificationColorMode>('pred_class')
  let probIndex = $state(0)
  let selection = $state<number[]>([])

  let predCodes = $state<Uint16Array | null>(null)
  let confValues = $state<Float32Array | null>(null)
  let marginValues = $state<Float32Array | null>(null)
  let posTissue = $state<[Float32Array, Float32Array] | null>(null)

  let compareObs = $state('')
  let compareLoading = $state(false)
  let compareResult = $state<ClassificationCompare | null>(null)
  let compareError = $state('')

  let tissueCanvas: HTMLCanvasElement | undefined
  let controller: PlotController | null = null

  const labels = $derived(view?.classification?.labels ?? [])
  const palette = $derived(categoryPalette(Math.max(labels.length, 1)))
  const counts = $derived(
    predCodes && labels.length ? countByCategory(predCodes, labels.length, selection) : null,
  )
  const activeCounts = $derived(
    counts ? (selection.length > 0 ? counts.selected : counts.all) : null,
  )
  const totalSelected = $derived.by(() => {
    if (!activeCounts) return view?.cells ?? 0
    let sum = 0
    for (let i = 0; i < activeCounts.length; i++) sum += activeCounts[i]
    return sum
  })
  const categoricalObs = $derived(
    (view?.columns ?? []).filter((c) => c.name.startsWith('obs:') && c.kind === 'category'),
  )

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
      const arr = (await column(`/runs/${run.id}`, colourMode, 'float32', view.cells)) as Float32Array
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

  async function loadAll() {
    error = ''
    try {
      const v = await getJson<RunView>(`/runs/${run.id}/view`)
      view = v
      const [x, y, pred, conf, marg] = await Promise.all([
        column(`/runs/${run.id}`, 'x', 'float32', v.cells),
        column(`/runs/${run.id}`, 'y', 'float32', v.cells),
        column(`/runs/${run.id}`, 'pred_class', 'uint16', v.cells),
        column(`/runs/${run.id}`, 'confidence', 'float32', v.cells),
        column(`/runs/${run.id}`, 'margin', 'float32', v.cells),
      ])
      posTissue = fit(x as Float32Array, y as Float32Array)
      predCodes = pred as Uint16Array
      confValues = conf as Float32Array
      marginValues = marg as Float32Array
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    }
  }

  async function runCompare(obsCol: string) {
    compareObs = obsCol
    compareResult = null
    compareError = ''
    if (!obsCol) return
    compareLoading = true
    try {
      compareResult = await fetchClassificationCompare(run.id, obsCol.replace(/^obs:/, ''))
    } catch (cause) {
      compareError = cause instanceof Error ? cause.message : String(cause)
    } finally {
      compareLoading = false
    }
  }

  function savePng() {
    if (!controller) return
    const a = document.createElement('a')
    a.href = controller.png()
    a.download = `run-${run.id}-classification.png`
    a.click()
  }

  function downloadSelectionCsv() {
    if (!predCodes || !confValues) return
    const rows = ['cell_index,pred_class,confidence']
    for (const idx of selection) {
      const cls = labels[predCodes[idx]] ?? String(predCodes[idx])
      rows.push(`${idx},${cls},${confValues[idx].toFixed(6)}`)
    }
    const blob = new Blob([rows.join('\n') + '\n'], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `run-${run.id}-selection.csv`
    a.click()
    URL.revokeObjectURL(url)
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

  $effect(() => {
    if (tissueCanvas) {
      controller = singleMap(tissueCanvas, (cells) => {
        selection = cells
      })
      void loadAll()
      const onKey = (e: KeyboardEvent) => {
        if (e.key === 'Escape') {
          controller?.deselect()
          selection = []
        }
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
    <h1 class="text-base font-semibold">Run {run.id} · classification</h1>
    <span class="badge bg-emerald-100 font-semibold text-emerald-800">{run.state}</span>
    <span class="text-xs text-muted-foreground">
      {run.sample_name ?? run.sample_id} · {run.cells?.toLocaleString() ?? view?.cells.toLocaleString() ?? '—'} cells
      {#if view?.classification}· mean conf {(view.classification.mean_confidence * 100).toFixed(1)}%{/if}
    </span>
    <div class="ml-auto flex flex-wrap items-center gap-2">
      <a class="btn" href={`/api/runs/${run.id}/output`} download>
        <Download class="h-4 w-4" />
        Output (.npz, {formatBytes(run.output_bytes)})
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
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800" role="alert">{error}</div>
  {/if}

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

        <div class="ml-auto flex items-center gap-2">
          <button type="button" class="btn px-2 py-1 text-xs" onclick={savePng}>PNG</button>
          {#if selection.length > 0}
            <button type="button" class="btn px-2 py-1 text-xs" onclick={downloadSelectionCsv}>
              Selection CSV ({selection.length})
            </button>
          {/if}
        </div>
      </div>

      <div class="card p-2">
        <div class="mb-1 flex items-center justify-between text-xs text-muted-foreground">
          <span>Tissue coordinates (Shift-drag to lasso, Esc to clear)</span>
          {#if selection.length > 0}
            <span>{selection.length.toLocaleString()} cells selected</span>
          {/if}
        </div>
        <canvas bind:this={tissueCanvas} class="h-[460px] w-full rounded bg-slate-50"></canvas>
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
              {@const count = activeCounts ? activeCounts[idx] : (view?.classification?.counts[idx] ?? 0)}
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

      <div class="card space-y-3">
        <div>
          <label for="compare-obs" class="text-sm font-semibold">Compare against ground-truth obs</label>
          <select
            id="compare-obs"
            class="mt-1.5 w-full rounded-md border border-border bg-white px-2.5 py-1.5 text-xs"
            value={compareObs}
            onchange={(e) => void runCompare((e.currentTarget as HTMLSelectElement).value)}
          >
            <option value="">None</option>
            {#each categoricalObs as col (col.name)}
              <option value={col.name}>{col.name.replace(/^obs:/, '')}</option>
            {/each}
          </select>
        </div>

        {#if compareLoading}
          <p class="text-xs text-muted-foreground">Computing confusion matrix…</p>
        {:else if compareError}
          <p class="text-xs text-red-700">{compareError}</p>
        {:else if compareResult}
          <div class="grid grid-cols-2 gap-2 rounded-md bg-muted/40 p-2 text-xs">
            <div>
              <div class="text-muted-foreground">Accuracy</div>
              <div class="font-mono text-sm font-semibold">{(compareResult.accuracy * 100).toFixed(1)}%</div>
            </div>
            <div>
              <div class="text-muted-foreground">Macro-F1</div>
              <div class="font-mono text-sm font-semibold">{(compareResult.macro_f1 * 100).toFixed(1)}%</div>
            </div>
          </div>

          <div class="overflow-x-auto">
            <table class="w-full border-collapse text-[11px]">
              <thead>
                <tr class="border-b border-border text-muted-foreground">
                  <th class="p-1 text-left">True \ Pred</th>
                  {#each compareResult.labels as lbl (lbl)}
                    <th class="p-1 text-right">{lbl}</th>
                  {/each}
                </tr>
              </thead>
              <tbody class="divide-y divide-border font-mono">
                {#each compareResult.labels as rowLbl, rIdx (rowLbl)}
                  <tr>
                    <td class="p-1 font-sans font-medium">{rowLbl}</td>
                    {#each compareResult.matrix[rIdx] as val, cIdx (cIdx)}
                      <td class={cn('p-1 text-right', rIdx === cIdx ? 'bg-emerald-50 font-semibold' : '')}>
                        {val}
                      </td>
                    {/each}
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        {/if}
      </div>
    </div>
  </div>
</div>
