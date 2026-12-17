<script lang="ts">
  import { ChevronLeft, ChevronRight, Download } from 'lucide-svelte'
  import { fetchBatchGeneTable, getJson } from '../lib/api'
  import { cohortClamps, sortBy } from '../lib/cohort'
  import type { Batch, BatchGeneRow, BatchSimulationView, Run } from '../lib/types'

  interface Props {
    batch: Batch
    onBack: () => void
    onOpenRun: (run: Run) => void // the drill-down into Simulation.svelte
  }

  let { batch, onBack, onOpenRun }: Props = $props()

  type GeneKey = 'median_model_r' | 'median_gain' | 'median_baseline_r'
  type SampleKey = 'cells' | 'scored_cells' | 'model_gene_r' | 'baseline_gene_r' | 'gain_gene_r' | 'model_cell_r'

  let view = $state<BatchSimulationView | null>(null)
  let error = $state('')
  let selectedStep = $state(1)
  let stepRows = $state<Record<number, BatchGeneRow[]>>({})
  let loadingStep = $state<number | null>(null)
  let query = $state('')
  let geneKey = $state<GeneKey>('median_model_r')
  let geneDescending = $state(true)
  let sampleKey = $state<SampleKey>('model_gene_r')
  let sampleDescending = $state(true)
  const requested = new Set<number>() // 1 request for each step

  const lastStep = $derived(view?.num_steps ?? 1)
  const leaderboard = $derived(!view ? [] : selectedStep === lastStep ? view.gene_leaderboard : (stepRows[selectedStep] ?? []))
  const genes = $derived.by(() => {
    const q = query.trim().toLowerCase()
    const rows = q ? leaderboard.filter((g) => g.id.toLowerCase().includes(q) || (g.symbol ?? '').toLowerCase().includes(q)) : leaderboard
    return sortBy(rows, (g) => g[geneKey], geneDescending)
  })
  const perSample = $derived(view ? sortBy(view.per_sample, (row) => row[sampleKey], sampleDescending) : [])
  const chips = $derived(view ? cohortClamps(view.clamps) : [])
  const fmt = (value: number | null | undefined) => (value == null || !Number.isFinite(value) ? '—' : value.toFixed(2))

  $effect(() => {
    getJson<BatchSimulationView>(`/batches/${batch.id}/view`)
      .then((v) => {
        view = v
        selectedStep = v.num_steps
      })
      .catch((cause) => (error = cause instanceof Error ? cause.message : String(cause)))
  })

  $effect(() => {
    if (!view || selectedStep === lastStep || requested.has(selectedStep)) return
    const step = selectedStep
    requested.add(step)
    loadingStep = step
    fetchBatchGeneTable(batch.id, step, view.per_sample.map((row) => row.run_id))
      .then((rows) => (stepRows = { ...stepRows, [step]: rows }))
      .catch((cause) => {
        requested.delete(step) // the next visit of the step asks again
        error = cause instanceof Error ? cause.message : String(cause)
      })
      .finally(() => loadingStep === step && (loadingStep = null))
  })

  function openRun(runId: number) {
    const run = batch.runs.find((r) => r.id === runId)
    if (run) onOpenRun(run)
  }

  function sortGenesBy(key: GeneKey) {
    geneDescending = geneKey === key ? !geneDescending : true
    geneKey = key
  }

  function sortSamplesBy(key: SampleKey) {
    sampleDescending = sampleKey === key ? !sampleDescending : true
    sampleKey = key
  }
</script>

<div class="space-y-4">
  <div class="flex flex-wrap items-center gap-3">
    <button type="button" class="btn" onclick={onBack}>← Runs</button>
    <h1 class="text-base font-semibold">Batch B{batch.id} · {batch.name} · simulation</h1>
    <div class="ml-auto flex flex-wrap items-center gap-2">
      <a class="btn" href={`/api/batches/${batch.id}/summary.csv`} download><Download class="h-4 w-4" />Summary CSV</a>
      <a class="btn" href={`/api/batches/${batch.id}/table.csv?step=${selectedStep}`} download><Download class="h-4 w-4" />Table CSV (Genes)</a>
    </div>
  </div>
  {#if error}<div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800" role="alert">{error}</div>{/if}
  {#if view}
    {@const s = view.summary}
    <div class="grid grid-cols-2 gap-3 md:grid-cols-5" data-testid="batch-tiles">
      {#each [['Median r of a gene, model', fmt(s.median_model_gene_r)], ['Median r of a gene, baseline', fmt(s.median_baseline_gene_r)],
        ['Median gain of r', fmt(s.median_gain_gene_r)], ['Median r of a cell, model', fmt(s.median_model_cell_r)],
        ['Scored cells', s.total_scored_cells.toLocaleString()]] as [label, value] (label)}
        <div class="card"><p class="text-xs text-muted-foreground">{label} · step {lastStep}</p><p class="font-mono text-lg font-semibold">{value}</p></div>
      {/each}
    </div>
    <div class="flex flex-wrap items-center gap-2 text-xs">
      {#if view.num_steps > 1}
        <button type="button" class="btn px-2 py-1" data-testid="batch-step-prev" disabled={selectedStep <= 1} onclick={() => selectedStep--}><ChevronLeft class="h-3.5 w-3.5" /></button>
        <span class="font-medium tabular-nums" data-testid="batch-step-label">Step {selectedStep} / {view.num_steps}</span>
        <button type="button" class="btn px-2 py-1" data-testid="batch-step-next" disabled={selectedStep >= view.num_steps} onclick={() => selectedStep++}><ChevronRight class="h-3.5 w-3.5" /></button>
      {/if}
      <span class="flex flex-wrap gap-1" data-testid="batch-clamps">
        {#each chips as chip (chip.label)}<span class="badge font-mono">{chip.label}{chip.runs < view.num_samples ? ` (${chip.runs}/${view.num_samples})` : ''}</span>{/each}
      </span>
    </div>
    <div class="card space-y-2" data-testid="batch-per-sample">
      <h2 class="text-sm font-semibold">Samples · step {lastStep}</h2>
      <table class="w-full border-collapse text-xs">
        <thead class="border-b border-border bg-muted/50"><tr>
          <th class="th">Sample</th>
          {#each [['cells', 'Cells'], ['scored_cells', 'Scored cells'], ['model_gene_r', 'r of a gene, model'], ['baseline_gene_r', 'r of a gene, baseline'], ['gain_gene_r', 'Gain of r'], ['model_cell_r', 'r of a cell, model']] as [key, label] (key)}
            <th class="th cursor-pointer text-right" onclick={() => sortSamplesBy(key as SampleKey)}>{label}</th>
          {/each}
          <th class="th"></th>
        </tr></thead>
        <tbody>
          {#each perSample as row (row.run_id)}
            <tr class="border-b border-border" data-testid="sample-row">
              <td class="td">{row.sample_name}</td>
              <td class="td text-right tabular-nums">{row.cells.toLocaleString()}</td>
              <td class="td text-right tabular-nums">{row.scored_cells.toLocaleString()}</td>
              <td class="td text-right tabular-nums">{fmt(row.model_gene_r)}</td><td class="td text-right tabular-nums">{fmt(row.baseline_gene_r)}</td>
              <td class="td text-right tabular-nums">{fmt(row.gain_gene_r)}</td><td class="td text-right tabular-nums">{fmt(row.model_cell_r)}</td>
              <td class="td"><button type="button" class="text-sm font-medium text-accent hover:underline" onclick={() => openRun(row.run_id)}>Open</button></td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
    <div class="card space-y-2" data-testid="gene-leaderboard">
      <div class="flex flex-wrap items-center gap-2">
        <h2 class="text-sm font-semibold">Genes across samples · step {selectedStep}</h2>
        {#if loadingStep === selectedStep}<span class="text-xs text-muted-foreground">Loading step {selectedStep}…</span>{/if}
        <input class="ml-auto w-48 rounded-md border border-border px-2 py-1 text-xs" bind:value={query} placeholder="Gene symbol or ID" />
      </div>
      <table class="w-full border-collapse text-xs">
        <thead class="border-b border-border bg-muted/50"><tr>
          <th class="th">Gene</th><th class="th text-right">Samples</th>
          <th class="th cursor-pointer text-right" onclick={() => sortGenesBy('median_model_r')}>Median r, model</th>
          <th class="th text-right">IQR</th>
          <th class="th cursor-pointer text-right" onclick={() => sortGenesBy('median_baseline_r')}>Median r, baseline</th>
          <th class="th cursor-pointer text-right" onclick={() => sortGenesBy('median_gain')}>Median gain</th>
        </tr></thead>
        <tbody>
          {#each genes.slice(0, 500) as g (g.id)}
            <tr class="border-b border-border" data-testid="gene-row">
              <td class="td font-mono">{g.symbol ?? g.id}</td><td class="td text-right tabular-nums">{g.samples_present}/{view.num_samples}</td>
              <td class="td text-right tabular-nums">{fmt(g.median_model_r)}</td><td class="td text-right tabular-nums">{fmt(g.iqr_model_r)}</td>
              <td class="td text-right tabular-nums">{fmt(g.median_baseline_r)}</td><td class="td text-right tabular-nums">{fmt(g.median_gain)}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
</div>
