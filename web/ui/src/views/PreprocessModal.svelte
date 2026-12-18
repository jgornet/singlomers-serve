<script lang="ts">
  import { FlaskConical, X } from 'lucide-svelte'
  import { untrack } from 'svelte'
  import { sendOrPoll, sequential } from '../lib/api'
  import { batchPreprocessBody, type PreprocessBody } from '../lib/checks'
  import type { ModelInfo, PreprocessingReport, Sample } from '../lib/types'
  import { CP10K_SCALES } from '../lib/types'

  // Preprocess & QC of 1 raw sample: QC, alignment to the genes of a model, and CP10K log1p, into a derived
  // sample. The parent does not change (designs/qc-and-normalization.org, Views, Preprocess and QC dialog).
  // Batch mode reads a list of raw targets, 1 sample at a time (designs/batch-inference.org).
  interface Props {
    parentSample?: Sample | null // 1 raw sample
    targets?: Sample[] // batch mode: the deduplicated raw targets of preprocessTargets()
    orphans?: Sample[] // derived samples whose raw parent was deleted: skipped with a note
    models: ModelInfo[]
    initialModel?: string | null // the model of the form that opened the dialog
    onCreated?: (sample: Sample) => void
    onCreatedMany?: (created: Sample[], replaced: Record<string, string>) => void
    onClose: () => void
  }

  let {
    parentSample = null,
    targets = [],
    orphans = [],
    models,
    initialModel = null,
    onCreated,
    onCreatedMany,
    onClose,
  }: Props = $props()

  type Preset = 'visium' | 'xenium' | 'minimal' | 'custom'
  const PRESETS: Record<Exclude<Preset, 'custom'>, { min_counts: number; min_genes: number; max_mt: string }> = {
    visium: { min_counts: 500, min_genes: 200, max_mt: '0.20' },
    xenium: { min_counts: 20, min_genes: 10, max_mt: '' },
    minimal: { min_counts: 1, min_genes: 1, max_mt: '' },
  }

  // The dialog is made again for each sample, so the first values of the props are its values.
  const batchMode = untrack(() => targets.length > 0)
  const first = untrack(() => (parentSample ?? targets[0]) as Sample)
  const summary = first.summary
  const parentStem = first.name.replace(/\.h5ad$/i, '')
  const rawLayers = summary.raw_layers ?? []
  const xIsLog = CP10K_SCALES.includes(summary.detected_scale ?? 'raw_counts')
  const firstEndpoint = untrack(() => models.find((m) => m.callable)?.name ?? '')

  let preset = $state<Preset>('visium')
  let selectedLayer = $state<string | null>(xIsLog && rawLayers.length > 0 ? rawLayers[0] : null)
  let minCounts = $state(PRESETS.visium.min_counts)
  let minGenes = $state(PRESETS.visium.min_genes)
  let maxMt = $state(PRESETS.visium.max_mt)
  let metricsSource = $state<'auto' | 'matrix' | 'obs'>('auto')
  let pitch = $state('')
  let coordKey = $state(summary.coordinates[0] ?? 'spatial')
  let geneKey = $state(summary.gene_key ?? 'index')
  let sampleKey = $state('')
  let targetModel = $state<string>(untrack(() => initialModel) ?? firstEndpoint) // '' is the entry "No model"
  let derivedName = $state(`${parentStem} (visium)`)
  let nameEdited = $state(false)
  let preview = $state<PreprocessingReport | null>(null)
  let busy = $state(false)
  let error = $state('')

  // With CP10K log1p in X and no layer of counts, a count threshold has no count to read.
  // In batch mode, batchPreprocessBody applies this rule to each sample.
  const countsDisabled = $derived(!batchMode && xIsLog && selectedLayer === null)

  type RowState = 'idle' | 'working' | 'previewed' | 'created' | 'failed'
  interface BatchRow {
    sample: Sample
    name: string
    state: RowState
    report: PreprocessingReport | null
    created: Sample | null
    error: string
  }
  const stem = (sample: Sample) => sample.name.replace(/\.h5ad$/i, '')
  let sourceMode = $state<'auto' | 'X'>('auto')
  let lastDryRun = $state(true)
  let rows = $state<BatchRow[]>(
    untrack(() =>
      targets.map((sample) => ({
        sample,
        name: `${stem(sample)} (visium)`,
        state: 'idle' as RowState,
        report: null,
        created: null,
        error: '',
      })),
    ),
  )

  // A new preset renames each row that has no derived sample yet and clears its report.
  function choosePreset(next: Preset) {
    preset = next
    if (next !== 'custom') {
      minCounts = PRESETS[next].min_counts
      minGenes = PRESETS[next].min_genes
      maxMt = PRESETS[next].max_mt
    }
    if (!nameEdited) derivedName = `${parentStem} (${next})`
    preview = null
    for (const row of rows) if (row.state !== 'created') Object.assign(row, { name: `${stem(row.sample)} (${next})`, report: null })
  }

  function body(dryRun: boolean): PreprocessBody {
    const pitchValue = pitch.trim() ? Number(pitch) : null
    if (pitchValue !== null && !(pitchValue > 0)) throw new Error('The coordinate pitch is a number above 0')
    const maxMtValue = maxMt.trim() ? Number(maxMt) : null
    return {
      name: derivedName,
      preset,
      qc: {
        layer: selectedLayer,
        min_counts: countsDisabled ? 0 : minCounts,
        min_genes: minGenes,
        max_mt_fraction: maxMtValue,
        metrics_source: metricsSource,
      },
      normalization: { coord_scale_pitch: pitchValue },
      coordinates_key: coordKey,
      gene_key: geneKey === 'index' ? null : geneKey,
      sample_key: sampleKey || null,
      target_model: targetModel || null,
      dry_run: dryRun,
    }
  }

  async function runPreprocess(dryRun: boolean) {
    error = ''
    busy = true
    try {
      const res = await sendOrPoll<{ report?: PreprocessingReport } & Sample>(
        'POST',
        `/samples/${first.id}/preprocess`,
        body(dryRun),
      )
      if (dryRun) preview = res.report ?? null
      else onCreated?.(res as Sample)
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause) // shown as text, never as HTML
    } finally {
      busy = false
    }
  }

  async function runRow(row: BatchRow, dryRun: boolean): Promise<void> {
    row.state = 'working'
    row.error = ''
    const res = await sendOrPoll<{ report?: PreprocessingReport } & Sample>(
      'POST',
      `/samples/${row.sample.id}/preprocess`,
      batchPreprocessBody(body(dryRun), row.sample, row.name, sourceMode),
    )
    if (dryRun) {
      row.report = res.report ?? null
      row.state = 'previewed'
    } else {
      row.created = res as Sample
      row.state = 'created'
    }
  }

  // 1 sample at a time. A QC error of 1 sample marks its row and the loop goes on (open question 16).
  async function runAll(dryRun: boolean) {
    busy = true
    error = ''
    lastDryRun = dryRun
    const todo = rows.filter((row) => row.state !== 'created')
    await sequential(
      todo,
      (row) => runRow(row, dryRun),
      (index, outcome) => {
        if (!outcome.ok) Object.assign(todo[index], { state: 'failed', error: outcome.error }) // text, never HTML
      },
    )
    busy = false
    if (!dryRun && rows.every((row) => row.state === 'created')) handOver()
  }

  async function retryRow(row: BatchRow) {
    busy = true
    try {
      await runRow(row, lastDryRun)
    } catch (cause) {
      Object.assign(row, { state: 'failed', error: cause instanceof Error ? cause.message : String(cause) })
    } finally {
      busy = false
    }
    if (!lastDryRun && rows.every((r) => r.state === 'created')) handOver()
  }

  function handOver() {
    const done = rows.filter((row) => row.created !== null)
    onCreatedMany?.(
      done.map((row) => row.created as Sample),
      Object.fromEntries(done.map((row) => [row.sample.id, (row.created as Sample).id])),
    )
  }
</script>

<div class="fixed inset-0 z-40 flex items-start justify-center overflow-y-auto bg-black/30 p-6" role="dialog" aria-modal="true" aria-label="Preprocess and QC">
  <div class="card w-full max-w-3xl space-y-4">
    {#if !batchMode}
      <div class="flex items-start justify-between gap-3">
        <div>
          <h2 class="text-base font-semibold">Preprocess &amp; QC: {first.name}</h2>
          <p class="mt-0.5 text-xs text-muted-foreground">
            Makes a new sample: QC, the genes of the model, and log1p of counts normalized to 10,000. The sample
            {first.name} does not change. Source: {first.cells.toLocaleString()} cells ·
            {first.genes.toLocaleString()} genes · scale {summary.detected_scale ?? 'unknown'}.
          </p>
        </div>
        <button type="button" class="btn" aria-label="Close" onclick={onClose}><X class="h-4 w-4" /></button>
      </div>

      <label class="block text-sm">
        <span class="font-medium">Name of the new sample</span>
        <input
          class="mt-1 w-full rounded-md border border-border px-3 py-1.5 text-sm"
          bind:value={derivedName}
          oninput={() => (nameEdited = true)}
          data-testid="derived-name"
        />
      </label>
    {:else}
      <div class="flex items-start justify-between gap-3">
        <h2 class="text-base font-semibold">Batch Preprocess &amp; QC · {rows.length} raw samples</h2>
        <button type="button" class="btn" aria-label="Close" onclick={onClose}><X class="h-4 w-4" /></button>
      </div>
      {#each orphans as orphan (orphan.id)}
        <p class="text-xs text-amber-800" data-testid="orphan-note">
          {orphan.name}: its raw sample was deleted, so the dialog skips it.
        </p>
      {/each}
      <label class="block text-sm">
        <span class="font-medium">Expression source</span>
        <select class="mt-1 rounded-md border border-border px-2 py-1.5" bind:value={sourceMode} data-testid="batch-source">
          <option value="auto">auto (X or raw_layers[0])</option>
          <option value="X">X for each sample</option>
        </select>
        <span class="text-xs text-muted-foreground">Coordinates: auto (spatial). Gene IDs: auto. Sample column: none.</span>
      </label>
    {/if}

    <div class="flex flex-wrap gap-2 text-sm" role="radiogroup" aria-label="Preset">
      {#each ['visium', 'xenium', 'minimal', 'custom'] as const as option (option)}
        <button
          type="button"
          role="radio"
          aria-checked={preset === option}
          class={preset === option ? 'btn btn-accent' : 'btn'}
          onclick={() => choosePreset(option)}
        >
          {option[0].toUpperCase() + option.slice(1)}
        </button>
      {/each}
    </div>

    <div class="grid grid-cols-1 gap-3 text-sm sm:grid-cols-2">
      {#if !batchMode}
        <label class="block">
          <span class="font-medium">Expression source</span>
          <select class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={selectedLayer} data-testid="layer">
            <option value={null}>X (scale {summary.detected_scale ?? 'unknown'})</option>
            {#each rawLayers as layer (layer)}
              <option value={layer}>layers["{layer}"] (counts)</option>
            {/each}
          </select>
        </label>
      {/if}
      <label class="block">
        <span class="font-medium">Source of the QC metrics</span>
        <select class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={metricsSource}>
          <option value="auto">auto: obs for a gene subset or normalized values</option>
          <option value="matrix">matrix</option>
          <option value="obs">obs</option>
        </select>
      </label>
      <label class="block">
        <span class="font-medium">Min counts per cell</span>
        <input
          type="number"
          min="0"
          class="mt-1 w-full rounded-md border border-border px-2 py-1.5"
          bind:value={minCounts}
          oninput={() => (preset = 'custom')}
          disabled={countsDisabled}
          data-testid="min-counts"
        />
        {#if countsDisabled}
          <span class="text-xs text-muted-foreground">X is CP10K log1p and the file has no layer of counts.</span>
        {/if}
      </label>
      <label class="block">
        <span class="font-medium">Min genes per cell</span>
        <input type="number" min="0" class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={minGenes} oninput={() => (preset = 'custom')} />
      </label>
      <label class="block">
        <span class="font-medium">Max MT fraction</span>
        <input class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={maxMt} placeholder="none" oninput={() => (preset = 'custom')} />
        <span class="text-xs text-muted-foreground" data-testid="mt-genes">
          {summary.stats?.mt_genes_detected ?? 0} MT genes{summary.stats?.mt_genes_source
            ? ` from ${summary.stats.mt_genes_source}`
            : ''}
        </span>
      </label>
      <label class="block">
        <span class="font-medium">Coordinate pitch</span>
        <input class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={pitch} placeholder="no rescale" />
        {#if summary.stats?.median_1nn_dist}
          <span class="text-xs text-muted-foreground">median 1-NN distance today: {Number(summary.stats.median_1nn_dist).toFixed(1)}</span>
        {/if}
      </label>
      {#if !batchMode}
        <label class="block">
          <span class="font-medium">Coordinates</span>
          <select class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={coordKey}>
            {#each summary.coordinates as key (key)}<option value={key}>{key}</option>{/each}
          </select>
        </label>
        <label class="block">
          <span class="font-medium">Gene IDs</span>
          <select class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={geneKey}>
            {#each summary.var as v (v.name)}<option value={v.name}>{v.name}</option>{/each}
          </select>
        </label>
        <label class="block">
          <span class="font-medium">Sample column</span>
          <select class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={sampleKey}>
            <option value="">none: 1 tissue</option>
            {#each summary.obs as col (col.name)}<option value={col.name}>{col.name}</option>{/each}
          </select>
        </label>
      {/if}
      <label class="block">
        <span class="font-medium">Align to the genes of a model</span>
        <select class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={targetModel} data-testid="target-model">
          <option value="">No model: normalize over all genes</option>
          {#each models as m (m.name)}<option value={m.name}>{m.name}</option>{/each}
        </select>
      </label>
    </div>

    {#if !batchMode}
      {#if preview}
        <div class="rounded-md border border-border bg-muted/40 p-3 text-sm" data-testid="preview">
          <p class="font-medium">
            {preview.output_cells.toLocaleString()} of {preview.input_cells.toLocaleString()} cells ·
            {preview.output_genes.toLocaleString()} genes{preview.matched_genes !== null
              ? ` (${preview.matched_genes.toLocaleString()} of the model)`
              : ''}
          </p>
          <p class="mt-1 text-xs text-muted-foreground">
            Scale {preview.detected_scale} → {preview.normalization_applied}. QC metrics from {preview.metrics_source}.
            {#if preview.stripped_gene_id_versions}{preview.stripped_gene_id_versions} Ensembl versions removed.{/if}
          </p>
          <ul class="mt-1 text-xs">
            {#each Object.entries(preview.dropped_by_reason).filter(([, n]) => n > 0) as [reason, n] (reason)}
              <li>{reason}: {n.toLocaleString()} left out</li>
            {/each}
          </ul>
          {#if preview.skipped_thresholds.length}
            <p class="mt-1 text-xs text-amber-700">Not applied, no metric: {preview.skipped_thresholds.join(', ')}</p>
          {/if}
        </div>
      {/if}

      {#if error}
        <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800" role="alert">{error}</div>
      {/if}

      <div class="flex flex-wrap items-center gap-2">
        <button type="button" class="btn" disabled={busy} onclick={() => runPreprocess(true)}>Preview impact</button>
        <button type="button" class="btn btn-accent" disabled={busy || !derivedName.trim()} onclick={() => runPreprocess(false)}>
          <FlaskConical class="h-4 w-4" />
          {busy ? 'Working…' : 'Create the sample'}
        </button>
        <button type="button" class="btn" onclick={onClose}>Cancel</button>
      </div>
    {:else}
      <table class="w-full border-collapse text-xs" data-testid="batch-preview">
        <thead>
          <tr>
            <th class="th">Raw sample</th>
            <th class="th">Scale</th>
            <th class="th text-right">Input cells</th>
            <th class="th text-right">Output cells</th>
            <th class="th text-right">Matched genes</th>
            <th class="th">Output name</th>
            <th class="th"></th>
          </tr>
        </thead>
        <tbody>
          {#each rows as row (row.sample.id)}
            <tr class="border-b border-border">
              <td class="td">{row.sample.name}</td>
              <td class="td font-mono">
                {row.report
                  ? `${row.report.detected_scale} → ${row.report.normalization_applied}`
                  : (row.sample.summary.detected_scale ?? '')}
              </td>
              <td class="td text-right tabular-nums">{row.sample.cells.toLocaleString()}</td>
              <td class="td text-right tabular-nums">{row.report?.output_cells.toLocaleString() ?? ''}</td>
              <td class="td text-right tabular-nums">{row.report?.matched_genes?.toLocaleString() ?? ''}</td>
              <td class="td">
                <input
                  class="w-full rounded border border-border px-1.5 py-0.5"
                  bind:value={row.name}
                  disabled={row.state === 'created'}
                />
              </td>
              <td class="td whitespace-nowrap">
                {#if row.state === 'failed'}
                  <span class="text-red-700">{row.error}</span>
                  <button type="button" class="btn ml-1 text-xs" disabled={busy} onclick={() => retryRow(row)}>Retry</button>
                {:else}
                  <span class="text-muted-foreground">{row.state === 'idle' ? '' : row.state}</span>
                {/if}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
      {#if error}
        <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800" role="alert">{error}</div>
      {/if}
      <div class="flex flex-wrap items-center gap-2">
        <button type="button" class="btn" disabled={busy} onclick={() => runAll(true)}>Preview impact</button>
        <button
          type="button"
          class="btn btn-accent"
          disabled={busy || rows.every((r) => r.state === 'created')}
          onclick={() => runAll(false)}
        >
          <FlaskConical class="h-4 w-4" />
          {busy ? 'Working…' : `Create ${rows.filter((r) => r.state !== 'created').length} samples`}
        </button>
        {#if rows.some((r) => r.created) && rows.some((r) => r.state === 'failed')}
          <button type="button" class="btn" disabled={busy} onclick={handOver}>
            Use {rows.filter((r) => r.created).length} created samples
          </button>
        {/if}
        <button type="button" class="btn" onclick={onClose}>Cancel</button>
        <span class="text-xs text-muted-foreground">
          The derived samples take the place of the raw selection when they are created.
        </span>
      </div>
    {/if}
  </div>
</div>
