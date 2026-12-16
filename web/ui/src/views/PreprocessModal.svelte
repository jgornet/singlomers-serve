<script lang="ts">
  import { FlaskConical, X } from 'lucide-svelte'
  import { untrack } from 'svelte'
  import { send } from '../lib/api'
  import type { ModelInfo, PreprocessingReport, Sample } from '../lib/types'
  import { CP10K_SCALES } from '../lib/types'

  // Preprocess & QC of 1 raw sample: QC, alignment to the genes of a model, and CP10K log1p, into a derived
  // sample. The parent does not change (designs/qc-and-normalization.org, Views, Preprocess and QC dialog).
  interface Props {
    parentSample: Sample
    models: ModelInfo[]
    initialModel?: string | null // the model of the form that opened the dialog
    onCreated: (sample: Sample) => void
    onClose: () => void
  }

  let { parentSample, models, initialModel = null, onCreated, onClose }: Props = $props()

  type Preset = 'visium' | 'xenium' | 'minimal' | 'custom'
  const PRESETS: Record<Exclude<Preset, 'custom'>, { min_counts: number; min_genes: number; max_mt: string }> = {
    visium: { min_counts: 500, min_genes: 200, max_mt: '0.20' },
    xenium: { min_counts: 20, min_genes: 10, max_mt: '' },
    minimal: { min_counts: 1, min_genes: 1, max_mt: '' },
  }

  // The dialog is made again for each sample, so the first values of the props are its values.
  const summary = untrack(() => parentSample.summary)
  const parentStem = untrack(() => parentSample.name.replace(/\.h5ad$/i, ''))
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
  const countsDisabled = $derived(xIsLog && selectedLayer === null)

  function choosePreset(next: Preset) {
    preset = next
    if (next !== 'custom') {
      minCounts = PRESETS[next].min_counts
      minGenes = PRESETS[next].min_genes
      maxMt = PRESETS[next].max_mt
    }
    if (!nameEdited) derivedName = `${parentStem} (${next})`
    preview = null
  }

  function body(dryRun: boolean) {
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
      const res = await send<{ report?: PreprocessingReport } & Sample>(
        'POST',
        `/samples/${parentSample.id}/preprocess`,
        body(dryRun),
      )
      if (dryRun) preview = res.report ?? null
      else onCreated(res as Sample)
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause) // shown as text, never as HTML
    } finally {
      busy = false
    }
  }
</script>

<div class="fixed inset-0 z-40 flex items-start justify-center overflow-y-auto bg-black/30 p-6" role="dialog" aria-modal="true" aria-label="Preprocess and QC">
  <div class="card w-full max-w-3xl space-y-4">
    <div class="flex items-start justify-between gap-3">
      <div>
        <h2 class="text-base font-semibold">Preprocess &amp; QC: {parentSample.name}</h2>
        <p class="mt-0.5 text-xs text-muted-foreground">
          Makes a new sample: QC, the genes of the model, and log1p of counts normalized to 10,000. The sample
          {parentSample.name} does not change. Source: {parentSample.cells.toLocaleString()} cells ·
          {parentSample.genes.toLocaleString()} genes · scale {summary.detected_scale ?? 'unknown'}.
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
      <label class="block">
        <span class="font-medium">Expression source</span>
        <select class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={selectedLayer} data-testid="layer">
          <option value={null}>X (scale {summary.detected_scale ?? 'unknown'})</option>
          {#each rawLayers as layer (layer)}
            <option value={layer}>layers["{layer}"] (counts)</option>
          {/each}
        </select>
      </label>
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
      <label class="block">
        <span class="font-medium">Align to the genes of a model</span>
        <select class="mt-1 w-full rounded-md border border-border px-2 py-1.5" bind:value={targetModel} data-testid="target-model">
          <option value="">No model: normalize over all genes</option>
          {#each models as m (m.name)}<option value={m.name}>{m.name}</option>{/each}
        </select>
      </label>
    </div>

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
  </div>
</div>
