<script lang="ts">
  import { untrack } from 'svelte'
  import { getJson, send } from '../lib/api'
  import { levelClass } from '../lib/checks'
  import { batchState, runState } from '../lib/runs.svelte'
  import {
    classifierFitSources,
    defaultBudgetSeconds,
    is1BBaseModel,
    refreshTraining,
    showsSampleChecklist,
    sourceId,
    startTrainingJob,
    trainingState,
  } from '../lib/training.svelte'
  import type { AppConfig, ModelInfo, PreFlightCheckResponse, Sample, TrainingJob, TrainingRecipe } from '../lib/types'

  interface Props {
    config: AppConfig | null
    models: ModelInfo[]
    initialEmbeddingBatchId?: number | null // Fit classifier on batch of BatchEmbedding.svelte
    onStarted: (job: TrainingJob) => void
    onCancel: () => void
  }

  let { config, models, initialEmbeddingBatchId = null, onStarted, onCancel }: Props = $props()

  let samples = $state<Sample[]>([])
  let name = $state('')
  let recipe = $state<TrainingRecipe>('als-finetune')
  let baseModel = $state('')
  let datasetId = $state('')
  let selectedSamples = $state<string[]>([])
  // The source of a classifier fit: '' (compute embeddings on GPU), 'run:<id>' or 'batch:<id>'.
  let fitSource = $state('')
  let labelKey = $state('')
  let classifierAlgo = $state<'logreg' | 'sgd'>('logreg')
  let promoteCheckpoint = $state<'best_spearman' | 'best_loss'>('best_spearman')
  let runAlsEval = $state(true)
  let epochs = $state(10)
  let stepsPerEpoch = $state<number | ''>(500)
  let batchSize = $state(256)
  let gradAccumSteps = $state(8)
  let learningRate = $state(1e-4)
  let precision = $state<'bf16' | 'fp16' | 'fp32'>('bf16')
  let preemptMode = $state<'criu' | 'graceful_sigterm'>('criu')
  let maxGpuSeconds = $state(defaultBudgetSeconds('als-finetune'))
  let submitting = $state(false)
  let error = $state('')
  // The columns of the samples. request_body() puts the chosen gene IDs into var.index of the upload.
  let geneKey = $state('')
  let sampleKey = $state('')
  let preflight = $state<PreFlightCheckResponse | null>(null)
  let preflightError = $state('')
  const firstSample = $derived(samples.find((s) => selectedSamples.includes(s.id)) ?? null)
  const embeddingRunId = $derived(sourceId(fitSource, 'run'))
  const embeddingBatchId = $derived(sourceId(fitSource, 'batch'))
  const cpuClassifier = $derived(recipe === 'classifier-fit' && (embeddingRunId !== null || embeddingBatchId !== null))

  const maxCap = $derived(config?.max_gpu_seconds_cap ?? 43200)
  const callableModels = $derived(models.filter((m) => m.callable))
  const selectedDataset = $derived(trainingState.datasets.find((d) => d.id === datasetId) ?? null)
  const isAlsRecipe = $derived(recipe === 'als-finetune' || recipe === 'als-pretrain')
  const blocked1B = $derived(is1BBaseModel(baseModel))
  const fitSources = $derived(classifierFitSources(runState.runs, batchState.batches))

  // From Fit classifier on batch: the recipe and the source are set 1 time, before the first render.
  untrack(() => {
    if (initialEmbeddingBatchId !== null) {
      onRecipeChange('classifier-fit')
      fitSource = `batch:${initialEmbeddingBatchId}`
    }
  })

  $effect(() => {
    void refreshTraining()
    void getJson<Sample[]>('/samples?compact=1')
      .then((rows) => {
        samples = rows
      })
      .catch(() => {})
  })

  $effect(() => {
    if (!baseModel && callableModels.length > 0) {
      baseModel = callableModels.find((m) => !is1BBaseModel(m.name))?.name ?? callableModels[0].name
    }
  })

  $effect(() => {
    if (isAlsRecipe && !datasetId && trainingState.datasets.length > 0) {
      datasetId = (trainingState.datasets.find((d) => d.ready) ?? trainingState.datasets[0]).id
    }
  })

  function onRecipeChange(next: TrainingRecipe) {
    recipe = next
    maxGpuSeconds = Math.min(defaultBudgetSeconds(next), maxCap)
    if (next === 'als-pretrain') {
      epochs = 20
      stepsPerEpoch = 1000
      batchSize = 256
      gradAccumSteps = 8
    } else if (next === 'als-finetune') {
      epochs = 10
      stepsPerEpoch = 500
      batchSize = 256
      gradAccumSteps = 8
    } else if (next === 'fine-tune') {
      epochs = 5
      stepsPerEpoch = ''
      batchSize = 128
      gradAccumSteps = 1
    } else {
      epochs = 1
      stepsPerEpoch = ''
      batchSize = 256
      gradAccumSteps = 1
    }
  }

  function toggleSample(id: string) {
    selectedSamples = selectedSamples.includes(id)
      ? selectedSamples.filter((s) => s !== id)
      : [...selectedSamples, id]
  }

  function hyperparams() {
    return {
      epochs,
      steps_per_epoch: typeof stepsPerEpoch === 'number' ? stepsPerEpoch : null,
      batch_size: batchSize,
      grad_accum_steps: gradAccumSteps,
      learning_rate: learningRate,
      precision,
      preempt_mode: preemptMode,
      max_gpu_seconds: maxGpuSeconds,
      embedding_run_id: recipe === 'classifier-fit' ? embeddingRunId : null,
      embedding_batch_id: recipe === 'classifier-fit' ? embeddingBatchId : null,
      label_key: recipe === 'classifier-fit' ? labelKey.trim() : null,
      classifier_algo: recipe === 'classifier-fit' ? classifierAlgo : undefined,
      gene_key: geneKey || null,
      sample_key: sampleKey || null,
    }
  }

  // The check of the form, 300 ms after the last edit. The CPU classifier fit reads a finished embedding run.
  $effect(() => {
    const ready = isAlsRecipe ? Boolean(datasetId) : selectedSamples.length > 0
    if (!ready || cpuClassifier) {
      preflight = null
      return
    }
    const payload = {
      recipe,
      base_model: recipe === 'als-pretrain' ? null : baseModel || null,
      dataset_id: isAlsRecipe ? datasetId : null,
      sample_ids: isAlsRecipe ? [] : [...selectedSamples],
      hyperparams: hyperparams(),
    }
    let cancelled = false
    const timer = setTimeout(() => {
      send<PreFlightCheckResponse>('POST', '/training/check', payload)
        .then((res) => {
          if (!cancelled) {
            preflight = res
            preflightError = ''
          }
        })
        .catch((cause) => {
          if (!cancelled) {
            preflight = null
            preflightError = cause instanceof Error ? cause.message : String(cause)
          }
        })
    }, 300)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  })

  const canSubmit = $derived.by(() => {
    if (submitting || !name.trim() || !baseModel || blocked1B) return false
    if (preflight !== null && !preflight.passed) return false
    if (maxGpuSeconds <= 0 || maxGpuSeconds > maxCap) return false
    if (isAlsRecipe) return Boolean(selectedDataset?.ready)
    if (recipe === 'fine-tune') return selectedSamples.length > 0
    return Boolean((cpuClassifier || selectedSamples.length > 0) && labelKey.trim())
  })

  async function submit(event: Event) {
    event.preventDefault()
    if (!canSubmit) return
    submitting = true
    error = ''
    try {
      const job = await startTrainingJob({
        name: name.trim(),
        recipe,
        base_model: baseModel,
        dataset_id: isAlsRecipe ? datasetId : null,
        sample_ids: isAlsRecipe || cpuClassifier ? [] : selectedSamples, // a CPU fit reads the samples of its source
        promote_checkpoint: promoteCheckpoint,
        run_als_eval: isAlsRecipe && Boolean(selectedDataset?.has_manifest) && runAlsEval,
        hyperparams: hyperparams(),
      })
      onStarted(job)
    } catch (err) {
      error = err instanceof Error ? err.message : String(err)
    } finally {
      submitting = false
    }
  }
</script>

{#snippet sampleChecklist()}
  <div>
    <span class="text-sm font-medium">Training samples ({selectedSamples.length} selected)</span>
    <div
      class="mt-1.5 max-h-40 space-y-1 overflow-y-auto rounded-md border border-border p-2 text-xs"
      data-testid="training-samples"
    >
      {#each samples as s (s.id)}
        <label class="flex items-center gap-2">
          <input type="checkbox" checked={selectedSamples.includes(s.id)} onchange={() => toggleSample(s.id)} />
          <span>{s.name}</span>
          <span class="text-muted-foreground">({s.cells.toLocaleString()} cells)</span>
        </label>
      {/each}
    </div>
  </div>
{/snippet}

<form class="mx-auto max-w-3xl space-y-5" onsubmit={submit}>
  <div class="flex items-center justify-between">
    <h1 class="text-lg font-semibold">New training job</h1>
    <button type="button" class="btn" onclick={onCancel}>Back</button>
  </div>

  {#if error}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">{error}</div>
  {/if}

  <div class="card space-y-4">
    <div class="grid gap-4 sm:grid-cols-2">
      <label class="block text-sm">
        <span class="font-medium">Job name</span>
        <input
          type="text"
          bind:value={name}
          placeholder="als-100m-v1"
          class="mt-1 w-full rounded-md border border-border px-3 py-1.5 text-sm"
          required
        />
      </label>

      <label class="block text-sm">
        <span class="font-medium">Base model</span>
        <select bind:value={baseModel} class="mt-1 w-full rounded-md border border-border px-3 py-1.5 font-mono text-sm">
          {#each callableModels as m (m.name)}
            <option value={m.name}>{m.name}</option>
          {/each}
        </select>
        {#if blocked1B}
          <p class="mt-1 text-xs text-red-700">
            1B models exceed single-GPU training memory. Select a 100M base model.
          </p>
        {/if}
      </label>
    </div>

    <div>
      <span class="text-sm font-medium">Recipe</span>
      <div class="mt-1.5 grid gap-2 sm:grid-cols-2">
        {#each [
          { id: 'als-finetune', title: 'ALS fine-tune (Flax)', desc: 'Pre-built Filestore LMDB dataset, global batch 2048 via grad accum' },
          { id: 'als-pretrain', title: 'ALS pretrain (Flax)', desc: 'Fresh Flax init on Filestore LMDB dataset' },
          { id: 'fine-tune', title: 'Ad-hoc fine-tune (Flax)', desc: 'Single or multi-slide uploaded .h5ad samples' },
          { id: 'classifier-fit', title: 'Classifier fit (.skops)', desc: 'StandardScaler + LogisticRegression (fast CPU from existing embeddings)' },
        ] as item (item.id)}
          <button
            type="button"
            class="rounded-md border p-3 text-left text-xs transition {recipe === item.id
              ? 'border-accent bg-accent/5'
              : 'border-border hover:bg-muted/40'}"
            onclick={() => onRecipeChange(item.id as TrainingRecipe)}
          >
            <div class="font-semibold text-foreground">{item.title}</div>
            <div class="mt-0.5 text-muted-foreground">{item.desc}</div>
          </button>
        {/each}
      </div>
    </div>

    {#if isAlsRecipe}
      <div class="space-y-2">
        <label class="block text-sm">
          <span class="font-medium">Filestore LMDB dataset</span>
          <select bind:value={datasetId} class="mt-1 w-full rounded-md border border-border px-3 py-1.5 text-sm">
            <option value="">Select a staged dataset…</option>
            {#each trainingState.datasets as ds (ds.id)}
              <option value={ds.id} disabled={!ds.ready}>
                {ds.name} ({ds.id}){ds.ready ? '' : ' — unstaged'}
              </option>
            {/each}
          </select>
        </label>
        {#if selectedDataset && !selectedDataset.ready}
          <p class="text-xs text-amber-800">
            Dataset is not staged on Filestore yet. Run <code>deploy/gke/web.sh stage-dataset</code> first.
          </p>
        {/if}
        {#if selectedDataset?.has_manifest}
          <label class="flex items-center gap-2 text-xs">
            <input type="checkbox" bind:checked={runAlsEval} />
            <span>Run post-training <code>evaluate_als.py</code> (reconstruction + donor probe)</span>
          </label>
        {/if}
      </div>
    {:else if recipe === 'fine-tune'}
      <div>
        {@render sampleChecklist()}
        <div class="mt-3 grid gap-3 sm:grid-cols-2">
          <label class="block text-sm">
            <span class="font-medium">Gene IDs</span>
            <select bind:value={geneKey} class="mt-1 w-full rounded-md border border-border px-3 py-1.5 text-sm">
              <option value="">the column with Ensembl IDs</option>
              {#each firstSample?.summary.var ?? [] as v (v.name)}<option value={v.name}>{v.name}</option>{/each}
            </select>
          </label>
          <label class="block text-sm">
            <span class="font-medium">Sample column</span>
            <select bind:value={sampleKey} class="mt-1 w-full rounded-md border border-border px-3 py-1.5 text-sm">
              <option value="">none: 1 tissue for each file</option>
              {#each firstSample?.summary.obs ?? [] as col (col.name)}<option value={col.name}>{col.name}</option>{/each}
            </select>
          </label>
        </div>
      </div>
    {:else}
      <div class="grid gap-4 sm:grid-cols-2">
        <label class="block text-sm">
          <span class="font-medium">Existing embeddings (CPU fast path)</span>
          <select class="mt-1 w-full rounded-md border border-border px-3 py-1.5 text-sm" bind:value={fitSource} data-testid="fit-source">
            <option value="">None (compute embeddings on GPU)</option>
            {#each [['batch', 'Embedding batches'], ['run', 'Single embedding runs']] as [group, title] (group)}
              {#if fitSources.some((s) => s.group === group)}
                <optgroup label={title}>
                  {#each fitSources.filter((s) => s.group === group) as s (s.value)}<option value={s.value}>{s.label}</option>{/each}
                </optgroup>
              {/if}
            {/each}
          </select>
        </label>

        <label class="block text-sm">
          <span class="font-medium">Label <code>obs</code> column</span>
          <input
            type="text"
            bind:value={labelKey}
            placeholder="cell_type"
            class="mt-1 w-full rounded-md border border-border px-3 py-1.5 text-sm"
          />
        </label>

        <label class="block text-sm">
          <span class="font-medium">Classifier algorithm</span>
          <select bind:value={classifierAlgo} class="mt-1 w-full rounded-md border border-border px-3 py-1.5 text-sm">
            <option value="logreg">LogisticRegression (balanced, default)</option>
            <option value="sgd">SGDClassifier (log_loss, balanced)</option>
          </select>
        </label>
      </div>
      {#if showsSampleChecklist(recipe, fitSource)}
        {@render sampleChecklist()}
      {/if}
    {/if}
  </div>

  {#if recipe !== 'classifier-fit'}
    <div class="card space-y-4">
      <h2 class="text-sm font-semibold">Training & preemption settings</h2>
      <div class="grid gap-4 sm:grid-cols-3">
        <label class="block text-xs">
          <span class="font-medium">Promote checkpoint</span>
          <select bind:value={promoteCheckpoint} class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm">
            <option value="best_spearman">best_spearman (default)</option>
            <option value="best_loss">best_loss</option>
          </select>
        </label>
        <label class="block text-xs">
          <span class="font-medium">Epochs</span>
          <input type="number" min="1" max="500" bind:value={epochs} class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm" />
        </label>
        <label class="block text-xs">
          <span class="font-medium">Steps / epoch (optional)</span>
          <input type="number" min="1" bind:value={stepsPerEpoch} class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm" />
        </label>
        <label class="block text-xs">
          <span class="font-medium">Micro-batch size</span>
          <input type="number" min="8" max="2048" bind:value={batchSize} class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm" />
        </label>
        <label class="block text-xs">
          <span class="font-medium">Grad accum steps (global {batchSize * gradAccumSteps})</span>
          <input type="number" min="1" max="64" bind:value={gradAccumSteps} class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm" />
        </label>
        <label class="block text-xs">
          <span class="font-medium">Learning rate</span>
          <input type="number" step="0.00001" bind:value={learningRate} class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm" />
        </label>
        <label class="block text-xs">
          <span class="font-medium">Precision</span>
          <select bind:value={precision} class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm">
            <option value="bf16">bf16 (A100/L4)</option>
            <option value="fp16">fp16</option>
            <option value="fp32">fp32</option>
          </select>
        </label>
        <label class="block text-xs">
          <span class="font-medium">Preemption mode</span>
          <select bind:value={preemptMode} class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm">
            <option value="criu">criu (checkpoint/restore)</option>
            <option value="graceful_sigterm">graceful_sigterm (S3 checkpoint)</option>
          </select>
        </label>
        <label class="block text-xs">
          <span class="font-medium">GPU budget (seconds, max {maxCap})</span>
          <input
            type="number"
            min="60"
            max={maxCap}
            bind:value={maxGpuSeconds}
            class="mt-1 w-full rounded-md border border-border px-2.5 py-1.5 text-sm"
          />
        </label>
      </div>
    </div>
  {/if}

  {#if preflight}
    <div class="card space-y-1 text-xs" data-testid="training-preflight">
      <p class={preflight.passed ? 'font-semibold text-emerald-700' : 'font-semibold text-red-700'}>
        {preflight.passed ? 'The checks of the inputs pass.' : 'A check of the inputs has an error: the job cannot start.'}
      </p>
      {#each preflight.checks as item, idx (idx)}
        <p>
          <span class={'font-medium ' + levelClass(item.level)}>{item.code}</span>
          {#if item.sample}<span class="ml-1 text-muted-foreground">[{item.sample}]</span>{/if}
          <span class="ml-1 text-muted-foreground">{item.message}</span>
          {#if item.action === 'run_qc'}<span class="ml-1">Run Preprocess &amp; QC on the Samples page.</span>{/if}
        </p>
      {/each}
    </div>
  {:else if preflightError}
    <p class="text-xs text-muted-foreground">The check of the inputs did not run: {preflightError}</p>
  {/if}

  <div class="flex justify-end gap-2">
    <button type="button" class="btn" onclick={onCancel}>Cancel</button>
    <button type="submit" class="btn btn-accent" disabled={!canSubmit}>
      {submitting ? 'Submitting…' : 'Start training'}
    </button>
  </div>
</form>
