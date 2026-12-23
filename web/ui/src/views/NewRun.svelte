<script lang="ts">
  import { Play, Plus, Upload, X } from 'lucide-svelte'
  import { getJson, getList, send, uploadClassifierSkops } from '../lib/api'
  import { levelClass, needsPreprocess, preprocessSource, preprocessTargets, replaceSelection } from '../lib/checks'
  import {
    buildClampSpec,
    MAX_SIMULATION_STEPS,
    parseClampSpec,
    parseSimulationSteps,
    type ClampRow,
  } from '../lib/clamps'
  import { defaultRadius } from '../lib/models'
  import {
    batchSampleIds,
    bodyEstimate,
    checkBatch,
    classifierNote,
    commonKeys,
    debouncedCheck,
    END_STATES,
    removeBlocked,
    runState,
    startBatch,
    startRun,
  } from '../lib/runs.svelte'
  import type {
    AppConfig,
    Batch,
    BatchCheckRequest,
    BatchCheckResponse,
    ClassifierInfo,
    ModelInfo,
    PreFlightCheckResponse,
    Run,
    RunTask,
    Sample,
    SampleGenesResponse,
    ViewGene,
  } from '../lib/types'
  import { cn, formatBytes, formatGiB, statePillClass } from '../lib/utils'
  import PreprocessModal from './PreprocessModal.svelte'

  interface Props {
    config: AppConfig | null
    models: ModelInfo[]
    initialSampleIds?: string[] // from Samples.svelte: 2 or more IDs open Batch mode (open question 2)
    prefillRun?: Run | null
    prefillBatch?: Batch | null // Run again on a batch row (open question 15)
    onStarted: (started: Run | Batch) => void
    onCancel: () => void
  }

  let { config, models, initialSampleIds = [], prefillRun = null, prefillBatch = null, onStarted, onCancel }: Props =
    $props()

  let samples = $state<Sample[]>([])
  let classifiers = $state<ClassifierInfo[]>([])
  let sampleId = $state('')
  let model = $state('')
  let task = $state<RunTask>('embedding')
  let classifierId = $state('')
  let uploadingClf = $state(false)
  let clfUploadPhase = $state('')
  let clfUploadError = $state('')
  let coordinatesKey = $state('spatial')
  let geneKey = $state('index')
  let sampleKey = $state('')
  // Preprocess & QC replaces the normalize toggle of a run (open question 12). The check of the form blocks a
  // run on a scale that is not CP10K log1p (open question 29).
  let preflight = $state<PreFlightCheckResponse | null>(null)
  let preflightError = $state('')
  let preprocessing = $state<Sample | null>(null)
  const hasBlockingError = $derived(preflight !== null && !preflight.passed)

  let radius = $state('20')
  let knn = $state('')
  let knnRadius = $state('')
  let minCellsPerSample = $state('1')
  let numHops = $state('')
  let cellsPerBatch = $state('')
  let withCentreCells = $state(true)
  let numSteps = $state('1')
  let clampRows = $state<ClampRow[]>([])
  let nextClampId = 1
  let sampleGenes = $state<ViewGene[]>([])
  let genesLoading = $state(false)
  let activeGeneDropdown = $state<number | null>(null)
  const geneCache = new Map<string, ViewGene[]>()

  let submitting = $state(false)
  let error = $state('')

  const validSamples = $derived(
    samples.filter((s) => !s.summary.checks.some((c) => c.level === 'error')),
  )
  const selectedSample = $derived(validSamples.find((s) => s.id === sampleId) ?? null)
  const callableModels = $derived(models.filter((m) => m.callable))
  const selectedModel = $derived(models.find((m) => m.name === model) ?? null)

  const estimate = $derived(selectedSample ? bodyEstimate(selectedSample, config) : null)
  const runsAhead = $derived(
    model ? runState.runs.filter((r) => r.model === model && !END_STATES.includes(r.state)).length : 0,
  )
  const excludedObs = $derived(
    selectedSample
      ? selectedSample.summary.obs.map((c) => c.name).filter((n) => n !== sampleKey)
      : [],
  )
  const geneLabelById = $derived(
    new Map(sampleGenes.map((g) => [g.id, g.symbol ? `${g.symbol} (${g.id})` : g.id])),
  )
  const simulationCheck = $derived.by(() => {
    if (task !== 'simulation') return { spec: undefined as string | undefined, error: '' }
    try {
      parseSimulationSteps(numSteps)
      const spec = buildClampSpec(clampRows)
      return { spec, error: '' }
    } catch (cause) {
      return { spec: undefined, error: cause instanceof Error ? cause.message : String(cause) }
    }
  })

  let mode = $state<'single' | 'batch'>('single')
  let batchIds = $state<string[]>([])
  let batchName = $state('')
  let batchFilter = $state('')
  let missingFromPrefill = $state(0)
  // Batch mode resolves the input keys of each sample: "auto", or 1 key that each sample has (open question 8).
  let coordinatesPolicy = $state('auto')
  let genePolicy = $state('auto')
  let sampleKeyPolicy = $state('')
  let batchCheck = $state<BatchCheckResponse | null>(null)
  let batchCheckError = $state('')
  let batchPreprocess = $state<Sample[] | null>(null)

  const batchSamples = $derived(batchIds.flatMap((id) => samples.filter((s) => s.id === id)))
  const defaultBatchName = $derived(`${task} · ${batchIds.length} samples`)
  const listedSamples = $derived(samples.filter((s) => s.name.toLowerCase().includes(batchFilter.trim().toLowerCase())))
  const policyKeys = $derived({
    coordinates: commonKeys(batchSamples, (s) => s.summary.coordinates),
    genes: commonKeys(batchSamples, (s) => s.summary.var.map((v) => v.name)),
    obs: commonKeys(batchSamples, (s) => s.summary.obs.map((c) => c.name)),
  })
  const blockedItems = $derived(batchCheck?.items.filter((item) => !item.passed) ?? [])
  const qcIds = $derived(blockedItems.filter((item) => item.action === 'run_qc').map((item) => item.sample_id))
  const removable = $derived(removeBlocked(batchIds, batchCheck))
  // The checks that annotate the classifier selector: the checks of the batch, or the check of 1 run.
  const formChecks = $derived(
    mode === 'batch' && batchCheck
      ? [...batchCheck.totals.checks, ...batchCheck.items.flatMap((item) => item.checks)]
      : (preflight?.checks ?? []),
  )

  function addClampRow() {
    const id = nextClampId++
    clampRows = [...clampRows, { id, gene: '', mode: 'knockdown', customValue: '' }]
    activeGeneDropdown = id
  }

  function removeClampRow(id: number) {
    clampRows = clampRows.filter((r) => r.id !== id)
    if (activeGeneDropdown === id) activeGeneDropdown = null
  }

  function matchingGenes(query: string): ViewGene[] {
    const q = query.trim().toLowerCase()
    const list = q
      ? sampleGenes.filter((g) => g.id.toLowerCase().includes(q) || (g.symbol ?? '').toLowerCase().includes(q))
      : sampleGenes
    return list.slice(0, 40)
  }

  function syncSampleDefaults(sample: Sample) {
    coordinatesKey = sample.summary.coordinates[0] ?? 'spatial'
    geneKey = sample.summary.gene_key ?? sample.summary.var[0]?.name ?? 'index'
    sampleKey = ''
  }

  // The arguments of a run or a batch of before, into the fields of the form.
  function applyArguments(args: Record<string, string>) {
    radius = args.radius ?? '20'
    knn = args.knn ?? ''
    knnRadius = args.knn_radius ?? ''
    minCellsPerSample = args.min_cells_per_sample ?? '1'
    numHops = args.num_hops ?? ''
    cellsPerBatch = args.cells_per_batch ?? ''
    withCentreCells = args.with_centre_cells !== 'false'
    numSteps = args.num_steps ?? '1'
    clampRows = parseClampSpec(args.clamps ?? '', 1)
    nextClampId = clampRows.length + 1
  }

  // Batch mode from Run again on a batch row, or from 2 or more samples checked on the Samples page.
  // The finished batch does not change: the form makes a new batch (open question 15).
  function applyPrefill(list: Sample[]): boolean {
    const known = (ids: string[]) => ids.filter((id) => list.some((s) => s.id === id))
    if (prefillBatch) {
      const ids = batchSampleIds(prefillBatch)
      mode = 'batch'
      batchIds = known(ids)
      missingFromPrefill = ids.length - batchIds.length
      model = prefillBatch.model
      task = prefillBatch.task
      classifierId = prefillBatch.classifier_id ?? ''
      coordinatesPolicy = prefillBatch.input_policy.coordinates_key
      genePolicy = prefillBatch.input_policy.gene_key
      sampleKeyPolicy = prefillBatch.input_policy.sample_key ?? ''
      applyArguments(prefillBatch.arguments)
      return true
    }
    if (initialSampleIds.length >= 2) {
      mode = 'batch'
      batchIds = known(initialSampleIds).slice(0, 64)
      return true
    }
    return false
  }

  $effect(() => {
    getList<ClassifierInfo>('/classifiers', 'classifiers')
      .then((list) => {
        classifiers = list
        if (!classifierId && classifiers.length > 0) classifierId = classifiers[0].id
      })
      .catch((cause) => {
        clfUploadError = `The classifiers did not load: ${cause instanceof Error ? cause.message : String(cause)}`
      })
    getJson<Sample[]>('/samples?compact=1')
      .then((list) => {
        samples = list
        const valid = list.filter((s) => !s.summary.checks.some((c) => c.level === 'error'))
        if (applyPrefill(list)) return
        if (prefillRun) {
          sampleId = prefillRun.sample_id
          model = prefillRun.model
          task = prefillRun.task
          classifierId = prefillRun.classifier_id ?? ''
          coordinatesKey = prefillRun.input.coordinates_key
          geneKey = prefillRun.input.gene_key
          sampleKey = prefillRun.input.sample_key ?? ''
          applyArguments(prefillRun.arguments)
          return
        }
        const preferred = valid.find((s) => s.id === initialSampleIds[0]) ?? valid[0]
        if (preferred && !sampleId) {
          sampleId = preferred.id
          syncSampleDefaults(preferred)
        }
      })
      .catch((cause) => (error = cause instanceof Error ? cause.message : String(cause)))
  })

  $effect(() => {
    if (!model && callableModels.length > 0) {
      model = callableModels[0].name
    }
  })

  // A new model brings its own radius, unless the person has changed the radius.
  let radiusDefault = '20'
  $effect(() => {
    const next = String(defaultRadius(model))
    if (next === radiusDefault) return
    if (radius.trim() === radiusDefault || radius.trim() === '') radius = next
    radiusDefault = next
  })

  $effect(() => {
    const geneSample = mode === 'batch' ? (batchSamples[0] ?? null) : selectedSample
    const geneSampleKey =
      mode !== 'batch' ? geneKey : genePolicy !== 'auto' ? genePolicy : (geneSample?.summary.gene_key ?? 'index')
    if (task !== 'simulation' || !geneSample) {
      return
    }
    const cacheKey = `${geneSample.id}:${geneSampleKey}`
    const cached = geneCache.get(cacheKey)
    if (cached) {
      sampleGenes = cached
      return
    }
    let cancelled = false
    genesLoading = true
    getJson<SampleGenesResponse>(`/samples/${geneSample.id}/genes?gene_key=${encodeURIComponent(geneSampleKey)}`)
      .then((res) => {
        if (!cancelled) {
          geneCache.set(cacheKey, res.genes)
          sampleGenes = res.genes
        }
      })
      .catch(() => {
        if (!cancelled) sampleGenes = []
      })
      .finally(() => {
        if (!cancelled) genesLoading = false
      })
    return () => {
      cancelled = true
    }
  })

  function formArguments(): Record<string, unknown> {
    const args: Record<string, unknown> = {}
    const rVal = parseOptionalFloat(radius)
    if (rVal !== undefined) args.radius = rVal
    const knnVal = parseOptionalInt(knn)
    if (knnVal !== undefined) args.knn = knnVal
    const krVal = parseOptionalInt(knnRadius)
    if (krVal !== undefined) args.knn_radius = krVal
    const mcVal = parseOptionalInt(minCellsPerSample)
    if (mcVal !== undefined) args.min_cells_per_sample = mcVal
    const nhVal = parseOptionalInt(numHops)
    if (nhVal !== undefined) args.num_hops = nhVal
    const cbVal = parseOptionalInt(cellsPerBatch)
    if (cbVal !== undefined) args.cells_per_batch = cbVal
    if (task === 'embedding') args.with_centre_cells = withCentreCells
    if (task === 'simulation') {
      const stepsVal = parseSimulationSteps(numSteps)
      if (stepsVal !== undefined) args.num_steps = stepsVal
      const clampsVal = buildClampSpec(clampRows)
      if (clampsVal !== undefined) args.clamps = clampsVal
    }
    return args
  }

  // The check of the form, 300 ms after the last edit. It reads no part of X and wakes no model.
  $effect(() => {
    if (mode !== 'single' || !selectedSample || !model) {
      preflight = null
      return
    }
    let payload: Record<string, unknown>
    try {
      payload = {
        sample_id: selectedSample.id,
        model,
        task,
        arguments: formArguments(),
        input: { coordinates_key: coordinatesKey, gene_key: geneKey, sample_key: sampleKey || null },
      }
    } catch {
      preflight = null
      return
    }
    let cancelled = false
    const timer = setTimeout(() => {
      send<PreFlightCheckResponse>('POST', '/runs/check', payload)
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

  function batchRequest(): BatchCheckRequest {
    return {
      sample_ids: [...batchIds],
      model,
      task,
      classifier_id: task === 'classification' ? classifierId || null : null,
      arguments: formArguments(),
      input_policy: { coordinates_key: coordinatesPolicy, gene_key: genePolicy, sample_key: sampleKeyPolicy || null },
    }
  }

  // The check of the batch, 300 ms after the last edit. It reads no part of X and wakes no model.
  $effect(() => {
    if (mode !== 'batch' || !model || batchIds.length < 2 || batchIds.length > 64) {
      batchCheck = null
      return
    }
    let request: BatchCheckRequest
    try {
      request = batchRequest() // formArguments() throws on a bad number: no check until the field is valid
    } catch {
      batchCheck = null
      return
    }
    return debouncedCheck(
      300,
      () => checkBatch(request),
      (result, message) => {
        batchCheck = result
        batchCheckError = message
      },
    )
  })

  function setMode(next: 'single' | 'batch') {
    mode = next
    if (next === 'batch' && batchIds.length === 0 && sampleId) batchIds = [sampleId]
    if (next === 'single' && validSamples.some((s) => s.id === batchIds[0])) sampleId = batchIds[0]
  }

  function toggleBatchSample(id: string) {
    if (batchIds.includes(id)) batchIds = batchIds.filter((x) => x !== id)
    else if (batchIds.length < 64) batchIds = [...batchIds, id]
  }

  // Preprocess & QC (B): batch PreprocessModal over the raw sources of the blocked samples with action run_qc.
  function openBatchQc() {
    const { targets } = preprocessTargets(
      samples.filter((s) => qcIds.includes(s.id)),
      samples,
    )
    if (targets.length) batchPreprocess = targets
  }

  function onDerivedMany(created: Sample[], replaced: Record<string, string>) {
    batchPreprocess = null
    batchIds = replaceSelection(batchIds, samples, replaced)
    samples = [...created, ...samples.filter((s) => !created.some((c) => c.id === s.id))]
  }

  async function submitBatch() {
    if (submitting || !batchCheck?.passed) return
    if (task === 'classification' && !classifierId) {
      error = 'Select or upload a .skops classifier first.'
      return
    }
    error = ''
    submitting = true
    try {
      onStarted(await startBatch({ ...batchRequest(), name: batchName.trim() || defaultBatchName }))
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause) // 400: a failed check. 507: the data directory is full.
    } finally {
      submitting = false
    }
  }

  function openPreprocess() {
    if (!selectedSample) return
    const source = preprocessSource(selectedSample, samples)
    if (source) preprocessing = source
  }

  function onDerived(sample: Sample) {
    preprocessing = null
    samples = [sample, ...samples.filter((s) => s.id !== sample.id)]
    sampleId = sample.id
    syncSampleDefaults(sample)
  }

  function parseOptionalInt(text: string): number | undefined {
    const t = text.trim()
    if (!t) return undefined
    const n = Number(t)
    if (!Number.isInteger(n) || n < 0) throw new Error(`Expected non-negative integer, got "${t}"`)
    return n
  }

  function parseOptionalFloat(text: string): number | undefined {
    const t = text.trim()
    if (!t) return undefined
    const n = Number(t)
    if (!Number.isFinite(n) || n <= 0) throw new Error(`Expected positive number, got "${t}"`)
    return n
  }

  async function onClassifierFile(event: Event) {
    const input = event.currentTarget as HTMLInputElement
    const file = input.files?.[0]
    if (!file) return
    uploadingClf = true
    clfUploadPhase = ''
    clfUploadError = ''
    try {
      const baseName = file.name.replace(/\.skops$/i, '') || 'uploaded-classifier'
      const created = await uploadClassifierSkops(file, baseName, model || undefined, (state) => {
        clfUploadPhase = state
      })
      classifiers = [created, ...classifiers.filter((c) => c.id !== created.id)]
      classifierId = created.id
    } catch (cause) {
      clfUploadError = cause instanceof Error ? cause.message : String(cause)
    } finally {
      uploadingClf = false
      clfUploadPhase = ''
      input.value = ''
    }
  }

  async function submit(event: SubmitEvent) {
    event.preventDefault()
    if (mode === 'batch') return void submitBatch()
    if (!selectedSample || !model || estimate?.form === 'none' || hasBlockingError) return
    if (task === 'classification' && !classifierId) {
      error = 'Select or upload a .skops classifier first.'
      return
    }
    error = ''
    submitting = true
    try {
      const args = formArguments()

      const created = await startRun({
        sample_id: selectedSample.id,
        model,
        task,
        classifier_id: task === 'classification' ? classifierId : undefined,
        arguments: args,
        input: {
          coordinates_key: coordinatesKey,
          gene_key: geneKey,
          sample_key: sampleKey || null,
        },
      })
      onStarted(created)
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    } finally {
      submitting = false
    }
  }
</script>

<form class="grid grid-cols-1 gap-5 lg:grid-cols-12" onsubmit={submit}>
  <div class="space-y-4 lg:col-span-7">
    <div class="card space-y-3">
      <div class="flex items-center justify-between">
        <h2 class="text-sm font-semibold">New run</h2>
        <div class="inline-flex overflow-hidden rounded-md border border-border bg-white" role="radiogroup" aria-label="Mode">
          {#each [['single', '1 sample'], ['batch', mode === 'batch' ? `Batch (${batchIds.length} samples)` : 'Batch (2 to 64 samples)']] as [id, label] (id)}
            <button
              type="button"
              role="radio"
              aria-checked={mode === id}
              onclick={() => setMode(id as 'single' | 'batch')}
              class={cn(
                'border-r border-border px-3 py-1 text-xs font-medium last:border-r-0',
                mode === id ? 'bg-accent text-white' : 'text-muted-foreground hover:bg-muted',
              )}
            >
              {label}
            </button>
          {/each}
        </div>
      </div>

      {#if mode === 'batch'}
        <label class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
          <span class="text-sm text-muted-foreground sm:col-span-3">Batch name</span>
          <input
            class="rounded-md border border-border px-3 py-1.5 text-sm sm:col-span-9"
            bind:value={batchName}
            placeholder={defaultBatchName}
            data-testid="batch-name"
          />
        </label>
        <div class="space-y-1.5" data-testid="batch-samples">
          <div class="flex items-center gap-2 text-sm">
            <span class="text-muted-foreground">Cohort samples ({batchIds.length} of {samples.length} selected · max 64)</span>
            <input
              class="ml-auto w-44 rounded-md border border-border px-2 py-1 text-xs"
              bind:value={batchFilter}
              placeholder="Filter samples..."
            />
          </div>
          {#if missingFromPrefill > 0}
            <p class="text-xs text-amber-800">
              {missingFromPrefill} samples of the batch were deleted. The form leaves them out.
            </p>
          {/if}
          <div class="max-h-56 space-y-1 overflow-y-auto rounded-md border border-border p-2 text-xs">
            {#each listedSamples as s (s.id)}
              {@const est = bodyEstimate(s, config)}
              <label class={cn('flex items-center gap-2', blockedItems.some((i) => i.sample_id === s.id) && 'text-red-700')}>
                <input
                  type="checkbox"
                  data-testid="batch-sample-check"
                  checked={batchIds.includes(s.id)}
                  onchange={() => toggleBatchSample(s.id)}
                />
                <span class="min-w-0 flex-1 truncate">{s.name}</span>
                <span class="tabular-nums text-muted-foreground">
                  {s.cells.toLocaleString()} cells · {s.genes.toLocaleString()} genes
                </span>
                <span class="badge">{s.summary.detected_scale ?? 'not scanned'}</span>
                <span class="text-muted-foreground">{est.form} · {formatBytes(est.bytes)}</span>
              </label>
            {/each}
          </div>
        </div>
      {:else}
        <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
          <label for="run-sample" class="text-sm text-muted-foreground sm:col-span-3">Sample</label>
          <div class="sm:col-span-9">
            <select
              id="run-sample"
              bind:value={sampleId}
              onchange={() => {
                const s = validSamples.find((x) => x.id === sampleId)
                if (s) syncSampleDefaults(s)
              }}
              class="w-full rounded-md border border-border bg-white px-3 py-1.5 text-sm"
            >
              {#if validSamples.length === 0}
                <option value="">No eligible samples</option>
              {/if}
              {#each validSamples as s (s.id)}
                <option value={s.id}>{s.name} ({s.cells.toLocaleString()} cells)</option>
              {/each}
            </select>
          </div>
        </div>
      {/if}

      <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
        <label for="run-model" class="text-sm text-muted-foreground sm:col-span-3">Model</label>
        <div class="flex items-center gap-2 sm:col-span-9">
          <select
            id="run-model"
            bind:value={model}
            class="w-full rounded-md border border-border bg-white px-3 py-1.5 font-mono text-sm"
          >
            {#if models.length === 0}
              <option value="">No models available</option>
            {/if}
            {#each models as m (m.name)}
              <option value={m.name} disabled={!m.callable}>
                {m.name}{m.callable ? '' : ' (other namespace — not callable)'}
              </option>
            {/each}
          </select>
          {#if selectedModel?.state}
            <span class={cn('badge shrink-0 font-semibold', statePillClass(selectedModel.state))}>
              {selectedModel.state}
            </span>
          {/if}
        </div>
      </div>

      <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
        <span class="text-sm text-muted-foreground sm:col-span-3">Task</span>
        <div class="flex flex-wrap items-center gap-4 text-sm sm:col-span-9">
          <label class="inline-flex items-center gap-1.5">
            <input type="radio" name="task" value="embedding" bind:group={task} />
            Embedding
          </label>
          <label class="inline-flex items-center gap-1.5">
            <input type="radio" name="task" value="simulation" bind:group={task} />
            Simulation
          </label>
          <label class="inline-flex items-center gap-1.5">
            <input type="radio" name="task" value="classification" bind:group={task} />
            Classification
          </label>
        </div>
      </div>

      {#if task === 'simulation'}
        <div class="space-y-3 border-t border-border pt-3" data-testid="simulation-params">
          <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
            <label for="run-num-steps" class="text-sm text-muted-foreground sm:col-span-3">Time steps</label>
            <div class="flex flex-wrap items-center gap-2 sm:col-span-9">
              <input
                id="run-num-steps"
                data-testid="sim-num-steps"
                type="text"
                inputmode="numeric"
                bind:value={numSteps}
                placeholder="1"
                class="w-24 rounded-md border border-border bg-white px-2.5 py-1.5 text-sm tabular-nums"
              />
              <div class="flex items-center gap-1">
                {#each ['1', '5', '10', '30'] as preset (preset)}
                  <button
                    type="button"
                    class={cn(
                      'rounded border px-2 py-0.5 text-xs tabular-nums transition-colors',
                      numSteps.trim() === preset
                        ? 'border-accent bg-accent/10 font-semibold text-accent'
                        : 'border-border bg-white text-muted-foreground hover:bg-muted',
                    )}
                    onclick={() => (numSteps = preset)}
                  >
                    {preset}
                  </button>
                {/each}
              </div>
              <span class="text-xs text-muted-foreground">
                1–{MAX_SIMULATION_STEPS}; intermediate steps are saved for playback
              </span>
            </div>
          </div>

          <div class="grid grid-cols-1 items-start gap-2 sm:grid-cols-12">
            <span class="pt-1 text-sm text-muted-foreground sm:col-span-3">Gene perturbation</span>
            <div class="space-y-2 sm:col-span-9">
              {#if clampRows.length === 0}
                <p class="text-xs text-muted-foreground">
                  None (unperturbed). Clamp 1 or more genes to a fixed log1p expression on every cell across all steps.
                </p>
              {:else}
                <div class="space-y-2">
                  {#each clampRows as row (row.id)}
                    {@const matches = activeGeneDropdown === row.id ? matchingGenes(row.gene) : []}
                    <div class="flex flex-wrap items-center gap-2" data-testid="clamp-row">
                      <div class="relative min-w-44 flex-1">
                        <input
                          type="text"
                          data-testid="clamp-gene-input"
                          bind:value={row.gene}
                          onfocus={() => (activeGeneDropdown = row.id)}
                          onblur={() => setTimeout(() => { if (activeGeneDropdown === row.id) activeGeneDropdown = null }, 150)}
                          placeholder={genesLoading ? 'Loading genes…' : 'Gene symbol or ID'}
                          class="w-full rounded-md border border-border bg-white px-2.5 py-1.5 font-mono text-xs"
                          autocomplete="off"
                        />
                        {#if activeGeneDropdown === row.id && matches.length > 0}
                          <div
                            class="absolute left-0 right-0 top-full z-20 mt-1 max-h-48 overflow-y-auto rounded-md border border-border bg-white shadow-md"
                            data-testid="clamp-gene-dropdown"
                          >
                            {#each matches as g (g.id)}
                              <button
                                type="button"
                                class="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-xs hover:bg-muted"
                                onmousedown={(e) => {
                                  e.preventDefault()
                                  row.gene = mode === 'batch' ? (g.symbol ?? g.id) : g.id
                                  activeGeneDropdown = null
                                }}
                              >
                                <span class="font-mono font-medium">{g.symbol ?? g.id}</span>
                                {#if g.symbol}
                                  <span class="font-mono text-[11px] text-muted-foreground">{g.id}</span>
                                {/if}
                              </button>
                            {/each}
                          </div>
                        {/if}
                      </div>

                      <select
                        data-testid="clamp-mode-select"
                        bind:value={row.mode}
                        class="rounded-md border border-border bg-white px-2.5 py-1.5 text-xs"
                      >
                        <option value="knockdown">Knockdown (NKD, −9.21)</option>
                        <option value="overexpress">Overexpress (1e4, +9.21)</option>
                        <option value="custom">Custom (log1p)</option>
                      </select>

                      {#if row.mode === 'custom'}
                        <input
                          type="text"
                          data-testid="clamp-value-input"
                          bind:value={row.customValue}
                          placeholder="0.0"
                          class="w-20 rounded-md border border-border bg-white px-2 py-1.5 font-mono text-xs tabular-nums"
                        />
                      {/if}

                      <button
                        type="button"
                        class="rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
                        title="Remove perturbation"
                        aria-label="Remove perturbation"
                        onclick={() => removeClampRow(row.id)}
                      >
                        <X class="h-4 w-4" />
                      </button>
                    </div>
                  {/each}
                </div>
              {/if}

              <div class="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  class="btn text-xs"
                  data-testid="add-clamp-btn"
                  onclick={addClampRow}
                >
                  <Plus class="h-3.5 w-3.5" />
                  {clampRows.length === 0 ? 'Add gene perturbation' : 'Add another gene'}
                </button>
                {#if simulationCheck.spec}
                  <span class="font-mono text-xs text-muted-foreground" data-testid="clamp-spec-preview">
                    clamps={simulationCheck.spec}
                  </span>
                {/if}
              </div>

              {#if simulationCheck.error}
                <p class="text-xs text-red-700" role="alert">{simulationCheck.error}</p>
              {/if}
            </div>
          </div>
        </div>
      {/if}

      {#if task === 'classification'}
        <div class="grid grid-cols-1 items-start gap-2 sm:grid-cols-12">
          <label for="run-classifier" class="pt-1.5 text-sm text-muted-foreground sm:col-span-3">Classifier</label>
          <div class="space-y-2 sm:col-span-9">
            <div class="flex flex-wrap items-center gap-2">
              <select
                id="run-classifier"
                bind:value={classifierId}
                class="min-w-52 flex-1 rounded-md border border-border bg-white px-3 py-1.5 text-sm"
              >
                {#if classifiers.length === 0}
                  <option value="">No classifiers registered yet</option>
                {/if}
                {#each classifiers as c (c.id)}
                  <option value={c.id}>
                    {c.name} ({c.classes.length} classes{c.hidden_size ? `, dim ${c.hidden_size}` : ''}){classifierNote(
                      c,
                      formChecks,
                    )}
                  </option>
                {/each}
              </select>
              <label class="btn cursor-pointer text-xs">
                <Upload class="h-3.5 w-3.5" />
                {uploadingClf ? (clfUploadPhase ? `Validating (${clfUploadPhase})…` : 'Uploading…') : 'Upload .skops'}
                <input type="file" accept=".skops" class="hidden" onchange={onClassifierFile} disabled={uploadingClf} />
              </label>
            </div>
            {#if clfUploadError}
              <p class="text-xs text-red-700">{clfUploadError}</p>
            {/if}
            <p class="text-xs text-muted-foreground">
              Dynamic classifier runs always use URI form (<code>classifier_uri</code> + <code>.npz</code> output).
            </p>
          </div>
        </div>
      {/if}
    </div>

    <div class="card space-y-3">
      <h2 class="text-sm font-semibold">Input</h2>

      {#if mode === 'batch'}
        <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
          <label for="run-coords" class="text-sm text-muted-foreground sm:col-span-3">Coordinates</label>
          <div class="flex items-center gap-2 sm:col-span-9">
            <select
              id="run-coords"
              bind:value={coordinatesPolicy}
              class="rounded-md border border-border bg-white px-3 py-1.5 font-mono text-sm"
            >
              <option value="auto">auto (spatial first)</option>
              {#each policyKeys.coordinates as key (key)}<option value={key}>obsm["{key}"]</option>{/each}
            </select>
            <span class="text-xs text-muted-foreground">in micrometres</span>
          </div>
        </div>

        <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
          <label for="run-genes" class="text-sm text-muted-foreground sm:col-span-3">Gene IDs</label>
          <div class="flex flex-wrap items-center gap-2 sm:col-span-9">
            <select id="run-genes" bind:value={genePolicy} class="rounded-md border border-border bg-white px-3 py-1.5 text-sm">
              <option value="auto">auto (gene_key or var.index)</option>
              {#each policyKeys.genes as name (name)}
                <option value={name}>{name === 'index' ? 'index of var' : `var["${name}"]`}</option>
              {/each}
            </select>
          </div>
        </div>

        <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
          <label for="run-skey" class="text-sm text-muted-foreground sm:col-span-3">Sample key</label>
          <div class="flex flex-wrap items-center gap-2 sm:col-span-9">
            <select
              id="run-skey"
              bind:value={sampleKeyPolicy}
              class="rounded-md border border-border bg-white px-3 py-1.5 text-sm"
            >
              <option value="">none: 1 tissue per sample file</option>
              {#each policyKeys.obs as name (name)}<option value={name}>{name}</option>{/each}
            </select>
            <span class="text-xs text-muted-foreground">a column of obs that each checked sample has</span>
          </div>
        </div>
      {:else}
        <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
          <label for="run-coords" class="text-sm text-muted-foreground sm:col-span-3">Coordinates</label>
          <div class="flex items-center gap-2 sm:col-span-9">
            <select
              id="run-coords"
              bind:value={coordinatesKey}
              class="rounded-md border border-border bg-white px-3 py-1.5 font-mono text-sm"
            >
              {#each selectedSample?.summary.coordinates ?? ['spatial'] as key (key)}
                <option value={key}>obsm["{key}"]</option>
              {/each}
            </select>
            <span class="text-xs text-muted-foreground">in micrometres</span>
          </div>
        </div>

        <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
          <label for="run-genes" class="text-sm text-muted-foreground sm:col-span-3">Gene IDs</label>
          <div class="flex flex-wrap items-center gap-2 sm:col-span-9">
            <select
              id="run-genes"
              bind:value={geneKey}
              class="rounded-md border border-border bg-white px-3 py-1.5 text-sm"
            >
              {#each selectedSample?.summary.var ?? [{ name: 'index', first: [] }] as v (v.name)}
                <option value={v.name}>{v.name === 'index' ? 'index of var' : `var["${v.name}"]`}</option>
              {/each}
            </select>
            {#if selectedSample}
              {@const currentVar = selectedSample.summary.var.find((v) => v.name === geneKey)}
              {#if currentVar && currentVar.first.length}
                <span class="font-mono text-xs text-muted-foreground">{currentVar.first.join(', ')}</span>
              {/if}
            {/if}
          </div>
        </div>

        <div class="grid grid-cols-1 items-center gap-2 sm:grid-cols-12">
          <label for="run-skey" class="text-sm text-muted-foreground sm:col-span-3">Sample key</label>
          <div class="flex flex-wrap items-center gap-2 sm:col-span-9">
            <select
              id="run-skey"
              bind:value={sampleKey}
              class="rounded-md border border-border bg-white px-3 py-1.5 text-sm"
            >
              <option value="">none: 1 tissue</option>
              {#each selectedSample?.summary.obs ?? [] as col (col.name)}
                <option value={col.name}>{col.name}</option>
              {/each}
            </select>
            <span class="text-xs text-muted-foreground">a column of obs that names the tissue of each cell</span>
          </div>
        </div>

        {#if selectedSample && needsPreprocess(selectedSample)}
          <div class="rounded-md border border-amber-200 border-l-4 border-l-amber-500 bg-amber-50 p-3 text-xs text-amber-950">
            <p class="font-semibold">The scale of X is {selectedSample.summary.detected_scale ?? 'not CP10K log1p'}.</p>
            <p class="mt-1">A run reads log1p of counts normalized to 10,000. Make a sample with Preprocess &amp; QC.</p>
            <button type="button" class="btn mt-1.5 text-xs" onclick={openPreprocess}>Preprocess &amp; QC</button>
          </div>
        {/if}
      {/if}
    </div>

    <div class="card space-y-3">
      <h2 class="text-sm font-semibold">Arguments</h2>
      <div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <label class="flex items-center justify-between gap-2 text-sm">
          <span class="font-mono text-xs text-muted-foreground">radius</span>
          <input
            type="text"
            bind:value={radius}
            class="w-36 rounded-md border border-border px-2.5 py-1 text-sm"
            placeholder={String(defaultRadius(model))}
            title="The model was trained with radius {defaultRadius(model)}"
          />
        </label>
        <label class="flex items-center justify-between gap-2 text-sm">
          <span class="font-mono text-xs text-muted-foreground">num_hops</span>
          <input
            type="text"
            bind:value={numHops}
            class="w-36 rounded-md border border-border px-2.5 py-1 text-sm"
            placeholder="server default"
          />
        </label>
        <label class="flex items-center justify-between gap-2 text-sm">
          <span class="font-mono text-xs text-muted-foreground">knn</span>
          <input
            type="text"
            bind:value={knn}
            class="w-36 rounded-md border border-border px-2.5 py-1 text-sm"
            placeholder="server default"
          />
        </label>
        <label class="flex items-center justify-between gap-2 text-sm">
          <span class="font-mono text-xs text-muted-foreground">cells_per_batch</span>
          <input
            type="text"
            bind:value={cellsPerBatch}
            class="w-36 rounded-md border border-border px-2.5 py-1 text-sm"
            placeholder="server default"
          />
        </label>
        <label class="flex items-center justify-between gap-2 text-sm">
          <span class="font-mono text-xs text-muted-foreground">knn_radius</span>
          <input
            type="text"
            bind:value={knnRadius}
            class="w-36 rounded-md border border-border px-2.5 py-1 text-sm"
            placeholder="server default"
          />
        </label>
        <label class="flex items-center justify-between gap-2 text-sm">
          <span class="font-mono text-xs text-muted-foreground">with_centre_cells</span>
          <span class="flex w-36 items-center gap-2">
            <input type="checkbox" bind:checked={withCentreCells} disabled={task !== 'embedding'} />
            <span class="text-xs text-muted-foreground">embedding only</span>
          </span>
        </label>
        <label class="flex items-center justify-between gap-2 text-sm">
          <span class="font-mono text-xs text-muted-foreground">min_cells_per_sample</span>
          <input
            type="text"
            bind:value={minCellsPerSample}
            class="w-36 rounded-md border border-border px-2.5 py-1 text-sm"
            placeholder="1"
          />
        </label>
      </div>
    </div>
  </div>

  <div class="lg:col-span-5">
    {#if mode === 'batch'}
      <div class="card space-y-3" data-testid="batch-request">
        <h2 class="text-sm font-semibold">The batch request</h2>
        {#if batchCheck}
          {@const t = batchCheck.totals}
          <table class="w-full border-collapse text-sm">
            <tbody>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Selected samples</td>
                <td class="py-2 text-right tabular-nums">{t.samples} samples</td>
              </tr>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Total cells</td>
                <td class="py-2 text-right tabular-nums">{t.cells.toLocaleString()} cells</td>
              </tr>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Request transfer</td>
                <td class="py-2 text-right">
                  about {formatBytes(t.estimated_request_bytes)} ({t.body_runs} body, {t.uri_runs} uri)
                </td>
              </tr>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Estimated output</td>
                <td class="py-2 text-right" data-testid="batch-output">
                  {formatBytes(t.estimated_output_bytes)} · data {formatGiB(t.used_bytes)} + {formatGiB(
                    t.estimated_output_bytes,
                  )} of {formatGiB(t.max_data_bytes)}
                  ({formatBytes(Math.max(0, t.max_data_bytes - t.used_bytes))} free)
                </td>
              </tr>
              <tr>
                <td class="py-2 text-muted-foreground">Runs ahead on model</td>
                <td class="py-2 text-right tabular-nums">{runsAhead}</td>
              </tr>
            </tbody>
          </table>
          <div class="space-y-1 rounded-md border border-border p-3 text-xs" data-testid="batch-preflight">
            <p class={cn('font-semibold', batchCheck.passed ? 'text-emerald-700' : 'text-red-700')}>
              {t.samples - t.blocked_samples} of {t.samples} samples pass.{t.blocked_samples
                ? ` ${t.blocked_samples} samples are blocked.`
                : ''}
            </p>
            {#each t.checks as item, idx (idx)}
              <p>
                <span class={cn('font-medium', levelClass(item.level))}>{item.code}</span>
                <span class="text-muted-foreground">{item.message}</span>
              </p>
            {/each}
            {#each [...blockedItems, ...batchCheck.items.filter((i) => i.passed && i.checks.length > 0)] as item (item.sample_id)}
              <p>
                <span class="font-medium">{item.sample_name}</span>
                {#each item.checks as c, idx (idx)}
                  <span class="ml-1"><span class={levelClass(c.level)}>{c.code}</span> {c.message}</span>
                {/each}
              </p>
            {/each}
            {#if blockedItems.length}
              <div class="flex flex-wrap gap-2 pt-1">
                <button type="button" class="btn text-xs" disabled={qcIds.length === 0} onclick={openBatchQc}>
                  Preprocess &amp; QC ({qcIds.length})
                </button>
                <button
                  type="button"
                  class="btn text-xs"
                  disabled={!removable}
                  onclick={() => removable && (batchIds = removable)}
                >
                  Remove blocked ({blockedItems.length})
                </button>
              </div>
            {/if}
          </div>
        {:else if batchCheckError}
          <p class="text-xs text-muted-foreground">The check of the batch did not run: {batchCheckError}</p>
        {:else}
          <p class="text-xs text-muted-foreground">Check 2 to 64 samples.</p>
        {/if}
        {#if error}
          <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800" role="alert">{error}</div>
        {/if}
        <div class="flex items-center gap-2 pt-1">
          <button
            type="submit"
            class="btn btn-accent"
            disabled={submitting || !batchCheck?.passed || Boolean(simulationCheck.error)}
          >
            <Play class="h-4 w-4" />
            {submitting ? 'Starting…' : `Start ${batchIds.length} runs`}
          </button>
          <button type="button" class="btn" onclick={onCancel}>Cancel</button>
        </div>
      </div>
    {:else}
      <div class="card space-y-3">
        <h2 class="text-sm font-semibold">The request</h2>

        {#if selectedSample && estimate}
          <table class="w-full border-collapse text-sm">
            <tbody>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Cells</td>
                <td class="py-2 text-right tabular-nums">{selectedSample.cells.toLocaleString()}</td>
              </tr>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Genes</td>
                <td class="py-2 text-right tabular-nums">{selectedSample.genes.toLocaleString()}</td>
              </tr>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Body</td>
                <td class="py-2 text-right tabular-nums">about {formatBytes(estimate.bytes)}</td>
              </tr>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Form</td>
                <td class="py-2 text-right">
                  {#if estimate.form === 'body'}
                    body: under the limit of 256 MiB
                  {:else if estimate.form === 'uri'}
                    uri: through S3 bucket
                  {:else}
                    <span class="font-medium text-red-700">
                      above limit ({formatBytes(estimate.bytes)} vs {formatBytes(config?.body_limit ?? 256 * 2 ** 20)})
                    </span>
                  {/if}
                </td>
              </tr>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">In the body</td>
                <td class="py-2 text-right">
                  X, gene IDs, coordinates{sampleKey ? `, obs: ${sampleKey}` : ''}
                </td>
              </tr>
              <tr class="border-b border-border">
                <td class="py-2 text-muted-foreground">Not in the body</td>
                <td class="py-2 text-right text-muted-foreground">
                  {excludedObs.length ? `obs: ${excludedObs.join(', ')}` : 'none'}
                </td>
              </tr>
              {#if task === 'simulation'}
                <tr class="border-b border-border">
                  <td class="py-2 text-muted-foreground">Time steps</td>
                  <td class="py-2 text-right tabular-nums">{numSteps.trim() || '1'}</td>
                </tr>
                <tr class="border-b border-border">
                  <td class="py-2 text-muted-foreground">Perturbation</td>
                  <td class="py-2 text-right font-mono text-xs">
                    {#if simulationCheck.spec}
                      {clampRows
                        .filter((r) => r.gene.trim())
                        .map((r) => {
                          const label = geneLabelById.get(r.gene.trim()) ?? r.gene.trim()
                          const tok = r.mode === 'knockdown' ? 'NKD' : r.mode === 'overexpress' ? '1e4' : r.customValue.trim()
                          return `${label}: ${tok}`
                        })
                        .join(' + ')}
                    {:else}
                      none
                    {/if}
                  </td>
                </tr>
              {/if}
              <tr>
                <td class="py-2 text-muted-foreground">Runs ahead</td>
                <td class="py-2 text-right tabular-nums">{runsAhead}</td>
              </tr>
            </tbody>
          </table>
        {/if}

        {#if selectedModel?.state === 'parked'}
          <div class="rounded-md border border-border border-l-4 border-l-slate-400 bg-muted/50 p-3 text-xs text-muted-foreground">
            The model is parked. The first request wakes it, and the run shows
            <span class="badge mx-0.5 bg-amber-100 font-semibold text-amber-900">waiting</span>
            when the wake is longer than the hold of Switchyard.
          </div>
        {/if}

        {#if preflight}
          <div class="space-y-1 rounded-md border border-border p-3 text-xs" data-testid="preflight">
            <p class={cn('font-semibold', preflight.passed ? 'text-emerald-700' : 'text-red-700')}>
              {preflight.passed ? 'The checks pass.' : 'A check has an error: the run cannot start.'}
            </p>
            {#each preflight.checks as item, idx (idx)}
              <div class="flex items-start justify-between gap-2">
                <span>
                  <span class={cn('font-medium', levelClass(item.level))}>{item.code}</span>
                  <span class="ml-1 text-muted-foreground">{item.message}</span>
                </span>
                {#if item.action === 'run_qc'}
                  <button type="button" class="btn shrink-0 text-xs" onclick={openPreprocess}>Preprocess &amp; QC</button>
                {/if}
              </div>
            {/each}
          </div>
        {:else if preflightError}
          <p class="text-xs text-muted-foreground">The check of the form did not run: {preflightError}</p>
        {/if}

        {#if error}
          <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800" role="alert">
            {error}
          </div>
        {/if}

        <div class="flex items-center gap-2 pt-1">
          {#if estimate?.form !== 'none'}
            <button
              type="submit"
              class="btn btn-accent"
              disabled={submitting || !selectedSample || !model || hasBlockingError || Boolean(simulationCheck.error)}
            >
              <Play class="h-4 w-4" />
              {submitting ? 'Starting…' : 'Start the run'}
            </button>
          {/if}
          <button type="button" class="btn" onclick={onCancel}>Cancel</button>
        </div>
      </div>
    {/if}
  </div>
</form>

{#if preprocessing}
  <PreprocessModal
    parentSample={preprocessing}
    {models}
    initialModel={model || null}
    onCreated={onDerived}
    onClose={() => (preprocessing = null)}
  />
{/if}

{#if batchPreprocess}
  <PreprocessModal
    targets={batchPreprocess}
    {models}
    initialModel={model || null}
    onCreatedMany={onDerivedMany}
    onClose={() => (batchPreprocess = null)}
  />
{/if}
