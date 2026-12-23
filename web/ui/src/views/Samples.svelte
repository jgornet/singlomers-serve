<script lang="ts">
  import { AlertTriangle, CheckCircle2, Download, FlaskConical, FolderOpen, Info, Play, Trash2, Upload, XCircle } from 'lucide-svelte'
  import { getJson, send, sequential, upload, uploadKind } from '../lib/api'
  import {
    checksOf,
    hasErrors,
    needsPreprocess,
    preprocessSource,
    preprocessTargets,
    quickSelect,
    replaceSelection,
    selectionSummary,
  } from '../lib/checks'
  import type { ModelInfo, Sample } from '../lib/types'
  import { cn, formatBytes, formatTime } from '../lib/utils'
  import { xeniumTar } from '../lib/tar'
  import PreprocessModal from './PreprocessModal.svelte'

  interface Props {
    models?: ModelInfo[]
    onNewRun?: (sampleIds: string[]) => void // 1 ID: 1 sample mode. 2 or more IDs: Batch mode (open question 2)
    onChanged?: () => void
  }

  let { models = [], onNewRun, onChanged }: Props = $props()
  let preprocessing = $state<Sample | null>(null) // the raw sample of an open Preprocess & QC dialog

  let samples = $state<Sample[]>([])
  let loading = $state(true)
  let previews = $state<Record<string, { points: [number, number][]; error?: string }>>({})
  let selected = $state<Sample | null>(null)
  let error = $state('')
  let minCounts = $state(20)
  let dragging = $state(false)

  let fileInput: HTMLInputElement | undefined
  let dirInput: HTMLInputElement | undefined

  // 1 file at a time, in pick order. A failed file goes into the summary banner and the queue goes on (open question 3).
  let queue = $state<{ index: number; total: number; name: string; fraction: number; phase?: string } | null>(null)
  let uploadErrors = $state<{ name: string; message: string }[]>([])
  let uploadedCount = $state(0)

  let checkedIds = $state<string[]>([])
  let batchPreprocess = $state<{ targets: Sample[]; orphans: Sample[] } | null>(null)
  const summary = $derived(selectionSummary(checkedIds, samples))

  async function sendUpload(name: string, body: Blob, type: string, archive: boolean, index = 0, total = 1) {
    queue = { index, total, name, fraction: 0 }
    const sample = await upload(
      name,
      body,
      type,
      archive ? minCounts : null,
      (fraction) => {
        if (queue) queue.fraction = fraction
      },
      (jobState) => {
        if (queue) queue.phase = jobState
      },
    )
    samples = [sample, ...samples.filter((other) => other.id !== sample.id)]
    selected = sample
    onChanged?.()
    return sample
  }

  async function chooseFiles(files: File[]) {
    if (!files.length) return
    if (queue) {
      error = 'Wait until the upload queue is empty, then add the files again.'
      return
    }
    error = ''
    uploadErrors = []
    uploadedCount = 0
    await sequential(
      files,
      (file, index) => {
        const kind = uploadKind(file.name, file.size)
        if ('error' in kind) return Promise.reject(new Error(kind.error))
        return sendUpload(file.name, file, kind.type, kind.archive, index, files.length)
      },
      (index, outcome) => {
        if (outcome.ok) uploadedCount++
        else uploadErrors = [...uploadErrors, { name: files[index].name, message: outcome.error }] // text, never HTML
      },
    )
    queue = null
  }

  // <input type="file" webkitdirectory>: the browser lists each file, and the page reads only 2 of them.
  async function chooseDirectory(list: FileList) {
    const files = Array.from(list)
    if (!files.length || queue) return
    error = ''
    try {
      const directory = files[0]?.webkitRelativePath.split('/')[0] || 'xenium'
      await sendUpload(`${directory}.tar`, xeniumTar(files), 'application/x-tar', true)
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause)
    } finally {
      queue = null
    }
  }

  function toggleChecked(id: string) {
    checkedIds = checkedIds.includes(id) ? checkedIds.filter((x) => x !== id) : [...checkedIds, id]
  }

  function openBatchPreprocess() {
    const checked = samples.filter((s) => checkedIds.includes(s.id))
    const found = preprocessTargets(checked, samples)
    if (found.targets.length) batchPreprocess = found
  }

  // The dialog gives the new derived samples. They take the place of their raw sources in the selection.
  function onDerivedMany(created: Sample[], replaced: Record<string, string>) {
    batchPreprocess = null
    checkedIds = replaceSelection(checkedIds, samples, replaced)
    samples = [...created, ...samples.filter((s) => !created.some((c) => c.id === s.id))]
    if (created[0]) selected = created[0]
    onChanged?.()
  }

  async function remove(sample: Sample) {
    error = ''
    try {
      await send('DELETE', `/samples/${sample.id}`)
      samples = samples.filter((other) => other.id !== sample.id)
      checkedIds = checkedIds.filter((id) => id !== sample.id)
      if (selected?.id === sample.id) selected = samples[0] ?? null
      onChanged?.()
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause) // 409 while a run of the sample is active
    }
  }

  function onDrop(event: DragEvent) {
    event.preventDefault()
    dragging = false
    void chooseFiles(Array.from(event.dataTransfer?.files ?? []))
  }

  function checkSummary(sample: Sample): { text: string; tone: 'ok' | 'warn' | 'err' } {
    const errors = checksOf(sample).filter((c) => c.level === 'error').length
    const warnings = checksOf(sample).filter((c) => c.level === 'warning').length
    if (errors > 0) return { text: `${errors} error${errors > 1 ? 's' : ''}`, tone: 'err' }
    if (warnings > 0) return { text: `${warnings} warning${warnings > 1 ? 's' : ''}`, tone: 'warn' }
    return { text: 'pass', tone: 'ok' }
  }

  function openPreprocess(sample: Sample) {
    const source = preprocessSource(sample, samples)
    if (!source) {
      error = 'The raw sample of this derived sample was deleted, so Preprocess & QC cannot run again.'
      return
    }
    preprocessing = source
  }

  function onDerived(sample: Sample) {
    preprocessing = null
    samples = [sample, ...samples.filter((other) => other.id !== sample.id)]
    selected = sample
    onChanged?.()
  }

  function parentName(sample: Sample): string | null {
    if (sample.source !== 'preprocessed') return null
    const parent = samples.find((s) => s.id === sample.parent_sample_id)
    return parent?.name ?? sample.preprocessing?.parent_name ?? null
  }

  function previewBounds(points: [number, number][]) {
    if (!points.length) return null
    let minX = Infinity
    let maxX = -Infinity
    let minY = Infinity
    let maxY = -Infinity
    for (const [x, y] of points) {
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
    }
    const dx = Math.max(maxX - minX, 1e-6)
    const dy = Math.max(maxY - minY, 1e-6)
    return { minX, minY, dx, dy }
  }

  $effect(() => {
    getJson<Sample[]>('/samples?compact=1') // the previews of all samples can have 40 MB or more
      .then((list) => {
        samples = [...samples.filter((own) => !list.some((s) => s.id === own.id)), ...list]
        if (!selected && list.length) selected = list[0]
      })
      .catch((cause) => (error = `The samples did not load: ${cause instanceof Error ? cause.message : String(cause)}`))
      .finally(() => (loading = false))
  })

  // The preview of 1 sample, when the user selects it.
  $effect(() => {
    const id = selected?.id
    if (!id || selected?.summary.preview || previews[id]) return
    const abort = new AbortController()
    getJson<Sample>(`/samples/${encodeURIComponent(id)}`, abort.signal)
      .then((sample) => (previews[id] = { points: sample.summary.preview ?? [] }))
      .catch((cause) => {
        if (!abort.signal.aborted) previews[id] = { points: [], error: cause instanceof Error ? cause.message : String(cause) }
      })
    return () => abort.abort()
  })
</script>

<div class="grid grid-cols-1 gap-5 lg:grid-cols-12">
  <div class="space-y-4 lg:col-span-7">
    <div
      role="region"
      aria-label="Upload sample"
      class={cn(
        'rounded-lg border-2 border-dashed p-5 text-center transition-colors',
        dragging ? 'border-accent bg-accent/5' : 'border-border bg-muted/40',
      )}
      ondragover={(e) => {
        e.preventDefault()
        dragging = true
      }}
      ondragleave={() => (dragging = false)}
      ondrop={onDrop}
    >
      <p class="font-medium text-foreground">Drop one or more .h5ad files or Xenium archives here</p>
      <div class="mt-2 flex flex-wrap items-center justify-center gap-3 text-sm">
        <button type="button" class="btn" onclick={() => fileInput?.click()}>
          <Upload class="h-4 w-4 text-accent" />
          Choose files
        </button>
        <span class="text-muted-foreground">or</span>
        <button type="button" class="btn" onclick={() => dirInput?.click()}>
          <FolderOpen class="h-4 w-4 text-accent" />
          Choose a Xenium directory
        </button>
      </div>
      <div class="mt-3 flex flex-wrap items-center justify-center gap-3 text-xs text-muted-foreground">
        <span>4 GiB at most. Xenium directories send only cell_feature_matrix.h5 and cells.csv.gz.</span>
        <label class="inline-flex items-center gap-1.5">
          <span>Xenium min_counts:</span>
          <input
            type="number"
            min="0"
            max="1000000"
            bind:value={minCounts}
            class="w-20 rounded border border-border bg-white px-2 py-0.5 text-xs text-foreground"
          />
        </label>
      </div>
      <input
        bind:this={fileInput}
        type="file"
        accept=".h5ad,.zip,.tar,.gz,.tgz"
        multiple
        class="hidden"
        data-testid="file-input"
        onchange={(e) => {
          const files = (e.currentTarget as HTMLInputElement).files
          void chooseFiles(Array.from(files ?? []))
          ;(e.currentTarget as HTMLInputElement).value = ''
        }}
      />
      <input
        bind:this={dirInput}
        type="file"
        webkitdirectory
        multiple
        class="hidden"
        data-testid="dir-input"
        onchange={(e) => {
          const list = (e.currentTarget as HTMLInputElement).files
          if (list) void chooseDirectory(list)
          ;(e.currentTarget as HTMLInputElement).value = ''
        }}
      />
      {#if queue}
        <div class="mx-auto mt-3 max-w-md">
          <div class="h-2 w-full overflow-hidden rounded-full bg-border">
            <div class="h-full bg-accent transition-all" style:width="{Math.round(queue.fraction * 100)}%"></div>
          </div>
          <p class="mt-1 text-xs text-muted-foreground" data-testid="upload-progress">
            {#if queue.phase}
              Processing {queue.index + 1} of {queue.total}: {queue.name} ({queue.phase})
            {:else}
              Uploading {queue.index + 1} of {queue.total}: {queue.name} ({Math.round(queue.fraction * 100)}%)
            {/if}
          </p>
        </div>
      {/if}
    </div>

    {#if uploadErrors.length && !queue}
      <div
        class="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900"
        role="alert"
        data-testid="upload-summary"
      >
        {uploadedCount} of {uploadedCount + uploadErrors.length} files uploaded.
        <ul class="mt-1 text-xs">
          {#each uploadErrors as item, idx (idx)}<li>{item.name}: {item.message}</li>{/each}
        </ul>
      </div>
    {/if}

    {#if error}
      <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800" role="alert">
        {error}
      </div>
    {/if}

    <div class="card overflow-hidden p-0">
      <div class="flex flex-wrap items-center gap-2 border-b border-border px-4 py-3">
        <h2 class="mr-auto text-sm font-semibold">Samples</h2>
        <button type="button" class="btn text-xs" onclick={() => (checkedIds = quickSelect('ready', samples))}>
          Select ready ({quickSelect('ready', samples).length})
        </button>
        <button type="button" class="btn text-xs" onclick={() => (checkedIds = quickSelect('needs-qc', samples))}>
          Select needing QC ({quickSelect('needs-qc', samples).length})
        </button>
        <button type="button" class="btn text-xs" onclick={() => (checkedIds = [])}>Clear</button>
      </div>
      {#if summary.count > 0}
        <div
          class="flex flex-wrap items-center gap-2 border-b border-border bg-accent/5 px-4 py-2 text-sm"
          data-testid="batch-bar"
        >
          <span class="font-medium">{summary.count} samples selected</span>
          <span class="text-muted-foreground">
            · {summary.cells.toLocaleString()} cells · {summary.ready} ready, {summary.needsQc} need Preprocess &amp; QC
          </span>
          <button
            type="button"
            class="btn ml-auto text-xs"
            disabled={summary.rawTargets === 0}
            onclick={openBatchPreprocess}
          >
            Preprocess &amp; QC ({summary.rawTargets} raw)
          </button>
          <button type="button" class="btn btn-accent text-xs" onclick={() => onNewRun?.(checkedIds)}>
            New run ({summary.count})
          </button>
        </div>
      {/if}
      {#if samples.length === 0}
        <p class="px-4 py-6 text-sm text-muted-foreground">
          {loading ? 'Loading the samples…' : error ? 'The list of samples is not available.' : 'No samples uploaded yet.'}
        </p>
      {:else}
        <div class="overflow-x-auto">
          <table class="w-full border-collapse">
            <thead class="border-b border-border bg-muted/50">
              <tr>
                <th class="th w-8">
                  <input
                    type="checkbox"
                    aria-label="Select all samples"
                    checked={samples.length > 0 && checkedIds.length === samples.length}
                    onchange={(e) => (checkedIds = e.currentTarget.checked ? samples.map((s) => s.id) : [])}
                  />
                </th>
                <th class="th">Name</th>
                <th class="th">Source</th>
                <th class="th text-right">Cells</th>
                <th class="th text-right">Genes</th>
                <th class="th text-right">Size</th>
                <th class="th">Uploaded</th>
                <th class="th text-right">Runs</th>
                <th class="th">Checks</th>
              </tr>
            </thead>
            <tbody>
              {#each samples as sample (sample.id)}
                {@const status = checkSummary(sample)}
                <tr
                  class={cn(
                    'cursor-pointer border-b border-border last:border-0 hover:bg-muted/30',
                    selected?.id === sample.id && 'diff',
                  )}
                  onclick={() => (selected = sample)}
                >
                  <td class="td w-8" onclick={(e) => e.stopPropagation()}>
                    <input
                      type="checkbox"
                      aria-label={`Select ${sample.name}`}
                      data-testid="sample-check"
                      checked={checkedIds.includes(sample.id)}
                      onchange={() => toggleChecked(sample.id)}
                    />
                  </td>
                  <td class="td">
                    <div>
                      {sample.name}
                      {#if needsPreprocess(sample)}
                        <span class="badge ml-1 bg-amber-100 font-semibold text-amber-900" data-testid="needs-qc">needs Preprocess &amp; QC</span>
                      {/if}
                    </div>
                    {#if parentName(sample)}
                      <div class="text-xs font-normal text-muted-foreground">1-hop from {parentName(sample)}</div>
                    {/if}
                    {#if sample.conversion}
                      <div class="text-xs font-normal text-muted-foreground">
                        min_counts {sample.conversion.min_counts}: {sample.conversion.cells_before -
                          sample.conversion.cells} of {sample.conversion.cells_before} cells left out · {sample
                          .conversion.features_left_out} control probes left out
                      </div>
                    {/if}
                  </td>
                  <td class="td">
                    {sample.source === 'xenium' ? 'Xenium' : sample.source === 'preprocessed' ? 'preprocessed' : 'h5ad'}
                  </td>
                  <td class="td text-right tabular-nums">{sample.cells.toLocaleString()}</td>
                  <td class="td text-right tabular-nums">{sample.genes.toLocaleString()}</td>
                  <td class="td text-right tabular-nums whitespace-nowrap">{formatBytes(sample.bytes)}</td>
                  <td class="td whitespace-nowrap text-muted-foreground">{formatTime(sample.created_at)}</td>
                  <td class="td text-right tabular-nums">{sample.runs}</td>
                  <td class="td whitespace-nowrap">
                    <span
                      class={cn(
                        'font-medium',
                        status.tone === 'ok' && 'text-emerald-700',
                        status.tone === 'warn' && 'text-amber-700',
                        status.tone === 'err' && 'text-red-700',
                      )}
                    >
                      {status.text}
                    </span>
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {/if}
    </div>
  </div>

  <div class="lg:col-span-5">
    {#if selected}
      {@const s = selected}
      {@const points = s.summary.preview ?? previews[s.id]?.points}
      {@const bounds = previewBounds(points ?? [])}
      <div class="card space-y-4">
        <div>
          <h2 class="text-base font-semibold">{s.name}</h2>
          <p class="mt-0.5 text-xs text-muted-foreground">
            Sample <span class="font-mono">{s.id}</span> · {s.cells.toLocaleString()} cells · {s.genes.toLocaleString()}
            genes · {formatBytes(s.bytes)}
          </p>
        </div>

        <div class="divide-y divide-border/60 text-sm" data-testid="checks">
          <div class="flex items-start gap-2.5 py-2">
            <CheckCircle2 class="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
            <div>
              <span class="font-medium">Scale</span>
              <span class="ml-1 font-mono text-xs">{s.summary.detected_scale ?? 'not scanned'}</span>
              {#if s.summary.raw_layers?.length}
                <span class="ml-1 text-muted-foreground">· layers of counts: {s.summary.raw_layers.join(', ')}</span>
              {/if}
              <span class="ml-1 text-muted-foreground">· X has {s.summary.nnz.toLocaleString()} stored values.</span>
            </div>
          </div>
          {#if checksOf(s).length === 0}
            <div class="flex items-start gap-2.5 py-2">
              <CheckCircle2 class="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
              <span class="font-medium text-emerald-700">Each check passes.</span>
            </div>
          {/if}
          {#each checksOf(s) as item, idx (idx)}
            <div class="flex items-start gap-2.5 py-2">
              {#if item.level === 'error'}
                <XCircle class="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
              {:else if item.level === 'warning'}
                <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              {:else}
                <Info class="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
              {/if}
              <div class="min-w-0 flex-1">
                <span
                  class={cn(
                    'font-medium',
                    item.level === 'error' && 'text-red-700',
                    item.level === 'warning' && 'text-amber-700',
                    item.level === 'info' && 'text-slate-600',
                  )}
                >
                  {item.level === 'error' ? 'Error' : item.level === 'warning' ? 'Warning' : 'Note'}
                </span>
                <span class="ml-1.5 font-mono text-xs">{item.code}</span>
                <span class="ml-1 text-muted-foreground">{item.message}</span>
              </div>
              {#if item.action === 'run_qc' || item.action === 'normalize'}
                <button type="button" class="btn shrink-0 text-xs" onclick={() => openPreprocess(s)}>Preprocess &amp; QC</button>
              {/if}
            </div>
          {/each}
        </div>

        <div class="text-sm">
          <span class="font-medium">Columns of obs:</span>
          {#if s.summary.obs.length === 0}
            <span class="ml-1 text-muted-foreground">none</span>
          {:else}
            <span class="ml-1 text-muted-foreground">
              {#each s.summary.obs as col, idx (col.name)}
                {#if idx > 0}, {/if}<code class="font-mono text-foreground">{col.name}</code> ({col.kind}{#if col.kind === 'category' && col.count != null}, {col.count} values{/if})
              {/each}
            </span>
          {/if}
        </div>

        <div class="relative h-60 overflow-hidden rounded-lg border border-border bg-muted/40">
          <span
            class="absolute left-2 top-2 rounded border border-border bg-white/90 px-2 py-0.5 text-xs font-medium"
          >
            Positions, {s.cells.toLocaleString()} cells
          </span>
          {#if bounds}
            <svg viewBox="0 0 400 240" class="h-full w-full">
              {#each (points ?? []).slice(0, 4000) as pt, idx (idx)}
                <circle
                  cx={16 + ((pt[0] - bounds.minX) / bounds.dx) * 368}
                  cy={16 + ((pt[1] - bounds.minY) / bounds.dy) * 208}
                  r="1.6"
                  fill="#64748b"
                  opacity="0.7"
                />
              {/each}
            </svg>
          {:else}
            <div class="flex h-full items-center justify-center text-xs text-muted-foreground">
              {previews[s.id]?.error
                ? `The preview did not load: ${previews[s.id].error}`
                : points
                  ? 'No valid coordinates to preview'
                  : 'Loading the preview…'}
            </div>
          {/if}
        </div>

        <div class="flex flex-wrap items-center gap-2 pt-1">
          <button
            type="button"
            class="btn btn-accent"
            disabled={hasErrors(s) || needsPreprocess(s)}
            onclick={() => onNewRun?.([s.id])}
          >
            <Play class="h-4 w-4" />
            New run
          </button>
          <button type="button" class="btn" onclick={() => openPreprocess(s)} data-testid="open-preprocess">
            <FlaskConical class="h-4 w-4" />
            {s.source === 'preprocessed' ? 'Edit QC' : 'Preprocess & QC'}
          </button>
          <a class="btn" href={`/api/samples/${encodeURIComponent(s.id)}/file`} download>
            <Download class="h-4 w-4" />
            Download the file
          </a>
          <button type="button" class="btn" onclick={() => remove(s)}>
            <Trash2 class="h-4 w-4" />
            {s.source === 'preprocessed' ? 'Delete' : 'Delete (keeps derived samples)'}
          </button>
        </div>
      </div>
    {:else}
      <div class="card text-sm text-muted-foreground">Select a sample to view its summary, checks, and preview.</div>
    {/if}
  </div>
</div>

{#if preprocessing}
  <PreprocessModal parentSample={preprocessing} {models} onCreated={onDerived} onClose={() => (preprocessing = null)} />
{/if}

{#if batchPreprocess}
  <PreprocessModal
    targets={batchPreprocess.targets}
    orphans={batchPreprocess.orphans}
    {models}
    onCreatedMany={onDerivedMany}
    onClose={() => (batchPreprocess = null)}
  />
{/if}
