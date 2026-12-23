<script lang="ts">
  import { ChevronDown, ChevronRight, Play } from 'lucide-svelte'
  import { downloadAnnotated } from '../lib/api'
  import {
    batchActions,
    batchSegments,
    batchState,
    cancelBatch,
    cancelRun,
    deleteBatch,
    deleteRun,
    refresh,
    retryBatch,
    retryRun,
    runActions,
    runsRows,
    runState,
    statusHeadline,
    type RunsFilter,
    type Segment,
  } from '../lib/runs.svelte'
  import type { Batch, Run } from '../lib/types'
  import { cn, formatBytes, formatTime, statePillClass } from '../lib/utils'

  interface Props {
    onNewRun: () => void
    onRunAgain: (run: Run) => void
    onRunAgainBatch: (batch: Batch) => void
    onOpen: (run: Run) => void
    onOpenBatch?: (batch: Batch) => void // step 8 opens the batch views. Without it, no Open batch button shows.
    onChanged?: () => void
  }

  let { onNewRun, onRunAgain, onRunAgainBatch, onOpen, onOpenBatch, onChanged }: Props = $props()

  let expandedId = $state<number | null>(null)
  let actionError = $state('')
  let downloadingRunId = $state<number | null>(null)
  let filter = $state<RunsFilter>('all')
  let openBatches = $state<number[]>([])
  const rows = $derived(runsRows(runState.runs, batchState.batches, filter))
  const singleCount = $derived(runState.runs.filter((run) => run.batch_id == null).length)
  const SEGMENT_CLASS: Record<Segment, string> = {
    done: 'bg-emerald-500',
    active: 'bg-accent',
    waiting: 'bg-amber-400',
    failed: 'bg-red-500',
    cancelled: 'bg-slate-300',
    queued: 'bg-slate-500',
  }

  const hasAuthFailure = $derived(runState.runs.some((r) => r.state === 'failed' && r.status === 401))

  $effect(() => {
    void refresh(true)
  })

  function fmtSec(value: number | null | undefined): string {
    if (value == null) return ''
    return `${Math.round(value)} s`
  }

  function toggleBatch(id: number) {
    openBatches = openBatches.includes(id) ? openBatches.filter((x) => x !== id) : [...openBatches, id]
  }

  // 1 path for each action of a row. A 409 or a 507 of the backend shows as text above the table.
  async function act(action: () => Promise<void>) {
    actionError = ''
    try {
      await action()
      onChanged?.()
    } catch (cause) {
      actionError = cause instanceof Error ? cause.message : String(cause)
    }
  }

  async function handleDownloadRun(runId: number) {
    actionError = ''
    downloadingRunId = runId
    try {
      await downloadAnnotated(`/api/runs/${runId}/download`)
    } catch (cause) {
      actionError = cause instanceof Error ? cause.message : String(cause)
    } finally {
      if (downloadingRunId === runId) downloadingRunId = null
    }
  }

  // The sum of a field over the member runs, or null when no member run has it.
  function sum(runs: Run[], pick: (run: Run) => number | null): number | null {
    const values = runs.map(pick).filter((v): v is number => v != null)
    return values.length ? values.reduce((a, b) => a + b, 0) : null
  }
</script>

{#snippet runRow(run: Run, batch: Batch | null)}
  {@const can = runActions(run)}
  {@const isExpanded = expandedId === run.id || (expandedId === null && run.state === 'failed')}
  <tr
    class={cn(
      'border-b border-border last:border-0 hover:bg-muted/30',
      run.state === 'failed' && isExpanded && 'diff',
    )}
    onclick={() => {
      if (run.state === 'failed') expandedId = expandedId === run.id ? -1 : run.id
    }}
  >
    <td class="td text-right font-mono tabular-nums">{run.id}</td>
    <td class={cn('td', batch && 'pl-8')}>
      {#if batch}<span class="text-muted-foreground">{run.batch_order}/{batch.total_runs} · </span>{/if}{run.sample_name ??
        run.sample_id}
    </td>
    <td class="td">
      <span>{run.task}</span>
      {#if run.task === 'simulation' && (run.arguments.num_steps || run.arguments.clamps)}
        <div class="mt-0.5 flex flex-wrap items-center gap-1 font-mono text-[11px] text-muted-foreground">
          {#if run.arguments.num_steps && run.arguments.num_steps !== '1'}
            <span>{run.arguments.num_steps} steps</span>
          {/if}
          {#if run.arguments.clamps}
            <span class="truncate max-w-44" title={run.arguments.clamps}>{run.arguments.clamps}</span>
          {/if}
        </div>
      {/if}
    </td>
    <td class="td">
      <span class={cn('badge font-semibold', statePillClass(run.state))}>{run.state}</span>
      {#if run.state === 'queued'}
        {@const ahead = run.runs_ahead ?? 0}
        {#if ahead > 0}
          <span class="ml-1.5 text-xs text-muted-foreground">{ahead} run{ahead > 1 ? 's' : ''} ahead</span>
        {/if}
      {:else if run.state === 'waiting'}
        <span class="ml-1.5 text-xs text-muted-foreground">the model wakes</span>
      {:else if run.state === 'failed' && run.status}
        <span class="ml-1.5 text-xs text-muted-foreground">{run.status}</span>
      {:else if run.state === 'deriving'}
        <span class="ml-1.5 text-xs text-muted-foreground">layout</span>
      {/if}
    </td>
    <td class="td text-right tabular-nums">{run.cells != null ? run.cells.toLocaleString() : ''}</td>
    <td
      class="td text-right tabular-nums whitespace-nowrap"
      title="Total time to wake the model: the waits, and the requests that the Token Factory held or refused"
      >{fmtSec(run.wait_seconds)}</td
    >
    <td class="td text-right tabular-nums whitespace-nowrap">{fmtSec(run.request_seconds)}</td>
    <td class="td text-right tabular-nums whitespace-nowrap">
      {run.output_bytes != null ? formatBytes(run.output_bytes) : ''}
    </td>
    <td class="td whitespace-nowrap text-muted-foreground">{formatTime(run.created_at)}</td>
    <td class="td whitespace-nowrap">
      <div class="flex items-center gap-3">
        {#if can.cancel}
          <button
            type="button"
            class="text-sm font-medium text-accent hover:underline"
            onclick={(e) => {
              e.stopPropagation()
              void act(() => cancelRun(run.id))
            }}
          >
            Cancel
          </button>
        {/if}
        {#if can.open}
          <button
            type="button"
            class="text-sm font-medium text-accent hover:underline"
            onclick={(e) => {
              e.stopPropagation()
              onOpen(run)
            }}
          >
            Open
          </button>
          <button
            type="button"
            class="text-sm font-medium text-accent hover:underline disabled:opacity-50"
            disabled={downloadingRunId === run.id}
            onclick={(e) => {
              e.stopPropagation()
              void handleDownloadRun(run.id)
            }}
          >
            {downloadingRunId === run.id ? 'Preparing…' : 'Download'}
          </button>
        {/if}
        {#if can.retry}
          <button
            type="button"
            class="text-sm font-medium text-accent hover:underline"
            onclick={(e) => {
              e.stopPropagation()
              void act(() => retryRun(run.id))
            }}
          >
            Retry derive
          </button>
        {/if}
        {#if can.runAgain}
          <button
            type="button"
            class="text-sm font-medium text-accent hover:underline"
            onclick={(e) => {
              e.stopPropagation()
              onRunAgain(run)
            }}
          >
            Run again
          </button>
        {/if}
        {#if can.delete}
          <button
            type="button"
            class="text-sm font-medium text-accent hover:underline"
            onclick={(e) => {
              e.stopPropagation()
              void act(() => deleteRun(run.id))
            }}
          >
            Delete
          </button>
        {/if}
      </div>
    </td>
  </tr>
  {#if run.state === 'failed' && isExpanded}
    <tr class="border-b border-border bg-white">
      <td colspan="10" class="px-4 pb-3 pt-1">
        <div class="rounded-md border border-red-200 border-l-4 border-l-red-600 bg-red-50 p-3 text-xs text-red-950">
          <p>
            <span class="font-semibold">{statusHeadline(run.status)}</span>
            {#if run.error}
              <span class="ml-1">{run.error}</span>
            {/if}
          </p>
          <p class="mt-1 font-mono text-muted-foreground">
            {run.model} · gene IDs from {run.input.gene_key}
            {#each Object.entries(run.arguments) as [k, v] (k)}
              {' '}· {k} {v}
            {/each}
          </p>
        </div>
      </td>
    </tr>
  {/if}
{/snippet}

<div class="space-y-4">
  {#if hasAuthFailure}
    <div class="rounded-md border border-red-200 bg-red-50 px-4 py-2.5 text-sm text-red-800" role="alert">
      Switchyard refused the key of the application (401). Update <code class="font-mono">INFERENCE_KEY</code> in
      <code class="font-mono">singlomers-web-secrets</code> and restart the backend.
    </div>
  {/if}

  {#if runState.error || actionError}
    <div class="rounded-md border border-red-200 bg-red-50 px-4 py-2.5 text-sm text-red-800" role="alert">
      {actionError || runState.error}
    </div>
  {/if}

  <div class="card overflow-hidden p-0">
    <div class="flex items-center justify-between border-b border-border px-4 py-3">
      <h2 class="text-sm font-semibold">Runs</h2>
      <button type="button" class="btn btn-accent" onclick={onNewRun}>
        <Play class="h-4 w-4" />
        New run
      </button>
    </div>
    <div class="flex items-center gap-1 border-b border-border px-4 py-2" role="radiogroup" aria-label="Filter runs">
      {#each [['all', 'All'], ['batches', `Batches (${batchState.batches.length})`], ['single', `Single runs (${singleCount})`]] as [id, label] (id)}
        <button
          type="button"
          role="radio"
          aria-checked={filter === id}
          onclick={() => (filter = id as RunsFilter)}
          class={cn(
            'rounded-full border px-2.5 py-0.5 text-xs',
            filter === id ? 'border-accent bg-accent/10 font-semibold text-accent' : 'border-border text-muted-foreground hover:bg-muted',
          )}
        >
          {label}
        </button>
      {/each}
    </div>

    {#if rows.length === 0}
      <p class="px-4 py-6 text-sm text-muted-foreground">No runs yet. Start one from a sample.</p>
    {:else}
      <div class="overflow-x-auto">
        <table class="w-full border-collapse">
          <thead class="border-b border-border bg-muted/50">
            <tr>
              <th class="th text-right">Run</th>
              <th class="th">Sample</th>
              <th class="th">Task</th>
              <th class="th">State</th>
              <th class="th text-right">Cells</th>
              <th class="th text-right">Wait</th>
              <th class="th text-right">Request</th>
              <th class="th text-right">Output</th>
              <th class="th">Started</th>
              <th class="th"></th>
            </tr>
          </thead>
          <tbody>
            {#each rows as row (row.kind === 'batch' ? `b${row.batch.id}` : `r${row.run.id}`)}
              {#if row.kind === 'run'}
                {@render runRow(row.run, null)}
              {:else}
                {@const b = row.batch}
                {@const seg = batchSegments(b)}
                {@const acts = batchActions(b)}
                {@const isOpen = openBatches.includes(b.id)}
                <tr class="border-b border-border bg-muted/20" data-testid="batch-row">
                  <td class="td whitespace-nowrap text-right">
                    <button
                      type="button"
                      aria-label={isOpen ? 'Collapse' : 'Expand'}
                      aria-expanded={isOpen}
                      onclick={() => toggleBatch(b.id)}
                    >
                      {#if isOpen}<ChevronDown class="inline h-4 w-4" />{:else}<ChevronRight class="inline h-4 w-4" />{/if}
                    </button>
                    <span class="badge font-mono font-semibold">B{b.id}</span>
                  </td>
                  <td class="td">
                    <span class="font-medium">{b.name}</span>
                    <span class="text-muted-foreground">· {b.total_runs} samples</span>
                  </td>
                  <td class="td">{b.task}</td>
                  <td class="td">
                    <span class={cn('badge font-semibold', statePillClass(b.state))}>{b.state} {b.done_runs}/{b.total_runs}</span>
                    {#if b.state === 'queued' && b.runs_ahead}
                      <span class="ml-1.5 text-xs text-muted-foreground">{b.runs_ahead} ahead</span>
                    {/if}
                    <div class="mt-1 flex h-1.5 w-32 overflow-hidden rounded-full bg-border" data-testid="batch-progress">
                      {#each Object.entries(seg) as [name, count] (name)}
                        {#if count > 0}
                          <div
                            class={SEGMENT_CLASS[name as Segment]}
                            style:width="{(count / Math.max(b.total_runs, 1)) * 100}%"
                            title="{count} {name}"
                          ></div>
                        {/if}
                      {/each}
                    </div>
                  </td>
                  <td class="td text-right tabular-nums">{sum(b.runs, (r) => r.cells)?.toLocaleString() ?? ''}</td>
                  <td class="td"></td>
                  <td class="td text-right tabular-nums whitespace-nowrap">
                    {fmtSec(sum(b.runs, (r) => r.request_seconds))}{b.derive_seconds != null
                      ? ` / ${fmtSec(b.derive_seconds)}`
                      : ''}
                  </td>
                  <td class="td text-right tabular-nums whitespace-nowrap">{formatBytes(sum(b.runs, (r) => r.output_bytes))}</td>
                  <td class="td whitespace-nowrap text-muted-foreground">{formatTime(b.created_at)}</td>
                  <td class="td whitespace-nowrap">
                    <div class="flex items-center gap-3 text-sm font-medium text-accent">
                      {#if acts.open && onOpenBatch}
                        <button type="button" class="hover:underline" onclick={() => onOpenBatch(b)}>Open batch</button>
                      {/if}
                      {#if acts.runAgain}
                        <button type="button" class="hover:underline" onclick={() => onRunAgainBatch(b)}>Run again</button>
                      {/if}
                      {#if acts.exports}
                        <a class="hover:underline" href={`/api/batches/${b.id}/summary.csv`} download>Summary CSV</a>
                        <a class="hover:underline" href={`/api/batches/${b.id}/archive.tar`} download>Archive</a>
                      {/if}
                      {#if acts.retry}
                        <button type="button" class="hover:underline" onclick={() => act(() => retryBatch(b.id))}>
                          {acts.retry}
                        </button>
                      {/if}
                      {#if acts.cancel}
                        <button type="button" class="hover:underline" onclick={() => act(() => cancelBatch(b.id))}>
                          Cancel remaining
                        </button>
                      {/if}
                      {#if acts.delete}
                        <button type="button" class="hover:underline" onclick={() => act(() => deleteBatch(b.id))}>
                          Delete
                        </button>
                      {/if}
                    </div>
                  </td>
                </tr>
                {#if isOpen}
                  {#each [...b.runs].sort((x, y) => (x.batch_order ?? 0) - (y.batch_order ?? 0)) as run (run.id)}
                    {@render runRow(run, b)}
                  {/each}
                {/if}
              {/if}
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
  </div>
</div>
