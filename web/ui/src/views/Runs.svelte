<script lang="ts">
  import { Play } from 'lucide-svelte'
  import { cancelRun, deleteRun, END_STATES, refresh, runState, statusHeadline } from '../lib/runs.svelte'
  import type { Run } from '../lib/types'
  import { cn, formatBytes, formatTime, statePillClass } from '../lib/utils'

  interface Props {
    onNewRun: () => void
    onRunAgain: (run: Run) => void
    onOpen: (run: Run) => void
    onChanged?: () => void
  }

  let { onNewRun, onRunAgain, onOpen, onChanged }: Props = $props()

  let expandedId = $state<number | null>(null)
  let actionError = $state('')

  const hasAuthFailure = $derived(runState.runs.some((r) => r.state === 'failed' && r.status === 401))

  $effect(() => {
    void refresh(true)
  })

  function queuePosition(run: Run): number {
    return runState.runs.filter(
      (r) => r.model === run.model && !END_STATES.includes(r.state) && r.id < run.id,
    ).length
  }

  function fmtSec(value: number | null | undefined): string {
    if (value == null) return ''
    return `${Math.round(value)} s`
  }

  async function handleCancel(run: Run) {
    actionError = ''
    try {
      await cancelRun(run.id)
    } catch (cause) {
      actionError = cause instanceof Error ? cause.message : String(cause)
    }
  }

  async function handleDelete(run: Run) {
    actionError = ''
    try {
      await deleteRun(run.id)
      onChanged?.()
    } catch (cause) {
      actionError = cause instanceof Error ? cause.message : String(cause)
    }
  }
</script>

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

    {#if runState.runs.length === 0}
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
            {#each runState.runs as run (run.id)}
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
                <td class="td">{run.sample_name ?? run.sample_id}</td>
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
                    {@const ahead = queuePosition(run)}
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
                <td class="td text-right tabular-nums whitespace-nowrap">{fmtSec(run.wait_seconds)}</td>
                <td class="td text-right tabular-nums whitespace-nowrap">{fmtSec(run.request_seconds)}</td>
                <td class="td text-right tabular-nums whitespace-nowrap">
                  {run.output_bytes != null ? formatBytes(run.output_bytes) : ''}
                </td>
                <td class="td whitespace-nowrap text-muted-foreground">{formatTime(run.created_at)}</td>
                <td class="td whitespace-nowrap">
                  <div class="flex items-center gap-3">
                    {#if run.state === 'queued' || run.state === 'running' || run.state === 'waiting'}
                      <button
                        type="button"
                        class="text-sm font-medium text-accent hover:underline"
                        onclick={(e) => {
                          e.stopPropagation()
                          void handleCancel(run)
                        }}
                      >
                        Cancel
                      </button>
                    {:else if run.state === 'done'}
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
                      <a
                        class="text-sm font-medium text-accent hover:underline"
                        href={`/api/runs/${run.id}/download`}
                        download
                        onclick={(e) => e.stopPropagation()}
                      >
                        Download
                      </a>
                      <button
                        type="button"
                        class="text-sm font-medium text-accent hover:underline"
                        onclick={(e) => {
                          e.stopPropagation()
                          void handleDelete(run)
                        }}
                      >
                        Delete
                      </button>
                    {:else if run.state === 'failed' || run.state === 'cancelled'}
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
                      <button
                        type="button"
                        class="text-sm font-medium text-accent hover:underline"
                        onclick={(e) => {
                          e.stopPropagation()
                          void handleDelete(run)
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
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
  </div>
</div>
