<script lang="ts">
  import {
    canDeleteJob,
    cancelTrainingJob,
    deleteTrainingJob,
    deployTrainingJob,
    refreshTraining,
    trainingState,
    undeployTrainingJob,
  } from '../lib/training.svelte'
  import type { TrainingJob } from '../lib/types'
  import { cn, formatBytes, formatTime, statePillClass } from '../lib/utils'

  interface Props {
    onNewJob: () => void
    onOpen: (job: TrainingJob) => void
    onModelsChanged?: () => void
  }

  let { onNewJob, onOpen, onModelsChanged }: Props = $props()
  let busyId = $state<string | null>(null)
  let actionError = $state('')

  $effect(() => {
    void refreshTraining()
  })

  async function runAction(id: string, fn: () => Promise<unknown>) {
    busyId = id
    actionError = ''
    try {
      await fn()
      onModelsChanged?.()
    } catch (err) {
      actionError = err instanceof Error ? err.message : String(err)
    } finally {
      busyId = null
    }
  }

  function formatGpuTime(seconds: number, maxSeconds: number): string {
    const mins = Math.round(seconds / 60)
    const maxMins = Math.round(maxSeconds / 60)
    return `${mins}m / ${maxMins}m`
  }

  const deployedJobs = $derived(trainingState.jobs.filter((j) => Boolean(j.deployed_model)))
</script>

<div class="space-y-5">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-lg font-semibold">Training</h1>
      <p class="text-xs text-muted-foreground">
        Preemptible Flax fine-tuning, ALS LMDB training, and linear classifier heads scheduled via Token Factory Scavengers.
      </p>
    </div>
    <button type="button" class="btn btn-accent" onclick={onNewJob}>New training job</button>
  </div>

  {#if trainingState.error}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">{trainingState.error}</div>
  {/if}
  {#if actionError}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">{actionError}</div>
  {/if}

  <div class="grid gap-4 sm:grid-cols-3">
    <div class="card">
      <div class="text-xs text-muted-foreground">Training jobs</div>
      <div class="mt-1 text-2xl font-semibold">{trainingState.jobs.length}</div>
      <div class="mt-1 text-xs text-muted-foreground">
        {trainingState.jobs.filter((j) => !['done', 'failed', 'cancelled'].includes(j.state)).length} active
      </div>
    </div>
    <div class="card">
      <div class="text-xs text-muted-foreground">Deployed fine-tuned models</div>
      <div class="mt-1 text-2xl font-semibold">{deployedJobs.length}</div>
      <div class="mt-1 text-xs text-muted-foreground">
        {deployedJobs.map((j) => j.deployed_model).join(', ') || 'None deployed'}
      </div>
    </div>
    <div class="card">
      <div class="text-xs text-muted-foreground">Registered datasets & classifiers</div>
      <div class="mt-1 text-2xl font-semibold">
        {trainingState.datasets.length} <span class="text-sm font-normal text-muted-foreground">LMDB</span> /
        {trainingState.classifiers.length} <span class="text-sm font-normal text-muted-foreground">heads</span>
      </div>
      <div class="mt-1 text-xs text-muted-foreground">
        {trainingState.datasets.filter((d) => d.ready).length} staged on Filestore
      </div>
    </div>
  </div>

  <div class="card overflow-x-auto p-0">
    <table class="w-full border-collapse">
      <thead class="border-b border-border bg-muted/40">
        <tr>
          <th class="th">Name</th>
          <th class="th">Recipe</th>
          <th class="th">Base model</th>
          <th class="th">State</th>
          <th class="th">Progress</th>
          <th class="th">Preemptions</th>
          <th class="th">GPU budget</th>
          <th class="th">Deployed</th>
          <th class="th text-right">Actions</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-border">
        {#if trainingState.jobs.length === 0}
          <tr>
            <td colspan="9" class="td py-8 text-center text-muted-foreground">
              No training jobs yet. Start a fine-tuning, ALS, or classifier-fit job.
            </td>
          </tr>
        {:else}
          {#each trainingState.jobs as job (job.id)}
            <tr class="hover:bg-muted/20">
              <td class="td">
                <button type="button" class="font-medium text-accent hover:underline" onclick={() => onOpen(job)}>
                  {job.name}
                </button>
                <div class="text-xs text-muted-foreground">{formatTime(job.created_at)}</div>
              </td>
              <td class="td"><span class="badge font-mono">{job.recipe}</span></td>
              <td class="td font-mono text-xs">{job.base_model}</td>
              <td class="td">
                <span class={cn('badge font-semibold', statePillClass(job.state))}>{job.state}</span>
              </td>
              <td class="td text-xs">
                {#if job.metrics?.best_spearman != null}
                  Spearman {Number(job.metrics.best_spearman).toFixed(4)}
                {:else if job.metrics?.val_macro_f1 != null}
                  Macro-F1 {Number(job.metrics.val_macro_f1).toFixed(4)}
                {:else if job.progress?.epoch != null}
                  Epoch {job.progress.epoch}{job.progress.epochs ? ` / ${job.progress.epochs}` : ''}
                {:else}
                  —
                {/if}
              </td>
              <td class="td text-xs">{job.preemptions}</td>
              <td class="td font-mono text-xs">{formatGpuTime(job.gpu_seconds, job.max_gpu_seconds)}</td>
              <td class="td font-mono text-xs">{job.deployed_model ?? '—'}</td>
              <td class="td text-right">
                <div class="inline-flex items-center gap-1.5">
                  <button type="button" class="btn px-2 py-1 text-xs" onclick={() => onOpen(job)}>Open</button>
                  {#if !['done', 'failed', 'cancelled'].includes(job.state)}
                    <button
                      type="button"
                      class="btn px-2 py-1 text-xs"
                      disabled={busyId === job.id}
                      onclick={() => void runAction(job.id, () => cancelTrainingJob(job.id))}
                    >
                      Cancel
                    </button>
                  {/if}
                  {#if job.state === 'done' && job.recipe !== 'classifier-fit' && !job.deployed_model}
                    <button
                      type="button"
                      class="btn btn-accent px-2 py-1 text-xs"
                      disabled={busyId === job.id}
                      onclick={() => void runAction(job.id, () => deployTrainingJob(job.id))}
                    >
                      Deploy
                    </button>
                  {:else if job.deployed_model}
                    <button
                      type="button"
                      class="btn px-2 py-1 text-xs"
                      disabled={busyId === job.id}
                      onclick={() => void runAction(job.id, () => undeployTrainingJob(job.id))}
                    >
                      Undeploy
                    </button>
                  {/if}
                  <button
                    type="button"
                    class="btn px-2 py-1 text-xs text-red-700"
                    disabled={busyId === job.id || !canDeleteJob(job)}
                    title={job.deployed_model ? 'Undeploy the model before deleting this job' : 'Delete job'}
                    onclick={() => void runAction(job.id, () => deleteTrainingJob(job.id))}
                  >
                    Delete
                  </button>
                </div>
              </td>
            </tr>
          {/each}
        {/if}
      </tbody>
    </table>
  </div>

  {#if trainingState.datasets.length > 0}
    <div class="card">
      <h2 class="text-sm font-semibold">Registered LMDB datasets</h2>
      <div class="mt-2 grid gap-2 sm:grid-cols-2">
        {#each trainingState.datasets as ds (ds.id)}
          <div class="rounded-md border border-border p-3 text-xs">
            <div class="flex items-center justify-between gap-2">
              <span class="font-medium">{ds.name}</span>
              <span class={cn('badge', ds.ready ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-900')}>
                {ds.ready ? 'staged' : 'unstaged'}
              </span>
            </div>
            <div class="mt-1 font-mono text-muted-foreground">{ds.s3_uri}</div>
            <div class="mt-1 text-muted-foreground">
              {ds.slides ? `${ds.slides} slides · ` : ''}{formatBytes(ds.bytes)}
              {ds.has_manifest ? ' · als_manifest.csv' : ''}
            </div>
          </div>
        {/each}
      </div>
    </div>
  {/if}
</div>
