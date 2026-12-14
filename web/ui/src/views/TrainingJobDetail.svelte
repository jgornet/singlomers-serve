<script lang="ts">
  import { getJson } from '../lib/api'
  import {
    buildPreemptionChart,
    canDeleteJob,
    cancelTrainingJob,
    deleteTrainingJob,
    deployTrainingJob,
    trainingState,
    undeployTrainingJob,
  } from '../lib/training.svelte'
  import type { TrainingJob } from '../lib/types'
  import { cn, formatTime, statePillClass } from '../lib/utils'

  interface Props {
    job: TrainingJob
    onBack: () => void
    onModelsChanged?: () => void
  }

  let { job: initialJob, onBack, onModelsChanged }: Props = $props()
  let liveJob = $state<TrainingJob | null>(null)
  let deployAlias = $state('')
  let busy = $state(false)
  let error = $state('')

  const job = $derived(trainingState.jobs.find((j) => j.id === initialJob.id) ?? liveJob ?? initialJob)
  const history = $derived(job.metrics?.history ?? job.progress?.history ?? [])
  const chart = $derived(buildPreemptionChart(history))
  const alsEval = $derived(job.metrics?.als_eval ?? null)

  $effect(() => {
    void getJson<TrainingJob>(`/training/${encodeURIComponent(initialJob.id)}`)
      .then((row) => {
        liveJob = row
      })
      .catch(() => {})
  })

  async function runAction(fn: () => Promise<unknown>, goBack = false) {
    busy = true
    error = ''
    try {
      await fn()
      onModelsChanged?.()
      if (goBack) onBack()
    } catch (err) {
      error = err instanceof Error ? err.message : String(err)
    } finally {
      busy = false
    }
  }

  function fmt(v: number | undefined): string {
    return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(4) : '—'
  }
</script>

<div class="space-y-5">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div class="flex items-center gap-3">
      <button type="button" class="btn" onclick={onBack}>Back</button>
      <div>
        <div class="flex items-center gap-2">
          <h1 class="text-lg font-semibold">{job.name}</h1>
          <span class="badge font-mono">{job.recipe}</span>
          <span class={cn('badge font-semibold', statePillClass(job.state))}>{job.state}</span>
        </div>
        <div class="text-xs text-muted-foreground">
          Base <span class="font-mono">{job.base_model}</span> · Created {formatTime(job.created_at)}
          {#if job.scavenger_name} · Scavenger <span class="font-mono">{job.scavenger_name}</span>{/if}
        </div>
      </div>
    </div>

    <div class="flex flex-wrap items-center gap-2">
      {#if !['done', 'failed', 'cancelled'].includes(job.state)}
        <button
          type="button"
          class="btn"
          disabled={busy}
          onclick={() => void runAction(() => cancelTrainingJob(job.id))}
        >
          Cancel
        </button>
      {/if}
      {#if job.state === 'done' && job.recipe !== 'classifier-fit' && !job.deployed_model}
        <input
          type="text"
          bind:value={deployAlias}
          placeholder="ft-{job.name}"
          class="w-44 rounded-md border border-border px-2.5 py-1.5 font-mono text-xs"
        />
        <button
          type="button"
          class="btn btn-accent"
          disabled={busy}
          onclick={() => void runAction(() => deployTrainingJob(job.id, deployAlias.trim() || undefined))}
        >
          Deploy model
        </button>
      {:else if job.deployed_model}
        <button
          type="button"
          class="btn"
          disabled={busy}
          onclick={() => void runAction(() => undeployTrainingJob(job.id))}
        >
          Undeploy ({job.deployed_model})
        </button>
      {/if}
      <button
        type="button"
        class="btn text-red-700"
        disabled={busy || !canDeleteJob(job)}
        title={job.deployed_model ? 'Undeploy the model before deleting this job' : 'Delete job'}
        onclick={() => void runAction(() => deleteTrainingJob(job.id), true)}
      >
        Delete
      </button>
    </div>
  </div>

  {#if error}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">{error}</div>
  {/if}
  {#if job.error}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">{job.error}</div>
  {/if}

  <div class="grid gap-4 sm:grid-cols-4">
    <div class="card">
      <div class="text-xs text-muted-foreground">Preemptions</div>
      <div class="mt-1 text-xl font-semibold">{job.preemptions}</div>
      <div class="text-xs text-muted-foreground">{job.recovery_attempts} recovery attempt(s)</div>
    </div>
    <div class="card">
      <div class="text-xs text-muted-foreground">GPU budget</div>
      <div class="mt-1 font-mono text-xl font-semibold">
        {Math.round(job.gpu_seconds / 60)}m / {Math.round(job.max_gpu_seconds / 60)}m
      </div>
    </div>
    <div class="card">
      <div class="text-xs text-muted-foreground">Best metric</div>
      <div class="mt-1 font-mono text-xl font-semibold">
        {#if job.metrics?.best_spearman != null}
          {fmt(Number(job.metrics.best_spearman))} <span class="text-xs font-normal text-muted-foreground">Spearman</span>
        {:else if job.metrics?.val_macro_f1 != null}
          {fmt(Number(job.metrics.val_macro_f1))} <span class="text-xs font-normal text-muted-foreground">macro-F1</span>
        {:else}
          —
        {/if}
      </div>
    </div>
    <div class="card">
      <div class="text-xs text-muted-foreground">Model SHA-256</div>
      <div class="mt-1 truncate font-mono text-xs">{job.model_sha256 ?? '—'}</div>
      <div class="mt-1 text-xs text-muted-foreground">{job.deployed_model ? `Deployed: ${job.deployed_model}` : 'Not deployed'}</div>
    </div>
  </div>

  <div class="card space-y-2">
    <div class="flex items-center justify-between">
      <h2 class="text-sm font-semibold">Loss & validation Spearman</h2>
      <div class="flex items-center gap-3 text-xs text-muted-foreground">
        <span class="flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-full bg-blue-600"></span>Loss</span>
        <span class="flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-full bg-emerald-600"></span>Spearman</span>
        <span class="flex items-center gap-1"><span class="inline-block h-2 w-2 border-l border-dashed border-amber-600"></span>Preemption</span>
      </div>
    </div>
    {#if history.length > 0}
      <svg viewBox="0 0 520 170" class="h-44 w-full rounded border border-border bg-muted/10">
        {#each chart.preemptionXs as x}
          <line x1={x} y1="16" x2={x} y2="154" stroke="#d97706" stroke-dasharray="4 3" stroke-width="1.2" />
        {/each}
        {#if chart.lossPath}
          <path d={chart.lossPath} fill="none" stroke="#2563eb" stroke-width="2" />
        {/if}
        {#if chart.spearmanPath}
          <path d={chart.spearmanPath} fill="none" stroke="#059669" stroke-width="2" />
        {/if}
      </svg>
    {:else}
      <p class="py-6 text-center text-xs text-muted-foreground">No epoch history recorded yet.</p>
    {/if}
  </div>

  {#if alsEval}
    <div class="grid gap-4 lg:grid-cols-2">
      <div class="card">
        <h2 class="text-sm font-semibold">ALS reconstruction (cohort Spearman)</h2>
        <table class="mt-2 w-full border-collapse text-xs">
          <thead>
            <tr class="border-b border-border text-left text-muted-foreground">
              <th class="py-1.5">Cohort</th>
              <th class="py-1.5">Base Spearman</th>
              <th class="py-1.5">Trained Spearman</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-border font-mono">
            <tr>
              <td class="py-1.5 font-sans">Overall</td>
              <td class="py-1.5">{fmt(alsEval.reconstruction.overall.base_spearman)}</td>
              <td class="py-1.5 font-semibold text-emerald-700">{fmt(alsEval.reconstruction.overall.trained_spearman)}</td>
            </tr>
            {#if alsEval.reconstruction.targetals}
              <tr>
                <td class="py-1.5 font-sans">TargetALS</td>
                <td class="py-1.5">{fmt(alsEval.reconstruction.targetals.base_spearman)}</td>
                <td class="py-1.5 font-semibold text-emerald-700">{fmt(alsEval.reconstruction.targetals.trained_spearman)}</td>
              </tr>
            {/if}
            {#if alsEval.reconstruction.spinal_cord}
              <tr>
                <td class="py-1.5 font-sans">Spinal cord</td>
                <td class="py-1.5">{fmt(alsEval.reconstruction.spinal_cord.base_spearman)}</td>
                <td class="py-1.5 font-semibold text-emerald-700">{fmt(alsEval.reconstruction.spinal_cord.trained_spearman)}</td>
              </tr>
            {/if}
          </tbody>
        </table>
      </div>

      {#if alsEval.donor_probe}
        <div class="card">
          <h2 class="text-sm font-semibold">ALS donor-level disease probe</h2>
          <table class="mt-2 w-full border-collapse text-xs">
            <thead>
              <tr class="border-b border-border text-left text-muted-foreground">
                <th class="py-1.5">Split</th>
                <th class="py-1.5">Base F1 / AUROC</th>
                <th class="py-1.5">Trained F1 / AUROC</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-border font-mono">
              {#if alsEval.donor_probe.spot_overall}
                <tr>
                  <td class="py-1.5 font-sans">Spot overall</td>
                  <td class="py-1.5">
                    {fmt(alsEval.donor_probe.spot_overall.base_f1)} / {fmt(alsEval.donor_probe.spot_overall.base_auroc)}
                  </td>
                  <td class="py-1.5 font-semibold text-emerald-700">
                    {fmt(alsEval.donor_probe.spot_overall.trained_f1)} / {fmt(alsEval.donor_probe.spot_overall.trained_auroc)}
                  </td>
                </tr>
              {/if}
              {#if alsEval.donor_probe.capture_area_pooled}
                <tr>
                  <td class="py-1.5 font-sans">Capture-area pooled</td>
                  <td class="py-1.5">
                    {fmt(alsEval.donor_probe.capture_area_pooled.base_f1)} / {fmt(alsEval.donor_probe.capture_area_pooled.base_auroc)}
                  </td>
                  <td class="py-1.5 font-semibold text-emerald-700">
                    {fmt(alsEval.donor_probe.capture_area_pooled.trained_f1)} / {fmt(alsEval.donor_probe.capture_area_pooled.trained_auroc)}
                  </td>
                </tr>
              {/if}
            </tbody>
          </table>
        </div>
      {/if}
    </div>
  {/if}
</div>
