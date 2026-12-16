<script lang="ts">
  import cedanaLogo from './assets/cedana-light.svg'
  import { getJson } from './lib/api'
  import { refresh, stopPolling } from './lib/runs.svelte'
  import { stopTrainingPolling } from './lib/training.svelte'
  import type { AppConfig, ModelsResponse, Run, Sample, TrainingJob } from './lib/types'
  import { cn, formatGiB, statePillClass } from './lib/utils'
  import Classification from './views/Classification.svelte'
  import Embedding from './views/Embedding.svelte'
  import NewRun from './views/NewRun.svelte'
  import NewTrainingJob from './views/NewTrainingJob.svelte'
  import Runs from './views/Runs.svelte'
  import Samples from './views/Samples.svelte'
  import Simulation from './views/Simulation.svelte'
  import Training from './views/Training.svelte'
  import TrainingJobDetail from './views/TrainingJobDetail.svelte'

  type Route =
    | { kind: 'samples' }
    | { kind: 'runs' }
    | { kind: 'new-run'; sampleId: string | null; prefill: Run | null }
    | { kind: 'result'; run: Run }
    | { kind: 'training' }
    | { kind: 'new-training' }
    | { kind: 'training-detail'; job: TrainingJob }

  let route = $state<Route>({ kind: 'samples' })
  let config = $state<AppConfig | null>(null)
  let modelsResp = $state<ModelsResponse>({ models: [], list_error: null, spoke_error: null })

  async function loadHeader() {
    const [cfg, mdl] = await Promise.all([
      getJson<AppConfig>('/config').catch(() => null),
      getJson<ModelsResponse>('/models').catch(() => ({ models: [], list_error: null, spoke_error: null })),
    ])
    if (cfg) config = cfg
    modelsResp = mdl
  }

  $effect(() => {
    void loadHeader()
    void refresh(true)
    return () => {
      stopPolling()
      stopTrainingPolling()
    }
  })

  const primaryModel = $derived(modelsResp.models.find((m) => m.callable) ?? modelsResp.models[0] ?? null)
</script>

<div class="flex min-h-screen flex-col bg-background text-foreground">
  <header class="border-b border-border bg-white">
    <div class="mx-auto flex h-14 max-w-7xl items-center gap-4 px-5">
      <div class="flex items-center gap-2.5 pr-2">
        <img src={cedanaLogo} alt="cedana" class="h-5 w-auto" />
        <span class="badge">singlomers</span>
      </div>
      <nav class="flex items-center gap-1" aria-label="Views">
        <button
          type="button"
          class={cn(
            'rounded-md px-3 py-1.5 text-sm font-medium',
            route.kind === 'samples' ? 'bg-muted text-foreground' : 'text-muted-foreground hover:text-foreground',
          )}
          onclick={() => (route = { kind: 'samples' })}
        >
          Samples
        </button>
        <button
          type="button"
          class={cn(
            'rounded-md px-3 py-1.5 text-sm font-medium',
            route.kind === 'runs' || route.kind === 'new-run' || route.kind === 'result'
              ? 'bg-muted text-foreground'
              : 'text-muted-foreground hover:text-foreground',
          )}
          onclick={() => (route = { kind: 'runs' })}
        >
          Runs
        </button>
        {#if config?.training_enabled !== false}
          <button
            type="button"
            class={cn(
              'rounded-md px-3 py-1.5 text-sm font-medium',
              route.kind === 'training' || route.kind === 'new-training' || route.kind === 'training-detail'
                ? 'bg-muted text-foreground'
                : 'text-muted-foreground hover:text-foreground',
            )}
            onclick={() => (route = { kind: 'training' })}
          >
            Training
          </button>
        {/if}
      </nav>
      <div class="ml-auto flex items-center gap-4 text-xs text-muted-foreground">
        {#if primaryModel}
          <span class="flex items-center gap-1.5">
            <span class="font-mono">{primaryModel.name}</span>
            {#if primaryModel.state}
              <span class={cn('badge font-semibold', statePillClass(primaryModel.state))}>{primaryModel.state}</span>
            {/if}
          </span>
        {/if}
        {#if config}
          <span>Data {formatGiB(config.used_bytes)} of {formatGiB(config.max_data_bytes)}</span>
        {/if}
      </div>
    </div>
  </header>

  <main class="mx-auto w-full max-w-7xl flex-1 p-5">
    {#if modelsResp.spoke_error}
      <div class="mb-4 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
        Spoke state unavailable: {modelsResp.spoke_error}
      </div>
    {/if}

    {#if route.kind === 'samples'}
      <Samples
        models={modelsResp.models}
        onChanged={loadHeader}
        onNewRun={(sample: Sample) => (route = { kind: 'new-run', sampleId: sample.id, prefill: null })}
      />
    {:else if route.kind === 'new-run'}
      <NewRun
        {config}
        models={modelsResp.models}
        initialSampleId={route.sampleId}
        prefillRun={route.prefill}
        onStarted={() => {
          void loadHeader()
          route = { kind: 'runs' }
        }}
        onCancel={() => (route = { kind: 'runs' })}
      />
    {:else if route.kind === 'runs'}
      <Runs
        onChanged={loadHeader}
        onNewRun={() => (route = { kind: 'new-run', sampleId: null, prefill: null })}
        onRunAgain={(run) => (route = { kind: 'new-run', sampleId: run.sample_id, prefill: run })}
        onOpen={(run) => (route = { kind: 'result', run })}
      />
    {:else if route.kind === 'training'}
      <Training
        onNewJob={() => (route = { kind: 'new-training' })}
        onOpen={(job) => (route = { kind: 'training-detail', job })}
        onModelsChanged={() => void loadHeader()}
      />
    {:else if route.kind === 'new-training'}
      <NewTrainingJob
        {config}
        models={modelsResp.models}
        onStarted={(job) => (route = { kind: 'training-detail', job })}
        onCancel={() => (route = { kind: 'training' })}
      />
    {:else if route.kind === 'training-detail'}
      <TrainingJobDetail
        job={route.job}
        onBack={() => (route = { kind: 'training' })}
        onModelsChanged={() => void loadHeader()}
      />
    {:else if route.run.task === 'embedding'}
      <Embedding run={route.run} onBack={() => (route = { kind: 'runs' })} />
    {:else if route.run.task === 'classification'}
      <Classification run={route.run} onBack={() => (route = { kind: 'runs' })} />
    {:else}
      <Simulation run={route.run} onBack={() => (route = { kind: 'runs' })} />
    {/if}
  </main>

  <footer class="border-t border-border bg-muted/40 px-5 py-2.5 text-xs text-muted-foreground">
    <div class="mx-auto max-w-7xl">
      {#if route.kind === 'runs'}
        The page reads the runs each 2 s while a run is queued, running, waiting or deriving.
      {:else}
        A sample with an error cannot start a run. A warning has an action in the run form.
      {/if}
    </div>
  </footer>
</div>
