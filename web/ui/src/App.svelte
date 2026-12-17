<script lang="ts">
  import cedanaLogo from './assets/cedana-light.svg'
  import { getJson, setUnauthorizedHandler } from './lib/api'
  import { authState, loadAuth, signOut, userInitials } from './lib/auth.svelte'
  import { batchSampleIds, refresh, stopPolling } from './lib/runs.svelte'
  import { stopTrainingPolling } from './lib/training.svelte'
  import type { AppConfig, Batch, ModelsResponse, Run, TrainingJob } from './lib/types'
  import { cn, formatGiB, statePillClass } from './lib/utils'
  import BatchClassification from './views/BatchClassification.svelte'
  import BatchEmbedding from './views/BatchEmbedding.svelte'
  import BatchSimulation from './views/BatchSimulation.svelte'
  import Classification from './views/Classification.svelte'
  import Embedding from './views/Embedding.svelte'
  import NewRun from './views/NewRun.svelte'
  import NewTrainingJob from './views/NewTrainingJob.svelte'
  import Runs from './views/Runs.svelte'
  import Samples from './views/Samples.svelte'
  import SignIn from './views/SignIn.svelte'
  import Simulation from './views/Simulation.svelte'
  import Training from './views/Training.svelte'
  import TrainingJobDetail from './views/TrainingJobDetail.svelte'
  import Users from './views/Users.svelte'

  type Route =
    | { kind: 'samples' }
    | { kind: 'runs' }
    | { kind: 'new-run'; sampleIds: string[]; prefill: Run | null; prefillBatch: Batch | null }
    | { kind: 'result'; run: Run }
    | { kind: 'batch-result'; batch: Batch }
    | { kind: 'training' }
    | { kind: 'new-training'; embeddingBatchId: number | null }
    | { kind: 'training-detail'; job: TrainingJob }
    | { kind: 'users' }

  let route = $state<Route>({ kind: 'samples' })
  let config = $state<AppConfig | null>(null)
  let modelsResp = $state<ModelsResponse>({ models: [], list_error: null, spoke_error: null })
  let signingOut = $state(false)

  async function loadHeader() {
    const [cfg, mdl] = await Promise.all([
      getJson<AppConfig>('/config').catch(() => null),
      getJson<ModelsResponse>('/models').catch(() => ({ models: [], list_error: null, spoke_error: null })),
    ])
    if (cfg) config = cfg
    modelsResp = mdl
  }

  $effect(() => {
    setUnauthorizedHandler(() => {
      stopPolling()
      stopTrainingPolling()
      void loadAuth()
    })
    void loadAuth()
    return () => {
      setUnauthorizedHandler(null)
      stopPolling()
      stopTrainingPolling()
    }
  })

  const canEnterApp = $derived(authState.ready && (!authState.authEnabled || authState.authenticated))

  $effect(() => {
    if (!canEnterApp) return
    void loadHeader()
    void refresh(true)
    return () => {
      stopPolling()
      stopTrainingPolling()
    }
  })

  async function handleSignOut() {
    signingOut = true
    try {
      stopPolling()
      stopTrainingPolling()
      await signOut()
      route = { kind: 'samples' }
    } finally {
      signingOut = false
    }
  }

  const primaryModel = $derived(modelsResp.models.find((m) => m.callable) ?? modelsResp.models[0] ?? null)
</script>

{#if !authState.ready}
  <div class="flex min-h-screen items-center justify-center bg-background text-xs text-muted-foreground">
    Loading...
  </div>
{:else if authState.authEnabled && !authState.authenticated}
  <SignIn providers={authState.providers} error={authState.error} />
{:else}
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
              route.kind === 'runs' || route.kind === 'new-run' || route.kind === 'result' || route.kind === 'batch-result'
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
          {#if authState.user?.is_admin}
            <button
              type="button"
              class={cn(
                'rounded-md px-3 py-1.5 text-sm font-medium',
                route.kind === 'users' ? 'bg-muted text-foreground' : 'text-muted-foreground hover:text-foreground',
              )}
              onclick={() => (route = { kind: 'users' })}
            >
              Users
            </button>
          {/if}
        </nav>
        <div class="ml-auto flex items-center gap-4 text-xs text-muted-foreground">
          {#if primaryModel}
            <span class="hidden items-center gap-1.5 sm:flex">
              <span class="font-mono">{primaryModel.name}</span>
              {#if primaryModel.state}
                <span class={cn('badge font-semibold', statePillClass(primaryModel.state))}>{primaryModel.state}</span>
              {/if}
            </span>
          {/if}
          {#if config}
            <span class="hidden md:inline">Data {formatGiB(config.used_bytes)} of {formatGiB(config.max_data_bytes)}</span>
          {/if}
          {#if authState.user}
            <div class="flex items-center gap-2 border-l border-border pl-3">
              {#if authState.user.avatar_url}
                <img
                  src={authState.user.avatar_url}
                  alt=""
                  class="h-6 w-6 rounded-full border border-border object-cover"
                />
              {:else}
                <span
                  class="flex h-6 w-6 items-center justify-center rounded-full bg-muted text-[11px] font-semibold text-foreground"
                >
                  {userInitials(authState.user)}
                </span>
              {/if}
              <span class="max-w-[140px] truncate font-medium text-foreground" title={authState.user.email ?? authState.user.login}>
                {authState.user.login}
              </span>
              <button
                type="button"
                class="rounded px-2 py-1 text-xs font-medium text-muted-foreground hover:bg-muted hover:text-foreground"
                disabled={signingOut}
                onclick={() => void handleSignOut()}
              >
                Sign out
              </button>
            </div>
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
          onNewRun={(sampleIds) => (route = { kind: 'new-run', sampleIds, prefill: null, prefillBatch: null })}
        />
      {:else if route.kind === 'new-run'}
        <NewRun
          {config}
          models={modelsResp.models}
          initialSampleIds={route.sampleIds}
          prefillRun={route.prefill}
          prefillBatch={route.prefillBatch}
          onStarted={() => {
            void loadHeader()
            route = { kind: 'runs' }
          }}
          onCancel={() => (route = { kind: 'runs' })}
        />
      {:else if route.kind === 'runs'}
        <Runs
          onChanged={loadHeader}
          onNewRun={() => (route = { kind: 'new-run', sampleIds: [], prefill: null, prefillBatch: null })}
          onRunAgain={(run) => (route = { kind: 'new-run', sampleIds: [run.sample_id], prefill: run, prefillBatch: null })}
          onRunAgainBatch={(batch) =>
            (route = { kind: 'new-run', sampleIds: batchSampleIds(batch), prefill: null, prefillBatch: batch })}
          onOpen={(run) => (route = { kind: 'result', run })}
          onOpenBatch={(batch) => (route = { kind: 'batch-result', batch })}
        />
      {:else if route.kind === 'training'}
        <Training
          onNewJob={() => (route = { kind: 'new-training', embeddingBatchId: null })}
          onOpen={(job) => (route = { kind: 'training-detail', job })}
          onModelsChanged={() => void loadHeader()}
        />
      {:else if route.kind === 'new-training'}
        <NewTrainingJob
          {config}
          models={modelsResp.models}
          initialEmbeddingBatchId={route.embeddingBatchId}
          onStarted={(job) => (route = { kind: 'training-detail', job })}
          onCancel={() => (route = { kind: 'training' })}
        />
      {:else if route.kind === 'training-detail'}
        <TrainingJobDetail
          job={route.job}
          onBack={() => (route = { kind: 'training' })}
          onModelsChanged={() => void loadHeader()}
        />
      {:else if route.kind === 'users'}
        <Users currentUserId={authState.user?.id ?? null} />
      {:else if route.kind === 'batch-result' && route.batch.task === 'embedding'}
        <BatchEmbedding
          batch={route.batch}
          onBack={() => (route = { kind: 'runs' })}
          onFitClassifier={(embeddingBatchId) => (route = { kind: 'new-training', embeddingBatchId })}
        />
      {:else if route.kind === 'batch-result' && route.batch.task === 'classification'}
        <BatchClassification batch={route.batch} onBack={() => (route = { kind: 'runs' })} />
      {:else if route.kind === 'batch-result'}
        <BatchSimulation
          batch={route.batch}
          onBack={() => (route = { kind: 'runs' })}
          onOpenRun={(run) => (route = { kind: 'result', run })}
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
          The page reads the runs and the batches each 2 s while a run or a batch is active.
        {:else if route.kind === 'users'}
          Revoking a user clears all active sessions immediately and blocks matching verified emails across providers.
        {:else}
          A sample with an error cannot start a run. A warning has an action in the run form.
        {/if}
      </div>
    </footer>
  </div>
{/if}
