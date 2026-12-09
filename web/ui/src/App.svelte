<script lang="ts">
  import cedanaLogo from './assets/cedana-light.svg'
  import { getJson } from './lib/api'
  import type { AppConfig, ModelsResponse, Sample } from './lib/types'
  import { cn, formatGiB, statePillClass } from './lib/utils'
  import Samples from './views/Samples.svelte'

  type View = 'samples' | 'runs'

  let view = $state<View>('samples')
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
    loadHeader()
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
            view === 'samples' ? 'bg-muted text-foreground' : 'text-muted-foreground hover:text-foreground',
          )}
          onclick={() => (view = 'samples')}
        >
          Samples
        </button>
        <button
          type="button"
          class={cn(
            'rounded-md px-3 py-1.5 text-sm font-medium',
            view === 'runs' ? 'bg-muted text-foreground' : 'text-muted-foreground hover:text-foreground',
          )}
          onclick={() => (view = 'runs')}
        >
          Runs
        </button>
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
    {#if view === 'samples'}
      <Samples onChanged={loadHeader} onNewRun={() => (view = 'runs')} />
    {:else}
      <div class="card text-sm text-muted-foreground">Runs view is added in Step 9.</div>
    {/if}
  </main>

  <footer class="border-t border-border bg-muted/40 px-5 py-2.5 text-xs text-muted-foreground">
    <div class="mx-auto max-w-7xl">
      A sample with an error cannot start a run. A warning has an action in the run form.
    </div>
  </footer>
</div>
