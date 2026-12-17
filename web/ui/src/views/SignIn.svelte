<script lang="ts">
  import cedanaLogo from '../assets/cedana-light.svg'
  import { providerLabel, safeReturnPath } from '../lib/auth.svelte'
  import type { AuthProvider } from '../lib/types'

  interface Props {
    providers: AuthProvider[]
    error: string | null
  }

  let { providers, error }: Props = $props()

  const returnTo = $derived(
    typeof window !== 'undefined' ? safeReturnPath(window.location.pathname, window.location.search) : '/',
  )
</script>

<div class="flex min-h-screen flex-col items-center justify-center bg-background px-4 py-12 text-foreground">
  <div class="card w-full max-w-md p-6">
    <div class="flex items-center gap-2.5">
      <img src={cedanaLogo} alt="cedana" class="h-5 w-auto" />
      <span class="badge">singlomers</span>
    </div>

    <h1 class="mt-5 text-lg font-semibold">Sign in to singlomers</h1>
    <p class="mt-1 text-xs text-muted-foreground">
      Spatial transcriptomics inference, QC normalization, and fine-tuning on the Cedana Token Factory.
    </p>

    {#if error}
      <div class="mt-4 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800" role="alert">
        {error}
      </div>
    {/if}

    <div class="mt-5 space-y-2.5">
      {#each providers as provider (provider)}
        <a
          href={`/auth/${provider}?return_to=${encodeURIComponent(returnTo)}`}
          class="btn flex w-full items-center justify-center gap-2.5 py-2.5 text-sm font-medium"
        >
          {#if provider === 'google'}
            <svg class="h-4 w-4 shrink-0" viewBox="0 0 24 24" aria-hidden="true">
              <path
                fill="#4285F4"
                d="M23.49 12.27c0-.79-.07-1.54-.19-2.27H12v4.51h6.47c-.29 1.48-1.14 2.73-2.4 3.58v3h3.86c2.26-2.09 3.56-5.17 3.56-8.82z"
              />
              <path
                fill="#34A853"
                d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.86-3c-1.08.72-2.45 1.16-4.07 1.16-3.13 0-5.78-2.11-6.73-4.96H1.29v3.09C3.26 21.3 7.31 24 12 24z"
              />
              <path
                fill="#FBBC05"
                d="M5.27 14.29c-.25-.72-.38-1.49-.38-2.29s.14-1.57.38-2.29V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.98-3.09z"
              />
              <path
                fill="#EA4335"
                d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.98 3.09c.95-2.85 3.6-4.96 6.73-4.96z"
              />
            </svg>
          {:else}
            <svg class="h-4 w-4 shrink-0 fill-current" viewBox="0 0 24 24" aria-hidden="true">
              <path
                d="M12 .3a12 12 0 0 0-3.8 23.38c.6.12.83-.26.83-.57L9 21.07c-3.34.72-4.04-1.61-4.04-1.61-.55-1.39-1.34-1.76-1.34-1.76-1.08-.74.09-.73.09-.73 1.2.09 1.83 1.24 1.83 1.24 1.07 1.83 2.81 1.3 3.5 1 .1-.78.42-1.31.76-1.61-2.67-.3-5.47-1.33-5.47-5.93 0-1.31.47-2.38 1.24-3.22-.14-.3-.54-1.52.1-3.18 0 0 1-.32 3.3 1.23a11.5 11.5 0 0 1 6 0c2.28-1.55 3.29-1.23 3.29-1.23.64 1.66.24 2.88.12 3.18.77.84 1.23 1.91 1.23 3.22 0 4.61-2.8 5.63-5.48 5.92.42.36.81 1.1.81 2.22l-.01 3.29c0 .31.2.69.82.57A12 12 0 0 0 12 .3"
              />
            </svg>
          {/if}
          <span>{providerLabel(provider)}</span>
        </a>
      {/each}

      {#if providers.length === 0}
        <p class="py-2 text-center text-xs text-muted-foreground">No OAuth sign-in provider is configured.</p>
      {/if}
    </div>
  </div>
</div>
