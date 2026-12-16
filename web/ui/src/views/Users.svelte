<script lang="ts">
  import { listUsers, revokeUser, unrevokeUser, userInitials } from '../lib/auth.svelte'
  import type { AdminUser } from '../lib/types'
  import { cn, formatTime } from '../lib/utils'

  interface Props {
    currentUserId: number | null
  }

  let { currentUserId }: Props = $props()

  let users = $state<AdminUser[]>([])
  let loading = $state(true)
  let error = $state('')
  let query = $state('')
  let busyUserId = $state<number | null>(null)
  let revokingId = $state<number | null>(null)
  let revokeReason = $state('')

  async function refreshUsers() {
    loading = true
    error = ''
    try {
      users = await listUsers()
    } catch (err) {
      error = err instanceof Error ? err.message : String(err)
    } finally {
      loading = false
    }
  }

  $effect(() => {
    void refreshUsers()
  })

  async function confirmRevoke(userId: number) {
    busyUserId = userId
    error = ''
    try {
      const updated = await revokeUser(userId, revokeReason.trim())
      users = users.map((u) => (u.id === userId ? updated : u))
      revokingId = null
      revokeReason = ''
    } catch (err) {
      error = err instanceof Error ? err.message : String(err)
    } finally {
      busyUserId = null
    }
  }

  async function handleUnrevoke(userId: number) {
    busyUserId = userId
    error = ''
    try {
      const updated = await unrevokeUser(userId)
      users = users.map((u) => (u.id === userId ? updated : u))
    } catch (err) {
      error = err instanceof Error ? err.message : String(err)
    } finally {
      busyUserId = null
    }
  }

  const filtered = $derived.by(() => {
    const q = query.trim().toLowerCase()
    if (!q) return users
    return users.filter(
      (u) =>
        u.login.toLowerCase().includes(q) ||
        u.name.toLowerCase().includes(q) ||
        (u.email ?? '').toLowerCase().includes(q) ||
        u.provider.toLowerCase().includes(q),
    )
  })

  const totalSessions = $derived(users.reduce((acc, u) => acc + u.active_sessions, 0))
  const revokedCount = $derived(users.filter((u) => u.revoked).length)
</script>

<div class="space-y-5">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-lg font-semibold">Users</h1>
      <p class="text-xs text-muted-foreground">
        Accounts signed in via Google and GitHub OAuth. Revoking an account terminates all active sessions immediately
        and blocks matching verified emails across providers.
      </p>
    </div>
    <button type="button" class="btn" onclick={() => void refreshUsers()} disabled={loading}>Refresh</button>
  </div>

  {#if error}
    <div class="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">{error}</div>
  {/if}

  <div class="grid gap-4 sm:grid-cols-3">
    <div class="card">
      <div class="text-xs text-muted-foreground">Signed-in accounts</div>
      <div class="mt-1 text-2xl font-semibold">{users.length}</div>
      <div class="mt-1 text-xs text-muted-foreground">
        {users.filter((u) => u.provider === 'google').length} Google · {users.filter((u) => u.provider === 'github').length} GitHub
      </div>
    </div>
    <div class="card">
      <div class="text-xs text-muted-foreground">Active browser sessions</div>
      <div class="mt-1 text-2xl font-semibold">{totalSessions}</div>
      <div class="mt-1 text-xs text-muted-foreground">7-day session TTL</div>
    </div>
    <div class="card">
      <div class="text-xs text-muted-foreground">Revoked accounts</div>
      <div class="mt-1 text-2xl font-semibold">{revokedCount}</div>
      <div class="mt-1 text-xs text-muted-foreground">Blocked on every API request and callback</div>
    </div>
  </div>

  <div class="card space-y-3">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <input
        type="search"
        bind:value={query}
        placeholder="Filter by name, email, or GitHub username..."
        class="w-full max-w-sm rounded-md border border-border bg-white px-3 py-1.5 text-sm"
      />
      <span class="text-xs text-muted-foreground">{filtered.length} of {users.length} accounts</span>
    </div>

    <div class="overflow-x-auto">
      <table class="w-full border-collapse">
        <thead>
          <tr class="border-b border-border">
            <th class="th">Account</th>
            <th class="th">Provider</th>
            <th class="th">Status</th>
            <th class="th">Activity</th>
            <th class="th">Last seen</th>
            <th class="th text-right">Actions</th>
          </tr>
        </thead>
        <tbody class="divide-y divide-border">
          {#each filtered as u (u.id)}
            <tr>
              <td class="td">
                <div class="flex items-center gap-2.5">
                  {#if u.avatar_url}
                    <img src={u.avatar_url} alt="" class="h-7 w-7 rounded-full border border-border object-cover" />
                  {:else}
                    <span
                      class="flex h-7 w-7 items-center justify-center rounded-full bg-muted text-xs font-semibold text-muted-foreground"
                    >
                      {userInitials(u)}
                    </span>
                  {/if}
                  <div>
                    <div class="font-medium">{u.name}</div>
                    <div class="text-xs text-muted-foreground">
                      <span class="font-mono">{u.login}</span>
                      {#if u.email && u.email !== u.login}
                        <span> · {u.email}</span>
                      {/if}
                    </div>
                  </div>
                </div>
              </td>
              <td class="td">
                <span class="badge uppercase">{u.provider}</span>
              </td>
              <td class="td">
                <div class="flex flex-col gap-0.5">
                  <div>
                    {#if u.revoked}
                      <span class="badge bg-red-100 font-semibold text-red-800">revoked</span>
                    {:else if u.is_admin}
                      <span class="badge bg-emerald-100 font-semibold text-emerald-800">admin</span>
                    {:else}
                      <span class="badge">active</span>
                    {/if}
                    {#if u.active_sessions > 0}
                      <span class="ml-1 text-xs text-muted-foreground">({u.active_sessions} session{u.active_sessions === 1 ? '' : 's'})</span>
                    {/if}
                  </div>
                  {#if u.revoked && u.revoked_reason}
                    <span class="text-xs text-red-700">{u.revoked_reason}</span>
                  {/if}
                </div>
              </td>
              <td class="td text-xs text-muted-foreground">
                <div>{u.samples_count} samples · {u.runs_count} runs · {u.training_jobs_count} jobs</div>
                {#if u.last_action}
                  <div class="font-mono text-[11px]">{u.last_action}</div>
                {/if}
              </td>
              <td class="td text-xs text-muted-foreground">{formatTime(u.last_seen_at)}</td>
              <td class="td text-right">
                {#if u.revoked}
                  <button
                    type="button"
                    class="btn text-xs"
                    disabled={busyUserId === u.id}
                    onclick={() => void handleUnrevoke(u.id)}
                  >
                    Restore
                  </button>
                {:else if u.id === currentUserId || u.is_admin}
                  <span class="text-xs text-muted-foreground">—</span>
                {:else if revokingId === u.id}
                  <div class="inline-flex items-center gap-1.5">
                    <input
                      type="text"
                      bind:value={revokeReason}
                      placeholder="Reason (optional)"
                      class="w-36 rounded-md border border-border px-2 py-1 text-xs"
                    />
                    <button
                      type="button"
                      class={cn('btn border-red-300 bg-red-600 text-xs text-white hover:bg-red-700')}
                      disabled={busyUserId === u.id}
                      onclick={() => void confirmRevoke(u.id)}
                    >
                      Confirm
                    </button>
                    <button
                      type="button"
                      class="btn text-xs"
                      onclick={() => {
                        revokingId = null
                        revokeReason = ''
                      }}
                    >
                      Cancel
                    </button>
                  </div>
                {:else}
                  <button
                    type="button"
                    class="btn border-red-200 text-xs text-red-700 hover:bg-red-50"
                    disabled={busyUserId === u.id}
                    onclick={() => {
                      revokingId = u.id
                      revokeReason = ''
                    }}
                  >
                    Revoke
                  </button>
                {/if}
              </td>
            </tr>
          {:else}
            <tr>
              <td colspan="6" class="td py-8 text-center text-xs text-muted-foreground">
                {loading ? 'Loading accounts...' : 'No matching accounts.'}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  </div>
</div>
