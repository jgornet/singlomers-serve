import { getJson, send } from './api'
import type { AdminUser, AuthMeResponse, AuthProvider, AuthUser } from './types'

const AUTH_ERRORS: Record<string, string> = {
  revoked: 'Your access to singlomers.com has been revoked.',
  expired: 'The sign-in session expired before completion. Please try again.',
  cancelled: 'Sign-in was cancelled.',
  unverified_email: 'Your account must have a verified email address to sign in.',
  provider_error: 'The identity provider could not complete sign-in. Please try again.',
}

export function authErrorMessage(code: string | null | undefined): string | null {
  if (!code) return null
  return AUTH_ERRORS[code] ?? 'Sign-in could not be completed. Please try again.'
}

export function providerLabel(provider: AuthProvider): string {
  return provider === 'google' ? 'Continue with Google' : 'Continue with GitHub'
}

export function safeReturnPath(pathname: string, search: string): string {
  const path = pathname.startsWith('/') && !pathname.startsWith('//') ? pathname : '/'
  const params = new URLSearchParams(search)
  params.delete('auth_error')
  const qs = params.toString()
  return qs ? `${path}?${qs}` : path
}

export function userInitials(user: Pick<AuthUser, 'name' | 'login'>): string {
  const source = (user.name || user.login || '?').trim()
  const parts = source.split(/\s+/).filter(Boolean)
  if (parts.length >= 2) {
    return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase()
  }
  return source.slice(0, 2).toUpperCase()
}

export const authState = $state<{
  ready: boolean
  authEnabled: boolean
  authenticated: boolean
  providers: AuthProvider[]
  user: AuthUser | null
  error: string | null
}>({
  ready: false,
  authEnabled: false,
  authenticated: false,
  providers: [],
  user: null,
  error: null,
})

export async function loadAuth(): Promise<void> {
  let urlError: string | null = null
  if (typeof window !== 'undefined') {
    const params = new URLSearchParams(window.location.search)
    urlError = authErrorMessage(params.get('auth_error'))
    if (params.has('auth_error')) {
      const clean = safeReturnPath(window.location.pathname, window.location.search)
      window.history.replaceState({}, '', clean)
    }
  }
  try {
    const me = await getJson<AuthMeResponse>('/auth/me')
    authState.authEnabled = me.auth_enabled
    authState.authenticated = me.authenticated
    authState.providers = me.providers
    authState.user = me.user
    authState.error = urlError ?? me.error ?? null
  } catch (err) {
    authState.error = urlError ?? (err instanceof Error ? err.message : String(err))
  } finally {
    authState.ready = true
  }
}

export async function signOut(): Promise<void> {
  await send<{ ok: boolean }>('POST', '/auth/logout')
  authState.authenticated = !authState.authEnabled
  authState.user = null
  authState.error = null
}

export async function listUsers(): Promise<AdminUser[]> {
  const resp = await getJson<{ users: AdminUser[] }>('/users')
  return resp.users
}

export async function revokeUser(userId: number, reason: string): Promise<AdminUser> {
  return send<AdminUser>('POST', `/users/${userId}/revoke`, { reason })
}

export async function unrevokeUser(userId: number): Promise<AdminUser> {
  return send<AdminUser>('POST', `/users/${userId}/unrevoke`)
}
