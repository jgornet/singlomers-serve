import { describe, expect, it } from 'vitest'
import { authErrorMessage, providerLabel, safeReturnPath, userInitials } from './auth.svelte'

describe('auth helpers', () => {
  it('maps known OAuth callback error codes without reflecting arbitrary text', () => {
    expect(authErrorMessage(null)).toBeNull()
    expect(authErrorMessage('revoked')).toContain('revoked')
    expect(authErrorMessage('unverified_email')).toContain('verified email')
    expect(authErrorMessage('<script>alert(1)</script>')).toBe('Sign-in could not be completed. Please try again.')
  })

  it('strips auth_error and blocks protocol-relative return paths', () => {
    expect(safeReturnPath('/', '?auth_error=revoked')).toBe('/')
    expect(safeReturnPath('/', '?tab=runs&auth_error=expired')).toBe('/?tab=runs')
    expect(safeReturnPath('//evil.example.org', '')).toBe('/')
  })

  it('formats provider labels and user initials', () => {
    expect(providerLabel('google')).toBe('Continue with Google')
    expect(providerLabel('github')).toBe('Continue with GitHub')
    expect(userInitials({ name: 'James Gornet', login: 'jgornet' })).toBe('JG')
    expect(userInitials({ name: '', login: 'bobdev' })).toBe('BO')
  })
})
