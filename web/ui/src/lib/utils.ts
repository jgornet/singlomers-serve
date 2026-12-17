import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'
import type { AdminUser } from './types'

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs))
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return '—'
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let value = bytes / 1024
  let i = 0
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024
    i++
  }
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[i]}`
}

export function formatGiB(bytes: number): string {
  const gib = bytes / 2 ** 30
  return gib >= 10 ? `${gib.toFixed(0)} GiB` : `${gib.toFixed(1)} GiB`
}

export function formatTime(iso: string | null | undefined): string {
  if (!iso) return ''
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
}

export function statePillClass(state: string | null | undefined): string {
  switch (state) {
    case 'done':
    case 'serving':
      return 'bg-emerald-100 text-emerald-800'
    case 'running':
    case 'deriving':
    case 'waking':
    case 'starting':
    case 'uploading':
      return 'bg-accent/10 text-accent'
    case 'waiting':
    case 'preempted':
    case 'recovering':
      return 'bg-amber-100 text-amber-900'
    case 'failed':
      return 'bg-red-100 text-red-800'
    default:
      return 'bg-muted text-muted-foreground'
  }
}

// The activity of 1 user in the Users table (open question 26).
export function activityLine(
  user: Pick<AdminUser, 'samples_count' | 'runs_count' | 'batches_count' | 'training_jobs_count'>,
): string {
  return `${user.samples_count} samples · ${user.runs_count} runs · ${user.batches_count} batches · ${user.training_jobs_count} jobs`
}
