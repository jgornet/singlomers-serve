import { describe, expect, it, vi } from 'vitest'
import {
  batchActions, batchSampleIds, batchSegments, classifierNote, commonKeys, debouncedCheck, removeBlocked, runActions, runsRows,
} from '../lib/runs.svelte'
import type { AdminUser, Batch, BatchCheckResponse, ClassifierInfo, Run } from '../lib/types'
import { activityLine } from '../lib/utils'

const at = (minute: number) => new Date(Date.UTC(2026, 11, 17, 0, minute)).toISOString()
const run = (id: number, extra: Partial<Run> = {}) =>
  ({ id, sample_id: `s${id}`, model: 'm', task: 'embedding', state: 'done', arguments: {}, created_at: at(id), batch_id: null, batch_order: null, runs_ahead: null, ...extra }) as Run
const batch = (id: number, extra: Partial<Batch> = {}) =>
  ({ id, name: `b${id}`, model: 'm', task: 'embedding', state: 'running', total_runs: 3, done_runs: 0, failed_runs: 0, cancelled_runs: 0, created_at: at(id), runs: [], ...extra }) as Batch
const check = (passed: Record<string, boolean>) =>
  ({ passed: false, items: Object.entries(passed).map(([sample_id, ok]) => ({ sample_id, passed: ok })) }) as unknown as BatchCheckResponse

describe('New run in Batch mode (T17)', () => {
  it('prefills Run again with the samples in batch order', () => {
    const runs = [run(12, { sample_id: 'c', batch_order: 3 }), run(10, { sample_id: 'a', batch_order: 1 }), run(11, { sample_id: 'b', batch_order: 2 })]
    expect(batchSampleIds(batch(3, { runs }))).toEqual(['a', 'b', 'c'])
  })

  it('sends 1 check 300 ms after the last edit', async () => {
    vi.useFakeTimers()
    const calls: number[] = []
    const results: (number | null)[] = []
    const checkOf = (n: number) => async () => {
      calls.push(n)
      return n
    }
    const cancelFirst = debouncedCheck(300, checkOf(1), (r) => results.push(r))
    vi.advanceTimersByTime(200)
    cancelFirst() // the next edit cancels the check of the edit before
    debouncedCheck(300, checkOf(2), (r) => results.push(r))
    await vi.advanceTimersByTimeAsync(300)
    expect(calls).toEqual([2])
    expect(results).toEqual([2])
    vi.useRealTimers()
  })

  it('removes blocked samples only when 2 or more passing samples stay', () => {
    expect(removeBlocked(['a', 'b', 'c'], check({ a: true, b: false, c: true }))).toEqual(['a', 'c'])
    expect(removeBlocked(['a', 'b'], check({ a: true, b: false }))).toBeNull()
    expect(removeBlocked(['a', 'b'], check({ a: true, b: true }))).toBeNull()
  })

  it('marks an incompatible classifier and offers only the keys of each sample', () => {
    const clf = (hidden_size: number) => ({ id: 'c', name: 'c', hidden_size }) as ClassifierInfo
    const checks = [{ code: 'classifier_dim_mismatch', level: 'error' as const, message: '', metric: { model_hidden_size: 1024 } }]
    expect(classifierNote(clf(512), checks)).toContain('incompatible')
    expect(classifierNote(clf(1024), checks)).toBe('')
    expect(classifierNote(clf(512), [])).toBe('')
    expect(commonKeys([['spatial', 'X_umap'], ['X_umap', 'raw', 'spatial']], (keys) => keys)).toEqual(['spatial', 'X_umap'])
  })
})

describe('Runs with batch rows (T18) and Users (T20)', () => {
  it('filters batches and single runs, newest first', () => {
    const keys = (filter: 'all' | 'batches' | 'single') =>
      runsRows([run(1), run(2, { batch_id: 5 }), run(6)], [batch(5)], filter).map((r) => (r.kind === 'batch' ? `b${r.batch.id}` : `r${r.run.id}`))
    expect(keys('all')).toEqual(['r6', 'b5', 'r1'])
    expect(keys('batches')).toEqual(['b5'])
    expect(keys('single')).toEqual(['r6', 'r1'])
  })

  it('draws the progress bar and gives the member actions', () => {
    const states = ['done', 'done', 'deriving', 'running', 'queued', 'failed'] as const
    const b = batch(4, { total_runs: 6, runs: states.map((state, i) => run(40 + i, { state, batch_id: 4, runs_ahead: i })) })
    expect(batchSegments(b)).toEqual({ done: 2, active: 2, waiting: 0, failed: 1, cancelled: 0, queued: 1 })
    expect(runActions(b.runs[4])).toEqual({ cancel: true, open: false, retry: false, runAgain: false, delete: false })
    expect(runActions(b.runs[2])).toEqual({ cancel: true, open: false, retry: false, runAgain: false, delete: false })
    expect(runActions(b.runs[0])).toEqual({ cancel: false, open: true, retry: false, runAgain: false, delete: false })
    expect(runActions(run(9, { state: 'failed' }))).toMatchObject({ retry: false, runAgain: true, delete: true })
    expect(runActions(run(10, { state: 'cancelled', output_bytes: 1024 }))).toMatchObject({ retry: true, runAgain: true, delete: true })
  })

  it('allows Cancel in deriving and offers the right Retry', () => {
    expect(batchActions(batch(1, { state: 'deriving' })).cancel).toBe(true)
    expect(batchActions(batch(1, { state: 'running' })).cancel).toBe(true)
    expect(batchActions(batch(1, { state: 'done', done_runs: 5, failed_runs: 1 })).retry).toBe('Retry failed (1)')
    expect(batchActions(batch(1, { state: 'failed', done_runs: 6 })).retry).toBe('Retry derive')
    expect(batchActions(batch(1, { state: 'cancelled', done_runs: 6 })).retry).toBe('Retry derive')
    expect(batchActions(batch(1, { state: 'done', done_runs: 6 }))).toMatchObject({ open: true, runAgain: true, retry: null, delete: true })
  })

  it('shows batches_count of each user', () => {
    const user = { samples_count: 3, runs_count: 9, batches_count: 2, training_jobs_count: 1 } as AdminUser
    expect(activityLine(user)).toBe('3 samples · 9 runs · 2 batches · 1 jobs')
  })
})
