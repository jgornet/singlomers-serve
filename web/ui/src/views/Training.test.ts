import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  buildPreemptionChart,
  canDeleteJob,
  classifierFitSources,
  compatibleClassifiers,
  defaultBudgetSeconds,
  is1BBaseModel,
  refreshTraining,
  showsSampleChecklist,
  sourceId,
  stopTrainingPolling,
  trainingState,
} from '../lib/training.svelte'
import type { Batch, Run } from '../lib/types'

describe('training UI helpers (T25)', () => {
  it('computes per-recipe GPU budget defaults', () => {
    expect(defaultBudgetSeconds('fine-tune')).toBe(14400)
    expect(defaultBudgetSeconds('als-finetune')).toBe(28800)
    expect(defaultBudgetSeconds('als-pretrain')).toBe(28800)
    expect(defaultBudgetSeconds('classifier-fit')).toBe(3600)
  })

  it('guards 1B base models from single-GPU training', () => {
    expect(is1BBaseModel('cifm-v2-1b-data-v2-33m')).toBe(true)
    expect(is1BBaseModel('cifm-v2-100m-data-v1-23m')).toBe(false)
  })

  it('guards delete when a job is active, deployed, or has an active classifier', () => {
    expect(canDeleteJob({ state: 'running', deployed_model: null })).toBe(false)
    expect(canDeleteJob({ state: 'done', deployed_model: 'ft-als-v1' })).toBe(false)
    expect(canDeleteJob({ state: 'done', deployed_model: null, active_classifier: true })).toBe(false)
    expect(canDeleteJob({ state: 'done', deployed_model: null })).toBe(true)
    expect(canDeleteJob({ state: 'failed', deployed_model: null })).toBe(true)
  })

  it('builds SVG loss/Spearman paths and preemption markers', () => {
    const geom = buildPreemptionChart([
      { epoch: 1, val_loss: 2.0, val_spearman: 0.45 },
      { epoch: 2, val_loss: 1.5, val_spearman: 0.55, preempted: true },
      { epoch: 3, val_loss: 1.1, val_spearman: 0.64 },
    ])
    expect(geom.lossPath.startsWith('M')).toBe(true)
    expect(geom.spearmanPath.startsWith('M')).toBe(true)
    expect(geom.preemptionXs).toHaveLength(1)
    expect(geom.maxEpoch).toBe(3)
  })

  it('filters classifiers by compatible hidden size when known', () => {
    const list = [
      {
        id: 'c1',
        name: '100m-head',
        source: 'trained' as const,
        job_id: 'j1',
        base_model: 'cifm-v2-100m',
        hidden_size: 512,
        classes: ['A', 'B'],
        s3_uri: 's3://bkt/c1.skops',
        sha256: 'a'.repeat(64),
        created_at: '2026-01-01T00:00:00Z',
      },
      {
        id: 'c2',
        name: '1b-head',
        source: 'upload' as const,
        job_id: null,
        base_model: null,
        hidden_size: 1536,
        classes: ['A', 'B'],
        s3_uri: 's3://bkt/c2.skops',
        sha256: 'b'.repeat(64),
        created_at: '2026-01-01T00:00:00Z',
      },
    ]
    expect(compatibleClassifiers(list, 512).map((c) => c.id)).toEqual(['c1'])
    expect(compatibleClassifiers(list, null).map((c) => c.id)).toEqual(['c1', 'c2'])
  })
})

describe('classifier-fit sources (T20)', () => {
  const noCentre = { with_centre_cells: 'false' }
  const run = (id: number, extra: Partial<Run> = {}) =>
    ({ id, sample_id: `s${id}`, sample_name: `s${id}.h5ad`, model: 'm', task: 'embedding', state: 'done', arguments: noCentre, batch_id: null, ...extra }) as Run
  const batch = (id: number, extra: Partial<Batch> = {}) =>
    ({ id, model: 'm', task: 'embedding', state: 'done', done_runs: 8, total_runs: 8, arguments: noCentre, ...extra }) as Batch

  it('lists done embedding batches and standalone runs without centre cells', () => {
    const sources = classifierFitSources(
      [run(1), run(2, { batch_id: 3 }), run(4, { arguments: { with_centre_cells: 'true' } }), run(5, { state: 'running' })],
      [batch(3), batch(6, { state: 'deriving' }), batch(7, { task: 'classification' })],
    )
    expect(sources.map((s) => s.value)).toEqual(['batch:3', 'run:1'])
    expect(sources[0].label).toBe('Batch #B3 · 8 samples · m')
    expect(sources[1].label).toBe('Run #1 · s1.h5ad · m')
  })

  it('reads the source and shows the sample checklist for None (GPU)', () => {
    expect(sourceId('batch:3', 'batch')).toBe(3)
    expect(sourceId('batch:3', 'run')).toBeNull()
    expect(sourceId('', 'run')).toBeNull()
    expect(showsSampleChecklist('classifier-fit', '')).toBe(true)
    expect(showsSampleChecklist('classifier-fit', 'batch:3')).toBe(false)
    expect(showsSampleChecklist('fine-tune', '')).toBe(true)
    expect(showsSampleChecklist('als-finetune', '')).toBe(false)
  })
})

describe('training store decoders (T15)', () => {
  afterEach(() => {
    stopTrainingPolling()
    vi.restoreAllMocks()
  })

  const answers = (jobs: unknown, datasets: unknown, classifiers: unknown) =>
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const path = String(input)
      const body = path.endsWith('/training') ? jobs : path.endsWith('/datasets') ? datasets : classifiers
      return new Response(JSON.stringify(body), { status: 200 })
    })

  it('fills the 3 lists from named envelopes and from bare arrays', async () => {
    answers({ jobs: [{ id: 1, state: 'done' }] }, { datasets: [] }, { classifiers: [{ id: 'c1' }] })
    await refreshTraining()
    expect(trainingState.error).toBe('')
    expect([trainingState.jobs.length, trainingState.datasets.length, trainingState.classifiers.length]).toEqual([1, 0, 1])
    vi.restoreAllMocks()
    answers([], [{ id: 'd1' }], [])
    await refreshTraining()
    expect([trainingState.jobs.length, trainingState.datasets.length, trainingState.classifiers.length]).toEqual([0, 1, 0])
  })

  it('shows an error for an answer with no list', async () => {
    answers({ rows: [] }, { datasets: [] }, { classifiers: [] })
    await refreshTraining()
    expect(trainingState.error).toContain('no list "jobs"')
  })
})
