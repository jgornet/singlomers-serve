import { describe, expect, it } from 'vitest'
import {
  buildPreemptionChart,
  canDeleteJob,
  compatibleClassifiers,
  defaultBudgetSeconds,
  is1BBaseModel,
} from '../lib/training.svelte'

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
