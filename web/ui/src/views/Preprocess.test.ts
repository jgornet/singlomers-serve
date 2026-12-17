import { describe, expect, it } from 'vitest'
import { sequential } from '../lib/api'
import {
  autoLayer,
  batchPreprocessBody,
  checksOf,
  hasErrors,
  levelClass,
  needsPreprocess,
  preprocessSource,
  preprocessTargets,
  replaceSelection,
} from '../lib/checks'
import type { Sample, SampleCheck, ScaleState } from '../lib/types'

function sample(id: string, extra: Partial<Sample> = {}, scale?: ScaleState, checks: SampleCheck[] = []): Sample {
  return {
    id,
    name: `${id}.h5ad`,
    source: 'h5ad',
    conversion: null,
    bytes: 1,
    cells: 10,
    genes: 5,
    created_at: '2026-12-16T00:00:00Z',
    runs: 0,
    summary: {
      cells: 10,
      genes: 5,
      nnz: 20,
      coordinates: ['spatial'],
      obs: [],
      var: [{ name: 'index', first: ['ENSG1'] }],
      gene_key: 'index',
      preview: [],
      checks,
      detected_scale: scale,
      raw_layers: [],
    },
    ...extra,
  }
}

describe('Preprocess & QC helpers (T24)', () => {
  it('marks a raw sample whose scale is not CP10K log1p', () => {
    expect(needsPreprocess(sample('raw', {}, 'raw_counts'))).toBe(true)
    expect(needsPreprocess(sample('cpm', {}, 'cpm_log1p'))).toBe(true)
    expect(needsPreprocess(sample('cp10k', {}, 'log1p_cp10k'))).toBe(false)
    expect(needsPreprocess(sample('subset', {}, 'log1p_cp10k_subset'))).toBe(false)
    expect(needsPreprocess(sample('derived', { source: 'preprocessed' }, 'raw_counts'))).toBe(false)
  })

  it('reads a row of before the sanity checks', () => {
    const old = sample('old', {}, undefined, [
      { code: undefined as unknown as string, check: 'normalization', level: 'warning', message: 'raw', action: 'normalize' },
    ])
    expect(needsPreprocess(old)).toBe(true)
    expect(checksOf(old)[0].code).toBe('normalization')
    expect(needsPreprocess(sample('old-clean', {}, undefined, []))).toBe(false)
  })

  it('opens the dialog on the raw parent of a derived sample', () => {
    const parent = sample('parent', {}, 'raw_counts')
    const child = sample('child', { source: 'preprocessed', parent_sample_id: 'parent' }, 'log1p_cp10k')
    const orphan = sample('orphan', { source: 'preprocessed', parent_sample_id: null }, 'log1p_cp10k')
    expect(preprocessSource(child, [parent, child])?.id).toBe('parent')
    expect(preprocessSource(parent, [parent])?.id).toBe('parent')
    expect(preprocessSource(orphan, [orphan])).toBeNull()
  })

  it('finds errors and gives a class for each level', () => {
    const bad = sample('bad', {}, 'log1p_cp10k', [{ code: 'expression_finite', level: 'error', message: 'NaN' }])
    expect(hasErrors(bad)).toBe(true)
    expect(hasErrors(sample('ok', {}, 'log1p_cp10k'))).toBe(false)
    expect(levelClass('error')).toContain('red')
    expect(levelClass('warning')).toContain('amber')
    expect(levelClass('info')).toContain('slate')
  })
})

describe('batch Preprocess & QC (T16)', () => {
  const raw1 = sample('raw1', {}, 'raw_counts')
  const raw2 = sample('raw2', {
    summary: { ...sample('x', {}, 'log1p_cp10k').summary, coordinates: ['X_umap', 'spatial'], raw_layers: ['counts'] },
  })
  const child = sample('child', { source: 'preprocessed', parent_sample_id: 'raw1' }, 'log1p_cp10k')
  const orphan = sample('orphan', { source: 'preprocessed', parent_sample_id: 'gone' }, 'log1p_cp10k')
  const all = [raw1, raw2, child, orphan]

  it('maps 1-hop samples to deduplicated raw parents and skips orphans', () => {
    const { targets, orphans } = preprocessTargets([child, raw1, raw2, orphan], all)
    expect(targets.map((s) => s.id)).toEqual(['raw1', 'raw2'])
    expect(orphans.map((s) => s.id)).toEqual(['orphan'])
  })

  it('chooses the expression source and the input keys of each sample', () => {
    expect(autoLayer(raw1)).toBeNull()
    expect(autoLayer(raw2)).toBe('counts')
    expect(autoLayer(sample('log', {}, 'log1p_cp10k'))).toBeNull()
    const shared = {
      name: '', preset: 'visium', qc: { layer: null, min_counts: 500, min_genes: 200, max_mt_fraction: 0.2, metrics_source: 'auto' },
      normalization: { coord_scale_pitch: null }, coordinates_key: 'X_umap', gene_key: 'symbol', sample_key: 'donor',
      target_model: null, dry_run: true,
    }
    const body = batchPreprocessBody(shared, raw2, 'raw2 (visium)', 'auto')
    expect(body.qc).toMatchObject({ layer: 'counts', min_counts: 500 })
    expect(body).toMatchObject({ name: 'raw2 (visium)', coordinates_key: 'spatial', gene_key: 'index', sample_key: null })
    expect(batchPreprocessBody(shared, raw2, 'n', 'X').qc.min_counts).toBe(0) // log1p X with no layer of counts
  })

  it('goes on past a failed sample and creates it on retry', async () => {
    let failOnce = true
    const created: string[] = []
    const task = async (id: string) => {
      if (id === 'raw2' && failOnce) {
        failOnce = false
        throw new Error('422 No cell passes QC')
      }
      created.push(id)
      return `${id}-derived`
    }
    const failed: number[] = []
    expect(await sequential(['raw1', 'raw2', 'raw3'], task, (i, o) => !o.ok && failed.push(i))).toEqual({ done: 2, failed: 1 })
    expect(failed).toEqual([1])
    await task('raw2')
    expect(created).toEqual(['raw1', 'raw3', 'raw2'])
  })

  it('replaces the raw selection with the derived samples', () => {
    expect(replaceSelection(['child', 'raw2', 'other'], all, { raw1: 'new1', raw2: 'new2' })).toEqual(['new1', 'new2', 'other'])
  })
})
