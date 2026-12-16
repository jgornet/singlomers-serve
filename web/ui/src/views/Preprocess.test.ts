import { describe, expect, it } from 'vitest'
import { checksOf, hasErrors, levelClass, needsPreprocess, preprocessSource } from '../lib/checks'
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
