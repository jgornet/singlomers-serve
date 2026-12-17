import { describe, expect, it } from 'vitest'
import { sequential, uploadKind } from '../lib/api'
import { quickSelect, selectionSummary } from '../lib/checks'
import type { Sample, ScaleState } from '../lib/types'

function sample(id: string, extra: Partial<Sample> = {}, scale: ScaleState = 'log1p_cp10k'): Sample {
  return {
    id, name: `${id}.h5ad`, source: 'h5ad', conversion: null, bytes: 1, cells: 10, genes: 5,
    created_at: '2026-12-17T00:00:00Z', runs: 0,
    summary: { cells: 10, genes: 5, nnz: 20, coordinates: ['spatial'], obs: [], var: [{ name: 'index', first: [] }],
      gene_key: 'index', preview: [], checks: [], detected_scale: scale, raw_layers: [] },
    ...extra,
  }
}

describe('Samples upload queue and batch bar (T15)', () => {
  it('uploads 1 file at a time and goes on past a failed file', async () => {
    let running = 0
    let peak = 0
    const settled: string[] = []
    const result = await sequential(
      ['a.h5ad', 'bad.h5ad', 'c.h5ad'],
      async (name) => {
        peak = Math.max(peak, ++running)
        await new Promise((resolve) => setTimeout(resolve, 1))
        running--
        if (name === 'bad.h5ad') throw new Error('400 The file is not an h5ad file')
        return name
      },
      (index, outcome) => settled.push(`${index}:${outcome.ok ? outcome.value : outcome.error}`),
    )
    expect(peak).toBe(1)
    expect(settled).toEqual(['0:a.h5ad', '1:400 The file is not an h5ad file', '2:c.h5ad'])
    expect(result).toEqual({ done: 2, failed: 1 })
  })

  it('refuses a file of another type or above 4 GiB before the upload', () => {
    expect(uploadKind('a.h5ad', 10)).toEqual({ type: 'application/x-hdf5', archive: false })
    expect(uploadKind('xenium.tar.gz', 10)).toEqual({ type: 'application/gzip', archive: true })
    expect('error' in uploadKind('notes.txt', 10)).toBe(true)
    expect('error' in uploadKind('big.h5ad', 4 * 2 ** 30 + 1)).toBe(true)
  })

  it('quick-selects and counts the checked samples for the batch bar', () => {
    const raw = sample('raw', {}, 'raw_counts')
    const ready = sample('ready')
    const child = sample('child', { source: 'preprocessed', parent_sample_id: 'raw' })
    const all = [raw, ready, child]
    expect(quickSelect('ready', all)).toEqual(['ready', 'child'])
    expect(quickSelect('needs-qc', all)).toEqual(['raw'])
    expect(selectionSummary(['raw', 'child', 'ready'], all)).toEqual({
      count: 3, cells: 30, ready: 2, needsQc: 1, rawTargets: 2, orphans: 0,
    })
  })
})
