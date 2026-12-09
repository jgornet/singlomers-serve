import { describe, expect, it } from 'vitest'
import { difference, histogram2d, sortGenes, unit, type GeneRow } from './simulation'

describe('simulation math and diverging scale (T12)', () => {
  it('centres difference at 0.5 and scales symmetrically to [0, 1]', () => {
    const { values, limit } = difference(new Float32Array([2, 1, 0]), new Float32Array([0, 1, 2]))
    expect(limit).toBe(2)
    expect(values[0]).toBeCloseTo(1.0, 5)
    expect(values[1]).toBeCloseTo(0.5, 5)
    expect(values[2]).toBeCloseTo(0.0, 5)

    const zero = difference(new Float32Array([1, 1]), new Float32Array([1, 1]))
    expect(zero.limit).toBe(1)
    expect(Array.from(zero.values)).toEqual([0.5, 0.5])
  })

  it('scales expression into [0, 1] and bins a 2D histogram', () => {
    expect(Array.from(unit(new Float32Array([-1, 0, 2.5, 5, 8]), 5))).toEqual([0, 0, 0.5, 1, 1])
    const hist = histogram2d(new Float32Array([0, 3.9]), new Float32Array([0, 3.9]), 4, 4)
    expect(hist[0]).toBe(1)
    expect(hist[3 * 4 + 3]).toBe(1)
    expect(hist.reduce((a, b) => a + b, 0)).toBe(2)
  })

  it('sorts genes with null scores always last', () => {
    const rows: GeneRow[] = [
      { id: 'G1', symbol: 'A', model: null, baseline: 0.2, mean: 1 },
      { id: 'G2', symbol: 'B', model: 0.4, baseline: 0.5, mean: 2 },
      { id: 'G3', symbol: 'C', model: 0.8, baseline: 0.3, mean: 3 },
    ]
    expect(sortGenes(rows, 'model', true).map((r) => r.id)).toEqual(['G3', 'G2', 'G1'])
    expect(sortGenes(rows, 'model', false).map((r) => r.id)).toEqual(['G2', 'G3', 'G1'])
    expect(sortGenes(rows, 'gain', true).map((r) => r.id)).toEqual(['G3', 'G2', 'G1'])
  })
})
