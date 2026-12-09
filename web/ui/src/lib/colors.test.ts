import { describe, expect, it } from 'vitest'
import { categoryPalette, DIVERGING, PALETTE, SEQUENTIAL } from './colors'
import { countByCategory, fit } from './maps'

describe('cedana-bench-viz palette and colour scales (T12)', () => {
  it('starts PALETTE with Cedana blue #182AFB and produces hex strings past 8 categories', () => {
    expect(PALETTE).toEqual([
      '#182AFB',
      '#f59e0b',
      '#10b981',
      '#ef4444',
      '#8b5cf6',
      '#06b6d4',
      '#ec4899',
      '#84cc16',
    ])
    const twenty = categoryPalette(20)
    expect(twenty).toHaveLength(20)
    expect(twenty.slice(0, 8)).toEqual(PALETTE)
    for (const hex of [...twenty, ...SEQUENTIAL, ...DIVERGING]) {
      expect(hex).toMatch(/^#[0-9a-f]{6}$/i)
    }
    expect(SEQUENTIAL[SEQUENTIAL.length - 1]).toBe('#182AFB')
  })

  it('fits coordinates with a single scale factor and counts selected cells per category', () => {
    const [nx, ny] = fit(new Float32Array([0, 100]), new Float32Array([0, 50]))
    expect(Math.abs(nx[1] - nx[0])).toBeCloseTo(2 * Math.abs(ny[1] - ny[0]), 4)

    const counts = countByCategory(new Uint16Array([0, 0, 1, 2, 1]), 3, [0, 2, 4])
    expect(Array.from(counts.all)).toEqual([2, 2, 1])
    expect(Array.from(counts.selected)).toEqual([1, 2, 0])
  })
})
