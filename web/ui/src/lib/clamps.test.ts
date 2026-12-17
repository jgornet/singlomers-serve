import { describe, expect, it } from 'vitest'
import { buildClampSpec, formatClampToken, parseClampSpec, parseSimulationSteps } from './clamps'

describe('clamps helpers', () => {
  it('validates simulation step counts', () => {
    expect(parseSimulationSteps('')).toBeUndefined()
    expect(parseSimulationSteps('1')).toBe(1)
    expect(parseSimulationSteps('30')).toBe(30)
    expect(parseSimulationSteps('100')).toBe(100)
    expect(() => parseSimulationSteps('0')).toThrow(/1 to 100/)
    expect(() => parseSimulationSteps('-3')).toThrow(/1 to 100/)
    expect(() => parseSimulationSteps('101')).toThrow(/1 to 100/)
    expect(() => parseSimulationSteps('2.5')).toThrow(/1 to 100/)
  })

  it('builds and parses clamp specs round-trip', () => {
    const spec = buildClampSpec([
      { id: 1, gene: 'ENSG00000137752', mode: 'knockdown', customValue: '' },
      { id: 2, gene: 'ENSG00000125538', mode: 'overexpress', customValue: '' },
      { id: 3, gene: 'ENSG00000000001', mode: 'custom', customValue: '2.5' },
      { id: 4, gene: '   ', mode: 'knockdown', customValue: '' },
    ])
    expect(spec).toBe('ENSG00000137752:NKD+ENSG00000125538:1e4+ENSG00000000001:2.5')

    const parsed = parseClampSpec(spec!)
    expect(parsed).toEqual([
      { id: 1, gene: 'ENSG00000137752', mode: 'knockdown', customValue: '' },
      { id: 2, gene: 'ENSG00000125538', mode: 'overexpress', customValue: '' },
      { id: 3, gene: 'ENSG00000000001', mode: 'custom', customValue: '2.5' },
    ])
  })

  it('rejects duplicate, malformed, or missing-value clamps', () => {
    expect(buildClampSpec([])).toBeUndefined()
    expect(() =>
      buildClampSpec([
        { id: 1, gene: 'CASP1', mode: 'knockdown', customValue: '' },
        { id: 2, gene: 'CASP1', mode: 'overexpress', customValue: '' },
      ]),
    ).toThrow(/more than once/)
    expect(() => buildClampSpec([{ id: 1, gene: 'CASP1:NKD', mode: 'knockdown', customValue: '' }])).toThrow(
      /cannot contain/,
    )
    expect(() => buildClampSpec([{ id: 1, gene: 'CASP1', mode: 'custom', customValue: '' }])).toThrow(/Enter a log1p/)
    expect(() => buildClampSpec([{ id: 1, gene: 'CASP1', mode: 'custom', customValue: 'abc' }])).toThrow(/finite number/)
  })

  it('formats clamp tokens nicely', () => {
    expect(formatClampToken('NKD')).toBe('NKD (−9.21)')
    expect(formatClampToken('1e4')).toBe('1e4 (+9.21)')
    expect(formatClampToken('2.5')).toBe('2.5')
  })
})
