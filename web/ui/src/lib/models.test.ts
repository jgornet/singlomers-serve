import { describe, expect, it } from 'vitest'
import { defaultRadius } from './models'

describe('defaultRadius', () => {
  it('gives 150 to a VisiumSpot weight and 20 to the others', () => {
    expect(defaultRadius('cifm-visiumspot-v1-100m-data-v1-23m')).toBe(150)
    expect(defaultRadius('cifm-visiumspot-v1-100m-data-v1-23m-finetuned-pnet')).toBe(150)
    expect(defaultRadius('cifm-v1-100m-data-v1-23m')).toBe(20)
    expect(defaultRadius('cifm-v2-1b-data-v2-33m')).toBe(20)
    expect(defaultRadius('')).toBe(20)
  })
})
