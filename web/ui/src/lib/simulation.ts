// The difference of 2 columns, scaled so that 0 is at 0.5 of a diverging colour scale.
export function difference(simulated: Float32Array, measured: Float32Array): { values: Float32Array; limit: number } {
  const values = new Float32Array(measured.length)
  let limit = 0
  for (let i = 0; i < values.length; i++) {
    values[i] = simulated[i] - measured[i]
    if (Math.abs(values[i]) > limit) limit = Math.abs(values[i])
  }
  if (limit === 0) limit = 1
  for (let i = 0; i < values.length; i++) values[i] = 0.5 + values[i] / (2 * limit)
  return { values, limit }
}

// A column scaled into [0, 1] with a given upper limit. The 2 maps of a gene use 1 limit, so 1 colour is 1 value.
export function unit(values: Float32Array, limit: number): Float32Array {
  const out = new Float32Array(values.length)
  const top = limit > 0 ? limit : 1
  for (let i = 0; i < out.length; i++) out[i] = Math.min(1, Math.max(0, values[i] / top))
  return out
}

// The counts of the cells in bins of the measured value (x) and the simulated value (y).
export function histogram2d(x: Float32Array, y: Float32Array, limit: number, bins = 64): Uint32Array {
  const counts = new Uint32Array(bins * bins)
  const top = limit > 0 ? limit : 1
  for (let i = 0; i < x.length; i++) {
    const column = Math.min(bins - 1, Math.max(0, Math.floor((x[i] / top) * bins)))
    const row = Math.min(bins - 1, Math.max(0, Math.floor((y[i] / top) * bins)))
    counts[row * bins + column]++
  }
  return counts
}

export type GeneRow = {
  id: string
  symbol: string | null
  model: number | null
  baseline: number | null
  mean: number | null
}

// Sort the table of the genes by a score. A gene with no score is last in each order.
export function sortGenes(rows: GeneRow[], key: 'model' | 'baseline' | 'gain', descending: boolean): GeneRow[] {
  const score = (row: GeneRow) =>
    key === 'gain' ? (row.model === null || row.baseline === null ? null : row.model - row.baseline) : row[key]
  return [...rows].sort((a, b) => {
    const left = score(a)
    const right = score(b)
    if (left === null || right === null) return left === right ? 0 : left === null ? 1 : -1
    return descending ? right - left : left - right
  })
}
