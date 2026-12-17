import { formatClampToken } from './clamps'
import type { BatchEmbeddingView, BatchGeneRow, BatchViewBase, SimulationClamp } from './types'

// A CSV text as rows of fields (RFC 4180): a quoted field can hold a comma, a doubled quote and a line break.
export function parseCsv(text: string): string[][] {
  const rows: string[][] = []
  let row: string[] = []
  let field = ''
  let quoted = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (quoted && ch === '"' && text[i + 1] === '"') field += text[i++] // a doubled quote in a quoted field
    else if (ch === '"') quoted = !quoted
    else if (quoted || (ch !== ',' && ch !== '\n' && ch !== '\r')) field += ch
    else {
      row.push(field)
      field = ''
      if (ch === ',') continue
      if (ch === '\r' && text[i + 1] === '\n') i++
      rows.push(row)
      row = []
    }
  }
  if (field || row.length) rows.push([...row, field])
  return rows
}

const num = (text: string | undefined): number | null => (text === undefined || text === '' ? null : Number(text))

// The leaderboard of 1 step from table.csv?step=k. Its columns are gene_id, symbol, samples_present, median_r_model,
// iqr_r_model, median_r_baseline, median_gain and r_model:<run_id>. The CSV has no per-sample baseline r.
export function leaderboardFromCsv(text: string, runIds: number[]): BatchGeneRow[] {
  const [header, ...body] = parseCsv(text)
  if (!header || !header.includes('gene_id')) throw new Error('The gene table has no gene_id column')
  const col = (name: string) => header.indexOf(name)
  const perRun = runIds.map((id) => col(`r_model:${id}`))
  return body
    .filter((f) => f.length === header.length)
    .map((f) => ({
      id: f[col('gene_id')], symbol: f[col('symbol')] || null, samples_present: Number(f[col('samples_present')]),
      median_model_r: num(f[col('median_r_model')]), iqr_model_r: num(f[col('iqr_r_model')]),
      median_baseline_r: num(f[col('median_r_baseline')]), median_gain: num(f[col('median_gain')]),
      per_sample_model_r: perRun.map((i) => (i < 0 ? null : num(f[i]))), per_sample_baseline_r: [],
    }))
}

// Rows sorted by a number. A missing or NaN value is last in each order, as in sortGenes of simulation.ts.
export function sortBy<T>(rows: readonly T[], value: (row: T) => number | null | undefined, descending: boolean): T[] {
  const key = (row: T) => {
    const v = value(row)
    return v == null || !Number.isFinite(v) ? null : v
  }
  return [...rows].sort((a, b) => {
    const left = key(a)
    const right = key(b)
    if (left === null || right === null) return left === right ? 0 : left === null ? 1 : -1
    return descending ? right - left : left - right
  })
}

// The clamps of a simulation batch as chips: 1 chip for each gene and value, with the count of runs that have it.
// Each member run has the canonical clamps of its own panel (open question 29), so the IDs can differ.
export function cohortClamps(entries: { run_id: number; clamps: SimulationClamp[] }[]): { label: string; runs: number }[] {
  const runs = new Map<string, number>()
  for (const entry of entries) {
    for (const clamp of entry.clamps) {
      const label = `${clamp.symbol ?? clamp.id}: ${formatClampToken(clamp.token)}`
      runs.set(label, (runs.get(label) ?? 0) + 1)
    }
  }
  return [...runs].map(([label, count]) => ({ label, runs: count }))
}

// The rows of the Cluster x Sample table: the cells of each sample, the total, the samples with cells, and the
// normalized mixing entropy Mix H (0 for 1 slide, 1 for an equal mix of the M slides).
export function clusterRows(view: Pick<BatchEmbeddingView, 'cluster_by_sample' | 'mixing_entropy' | 'columns'>) {
  const labels = view.columns.find((c) => c.name === 'cluster')?.categories ?? []
  return view.cluster_by_sample.map((counts, k) => ({
    label: labels[k] ?? String(k),
    counts,
    total: counts.reduce((a, b) => a + b, 0),
    samples: counts.filter((n) => n > 0).length,
    entropy: view.mixing_entropy[k] ?? 0,
  }))
}

// The CSV of a lasso selection. run_id, sample_id and sample_name tell apart 1 barcode on 2 slides (open question 19).
export function selectionCsv(
  view: Pick<BatchViewBase, 'samples'>,
  sampleCodes: Uint16Array,
  selection: number[],
  extra: { name: string; value: (cell: number) => string },
): string {
  const quote = (text: string) => (/[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text)
  const lines = [`run_id,sample_id,sample_name,cell_index,${extra.name}`]
  for (const cell of selection) {
    const s = view.samples[sampleCodes[cell]]
    if (s) lines.push([s.run_id, quote(s.sample_id), quote(s.sample_name), cell - s.offset, quote(extra.value(cell))].join(','))
  }
  return lines.join('\n') + '\n'
}

export function downloadText(filename: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv' }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}
