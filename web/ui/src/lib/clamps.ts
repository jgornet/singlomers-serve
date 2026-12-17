export type ClampMode = 'knockdown' | 'overexpress' | 'custom'

export interface ClampRow {
  id: number
  gene: string
  mode: ClampMode
  customValue: string
}

export const MAX_SIMULATION_STEPS = 100
export const KNOCKDOWN_VALUE = -Math.log1p(1e4)
export const OVEREXPRESS_VALUE = Math.log1p(1e4)

const KNOCKDOWN_TOKENS = new Set(['NKD', 'KD', 'KNOCKDOWN'])
const OVEREXPRESS_TOKENS = new Set(['1E4', 'OE', 'OVEREXPRESS'])

export function parseSimulationSteps(text: string | number | null | undefined): number | undefined {
  const trimmed = String(text ?? '').trim()
  if (!trimmed) return undefined
  const n = Number(trimmed)
  if (!Number.isInteger(n) || n < 1 || n > MAX_SIMULATION_STEPS) {
    throw new Error(`Expected whole number of steps from 1 to ${MAX_SIMULATION_STEPS}, got "${trimmed}"`)
  }
  return n
}

export function parseClampSpec(spec: string, startId = 1): ClampRow[] {
  const trimmed = spec.trim()
  if (!trimmed) return []
  return trimmed
    .split('+')
    .map((term) => term.trim())
    .filter(Boolean)
    .map((term, idx) => {
      const sep = term.indexOf(':')
      const gene = sep >= 0 ? term.slice(0, sep).trim() : term
      const raw = sep >= 0 ? term.slice(sep + 1).trim() : 'NKD'
      const upper = raw.toUpperCase()
      if (KNOCKDOWN_TOKENS.has(upper)) {
        return { id: startId + idx, gene, mode: 'knockdown' as const, customValue: '' }
      }
      if (OVEREXPRESS_TOKENS.has(upper)) {
        return { id: startId + idx, gene, mode: 'overexpress' as const, customValue: '' }
      }
      return { id: startId + idx, gene, mode: 'custom' as const, customValue: raw }
    })
}

export function buildClampSpec(rows: ClampRow[]): string | undefined {
  const terms: string[] = []
  const seen = new Set<string>()
  for (const row of rows) {
    const gene = row.gene.trim()
    if (!gene) continue
    if (/[,+:]/.test(gene)) {
      throw new Error(`Gene "${gene}" cannot contain ',', '+' or ':'`)
    }
    if (seen.has(gene)) {
      throw new Error(`Gene "${gene}" is clamped more than once`)
    }
    seen.add(gene)
    if (row.mode === 'knockdown') {
      terms.push(`${gene}:NKD`)
    } else if (row.mode === 'overexpress') {
      terms.push(`${gene}:1e4`)
    } else {
      const raw = row.customValue.trim()
      if (!raw) throw new Error(`Enter a log1p expression value for "${gene}"`)
      const n = Number(raw)
      if (!Number.isFinite(n)) {
        throw new Error(`Expected finite number for "${gene}", got "${raw}"`)
      }
      terms.push(`${gene}:${String(n).replace('e+', 'e')}`)
    }
  }
  return terms.length > 0 ? terms.join('+') : undefined
}

export function formatClampToken(token: string): string {
  const upper = token.toUpperCase()
  if (KNOCKDOWN_TOKENS.has(upper)) return 'NKD (−9.21)'
  if (OVEREXPRESS_TOKENS.has(upper)) return '1e4 (+9.21)'
  return token
}
