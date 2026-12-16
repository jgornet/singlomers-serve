import type { Sample, SampleCheck } from './types'
import { CP10K_SCALES } from './types'

// The checks of a sample, with the code of a row of before the sanity checks in `code`.
export function checksOf(sample: Sample): SampleCheck[] {
  return (sample.summary.checks ?? []).map((c) => ({ ...c, code: c.code ?? c.check ?? 'check' }))
}

export function hasErrors(sample: Sample): boolean {
  return checksOf(sample).some((c) => c.level === 'error')
}

// A raw sample that cannot start a run until Preprocess & QC: its scale is not CP10K log1p (open question 42).
// A row of before the sanity checks has no scale; its old normalization warning marks it.
export function needsPreprocess(sample: Sample): boolean {
  if (sample.source === 'preprocessed') return false
  const scale = sample.summary.detected_scale
  if (scale) return !CP10K_SCALES.includes(scale)
  return checksOf(sample).some((c) => c.action === 'normalize')
}

// The sample that Preprocess & QC reads: a raw sample, or the parent of a derived sample.
export function preprocessSource(sample: Sample, samples: Sample[]): Sample | null {
  if (sample.source !== 'preprocessed') return sample
  return samples.find((s) => s.id === sample.parent_sample_id) ?? null
}

export function levelClass(level: SampleCheck['level']): string {
  if (level === 'error') return 'text-red-700'
  if (level === 'warning') return 'text-amber-700'
  return 'text-slate-600'
}
