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

// The raw samples that batch Preprocess & QC reads, in the order of the selection (open question 16).
// A 1-hop derived sample maps to its raw parent. 2 children of 1 parent give 1 target.
// A derived sample whose raw parent was deleted is an orphan. The dialog skips it with a note.
export function preprocessTargets(selected: Sample[], samples: Sample[]): { targets: Sample[]; orphans: Sample[] } {
  const targets: Sample[] = []
  const orphans: Sample[] = []
  const seen = new Set<string>()
  for (const sample of selected) {
    const source = preprocessSource(sample, samples)
    if (!source) {
      orphans.push(sample)
    } else if (!seen.has(source.id)) {
      seen.add(source.id)
      targets.push(source)
    }
  }
  return { targets, orphans }
}

// The "auto" expression source of 1 sample: X for raw counts, else the first layer of counts, else X.
// null is X, as the `layer` field of the QC body has it.
export function autoLayer(sample: Sample): string | null {
  if (sample.summary.detected_scale === 'raw_counts') return null
  return sample.summary.raw_layers?.[0] ?? null
}

// The body of POST /api/samples/{id}/preprocess, as PreprocessModal.svelte sends it.
export interface PreprocessBody {
  name: string
  preset: string
  qc: { layer: string | null; min_counts: number; min_genes: number; max_mt_fraction: number | null; metrics_source: string }
  normalization: { coord_scale_pitch: number | null }
  coordinates_key: string
  gene_key: string | null
  sample_key: string | null
  target_model: string | null
  dry_run: boolean
}

// The body for 1 target of batch Preprocess & QC. The shared settings come from the dialog. The expression
// source, the input keys and the count threshold come from the sample (Design, Multi-file upload and batch
// Preprocess & QC on the Samples page). With CP10K log1p in X and no layer of counts, no count threshold applies.
export function batchPreprocessBody(shared: PreprocessBody, sample: Sample, name: string, source: 'auto' | 'X'): PreprocessBody {
  const layer = source === 'auto' ? autoLayer(sample) : null
  const xIsLog = CP10K_SCALES.includes(sample.summary.detected_scale ?? 'raw_counts')
  const coordinates = sample.summary.coordinates
  return {
    ...shared,
    name,
    qc: { ...shared.qc, layer, min_counts: xIsLog && layer === null ? 0 : shared.qc.min_counts },
    coordinates_key: coordinates.includes('spatial') ? 'spatial' : (coordinates[0] ?? 'spatial'),
    gene_key: sample.summary.gene_key ?? null,
    sample_key: null,
  }
}

export type QuickSelect = 'ready' | 'needs-qc'

// The IDs that a quick-select pill of the Samples table checks. Clear sets the list to [].
export function quickSelect(kind: QuickSelect, samples: Sample[]): string[] {
  if (kind === 'ready') return samples.filter((s) => !hasErrors(s) && !needsPreprocess(s)).map((s) => s.id)
  return samples.filter((s) => needsPreprocess(s)).map((s) => s.id)
}

// The numbers of the batch bar: the checked samples, their cells, and the raw targets of Preprocess & QC.
export function selectionSummary(checkedIds: string[], samples: Sample[]) {
  const checked = samples.filter((s) => checkedIds.includes(s.id))
  const { targets, orphans } = preprocessTargets(checked, samples)
  return {
    count: checked.length,
    cells: checked.reduce((sum, s) => sum + s.cells, 0),
    ready: checked.filter((s) => !hasErrors(s) && !needsPreprocess(s)).length,
    needsQc: checked.filter((s) => needsPreprocess(s)).length,
    rawTargets: targets.length,
    orphans: orphans.length,
  }
}

// The selection after batch Preprocess & QC. A checked sample whose raw source has a new derived sample gives
// its place to that derived sample. `replaced` maps the ID of a raw sample to the ID of its new derived sample.
// The order of the selection stays, and a derived sample appears 1 time.
export function replaceSelection(checkedIds: string[], samples: Sample[], replaced: Record<string, string>): string[] {
  const out: string[] = []
  for (const id of checkedIds) {
    const sample = samples.find((s) => s.id === id)
    const source = sample ? preprocessSource(sample, samples) : null
    const next = source && replaced[source.id] ? replaced[source.id] : id
    if (!out.includes(next)) out.push(next)
  }
  return out
}

export function levelClass(level: SampleCheck['level']): string {
  if (level === 'error') return 'text-red-700'
  if (level === 'warning') return 'text-amber-700'
  return 'text-slate-600'
}
