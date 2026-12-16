import { getJson, send } from './api'
import type {
  ClassifierInfo,
  DatasetInfo,
  TrainingHistoryPoint,
  TrainingJob,
  TrainingRecipe,
  TrainingRequest,
} from './types'

export const TRAINING_END_STATES: readonly string[] = ['done', 'failed', 'cancelled']

export const trainingState = $state({
  jobs: [] as TrainingJob[],
  datasets: [] as DatasetInfo[],
  classifiers: [] as ClassifierInfo[],
  error: '',
})

let timer: ReturnType<typeof setTimeout> | null = null

export function stopTrainingPolling(): void {
  if (timer) {
    clearTimeout(timer)
    timer = null
  }
}

export function defaultBudgetSeconds(recipe: TrainingRecipe): number {
  if (recipe === 'als-finetune' || recipe === 'als-pretrain') return 28800
  if (recipe === 'classifier-fit') return 3600
  return 14400
}

export function is1BBaseModel(model: string): boolean {
  return model.toLowerCase().includes('1b')
}

export function compatibleClassifiers(
  list: ClassifierInfo[],
  modelHiddenSize: number | null,
): ClassifierInfo[] {
  if (!modelHiddenSize) return list
  return list.filter((c) => c.hidden_size == null || c.hidden_size === modelHiddenSize)
}

export function canDeleteJob(job: {
  state: string
  deployed_model: string | null
  active_classifier?: boolean
}): boolean {
  const ended = TRAINING_END_STATES.includes(job.state)
  return ended && !job.deployed_model && !job.active_classifier
}

export interface ChartGeometry {
  lossPath: string
  spearmanPath: string
  preemptionXs: number[]
  minLoss: number
  maxLoss: number
  maxEpoch: number
}

export function buildPreemptionChart(
  history: TrainingHistoryPoint[],
  width = 520,
  height = 170,
  pad = 24,
): ChartGeometry {
  if (!history.length) {
    return { lossPath: '', spearmanPath: '', preemptionXs: [], minLoss: 0, maxLoss: 1, maxEpoch: 1 }
  }
  const maxEpoch = Math.max(1, ...history.map((p) => p.epoch))
  const losses = history
    .map((p) => p.val_loss ?? p.train_loss)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  const minLoss = losses.length ? Math.min(...losses) : 0
  const maxLoss = losses.length ? Math.max(...losses, minLoss + 1e-3) : 1
  const xFor = (epoch: number) =>
    history.length === 1 ? width / 2 : pad + ((epoch - history[0].epoch) / Math.max(1, maxEpoch - history[0].epoch)) * (width - 2 * pad)
  const yLoss = (v: number) => height - pad - ((v - minLoss) / Math.max(1e-6, maxLoss - minLoss)) * (height - 2 * pad)
  const ySp = (v: number) => height - pad - Math.max(0, Math.min(1, v)) * (height - 2 * pad)

  const lossPts: string[] = []
  const spPts: string[] = []
  const preemptionXs: number[] = []
  for (const pt of history) {
    const x = xFor(pt.epoch)
    const lv = pt.val_loss ?? pt.train_loss
    if (typeof lv === 'number' && Number.isFinite(lv)) {
      lossPts.push(`${lossPts.length ? 'L' : 'M'}${x.toFixed(1)},${yLoss(lv).toFixed(1)}`)
    }
    if (typeof pt.val_spearman === 'number' && Number.isFinite(pt.val_spearman)) {
      spPts.push(`${spPts.length ? 'L' : 'M'}${x.toFixed(1)},${ySp(pt.val_spearman).toFixed(1)}`)
    }
    if (pt.preempted) {
      preemptionXs.push(Number(x.toFixed(1)))
    }
  }
  return {
    lossPath: lossPts.join(' '),
    spearmanPath: spPts.join(' '),
    preemptionXs,
    minLoss,
    maxLoss,
    maxEpoch,
  }
}

export async function refreshTraining(): Promise<void> {
  stopTrainingPolling()
  try {
    const [jobsResp, dsResp, clfResp] = await Promise.all([
      getJson<{ jobs: TrainingJob[] }>('/training'),
      getJson<{ datasets: DatasetInfo[] }>('/datasets'),
      getJson<{ classifiers: ClassifierInfo[] }>('/classifiers'),
    ])
    trainingState.jobs = jobsResp.jobs ?? []
    trainingState.datasets = dsResp.datasets ?? []
    trainingState.classifiers = clfResp.classifiers ?? []
    trainingState.error = ''
  } catch (cause) {
    trainingState.error = cause instanceof Error ? cause.message : String(cause)
  }
  if (trainingState.error || trainingState.jobs.some((j) => !TRAINING_END_STATES.includes(j.state))) {
    timer = setTimeout(() => {
      void refreshTraining()
    }, 3000)
  }
}

export async function startTrainingJob(req: TrainingRequest): Promise<TrainingJob> {
  const job = await send<TrainingJob>('POST', '/training', req)
  trainingState.jobs = [job, ...trainingState.jobs.filter((j) => j.id !== job.id)]
  void refreshTraining()
  return job
}

export async function cancelTrainingJob(jobId: string): Promise<TrainingJob> {
  const job = await send<TrainingJob>('POST', `/training/${encodeURIComponent(jobId)}/cancel`)
  trainingState.jobs = trainingState.jobs.map((j) => (j.id === jobId ? job : j))
  return job
}

export async function deployTrainingJob(jobId: string, alias?: string): Promise<TrainingJob> {
  const job = await send<TrainingJob>('POST', `/training/${encodeURIComponent(jobId)}/deploy`, alias ? { alias } : {})
  trainingState.jobs = trainingState.jobs.map((j) => (j.id === jobId ? job : j))
  return job
}

export async function undeployTrainingJob(jobId: string): Promise<TrainingJob> {
  const job = await send<TrainingJob>('DELETE', `/training/${encodeURIComponent(jobId)}/deploy`)
  trainingState.jobs = trainingState.jobs.map((j) => (j.id === jobId ? job : j))
  return job
}

export async function deleteTrainingJob(jobId: string): Promise<void> {
  await send('DELETE', `/training/${encodeURIComponent(jobId)}`)
  trainingState.jobs = trainingState.jobs.filter((j) => j.id !== jobId)
}
