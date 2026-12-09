// 8-colour categorical PALETTE from cedana-bench/cedana-bench-viz/ui/src/components/metric-chart.tsx.
export const PALETTE = ['#182AFB', '#f59e0b', '#10b981', '#ef4444', '#8b5cf6', '#06b6d4', '#ec4899', '#84cc16']
export const SEQUENTIAL = ['#f8fafc', '#cbd5e1', '#64748b', '#3b82f6', '#182AFB']
export const DIVERGING = ['#2166ac', '#92c5de', '#f7f7f7', '#f4a582', '#b2182b']

function hslHex(h: number, s: number, l: number): string {
  const a = s * Math.min(l, 1 - l)
  const ch = (n: number) => {
    const k = (n + h / 30) % 12
    return Math.round(255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1))))
      .toString(16)
      .padStart(2, '0')
  }
  return `#${ch(0)}${ch(8)}${ch(4)}`
}

export function categoryPalette(count: number): string[] {
  return Array.from({ length: count }, (_, i) =>
    i < PALETTE.length ? PALETTE[i] : hslHex((i * 137.508) % 360, 0.65, 0.48),
  )
}
