import createScatterplot from 'regl-scatterplot'

// Scale 2 columns into [-1, 1] with 1 factor, so a tissue keeps its shape.
export function fit(x: Float32Array, y: Float32Array): [Float32Array, Float32Array] {
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  for (let i = 0; i < x.length; i++) {
    if (x[i] < minX) minX = x[i]
    if (x[i] > maxX) maxX = x[i]
    if (y[i] < minY) minY = y[i]
    if (y[i] > maxY) maxY = y[i]
  }
  const half = Math.max(maxX - minX, maxY - minY, 1e-9) / 2
  const centreX = (minX + maxX) / 2
  const centreY = (minY + maxY) / 2
  const outX = new Float32Array(x.length)
  const outY = new Float32Array(x.length)
  for (let i = 0; i < x.length; i++) {
    outX[i] = ((x[i] - centreX) / half) * 0.92
    outY[i] = ((y[i] - centreY) / half) * 0.92
  }
  return [outX, outY]
}

export type Colour =
  | { kind: 'category'; codes: Uint16Array; palette: string[] } // 1 colour for each category
  | { kind: 'number'; values: Float32Array; scale: string[] } // values in [0, 1], and a colour scale

export interface PlotController {
  draw(positions: [Float32Array, Float32Array], colour: Colour): Promise<void>
  select(points: number[]): void
  deselect(): void
  png(): string
  destroy(): void
}

function interpolateHex(scale: string[], t: number): string {
  if (scale.length === 0) return '#182AFB'
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0))
  const idx = Math.min(scale.length - 1, Math.floor(clamped * scale.length))
  return scale[idx]
}

function makeFallbackPlot(
  canvas: HTMLCanvasElement,
  onSelect?: (cells: number[]) => void,
): PlotController {
  let lastPos: [Float32Array, Float32Array] | null = null
  let lastColour: Colour | null = null
  let selectedSet = new Set<number>()
  let dragging = false
  let minX = 0
  let maxX = 0
  let minY = 0
  let maxY = 0

  function render() {
    const rect = canvas.getBoundingClientRect()
    const w = Math.max(1, Math.round(rect.width || canvas.width || 400))
    const h = Math.max(1, Math.round(rect.height || canvas.height || 300))
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.fillStyle = '#f8fafc'
    ctx.fillRect(0, 0, w, h)
    if (!lastPos || !lastColour) return
    const [xs, ys] = lastPos
    for (let i = 0; i < xs.length; i++) {
      const px = ((xs[i] + 1) / 2) * w
      const py = ((1 - ys[i]) / 2) * h
      ctx.fillStyle =
        lastColour.kind === 'category'
          ? (lastColour.palette[lastColour.codes[i]] ?? '#64748b')
          : interpolateHex(lastColour.scale, lastColour.values[i])
      ctx.globalAlpha = selectedSet.size === 0 || selectedSet.has(i) ? 0.9 : 0.2
      ctx.fillRect(px - 2, py - 2, 4, 4)
    }
    ctx.globalAlpha = 1
    if (dragging) {
      ctx.strokeStyle = '#0f172a'
      ctx.setLineDash([4, 3])
      ctx.strokeRect(minX, minY, maxX - minX, maxY - minY)
      ctx.setLineDash([])
    }
  }

  const onDown = (e: MouseEvent) => {
    if (!onSelect || !e.shiftKey) return
    const rect = canvas.getBoundingClientRect()
    dragging = true
    minX = maxX = e.clientX - rect.left
    minY = maxY = e.clientY - rect.top
  }
  const onMove = (e: MouseEvent) => {
    if (!dragging) return
    const rect = canvas.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const my = e.clientY - rect.top
    if (mx < minX) minX = mx
    if (mx > maxX) maxX = mx
    if (my < minY) minY = my
    if (my > maxY) maxY = my
    render()
  }
  const onUp = () => {
    if (!dragging) return
    dragging = false
    if (lastPos && onSelect) {
      const [xs, ys] = lastPos
      const w = canvas.width
      const h = canvas.height
      const picked: number[] = []
      for (let i = 0; i < xs.length; i++) {
        const px = ((xs[i] + 1) / 2) * w
        const py = ((1 - ys[i]) / 2) * h
        if (px >= minX && px <= maxX && py >= minY && py <= maxY) picked.push(i)
      }
      selectedSet = new Set(picked)
      onSelect(picked)
    }
    render()
  }

  canvas.addEventListener('mousedown', onDown)
  window.addEventListener('mousemove', onMove)
  window.addEventListener('mouseup', onUp)

  return {
    async draw(positions, colour) {
      lastPos = positions
      lastColour = colour
      render()
    },
    select(points) {
      selectedSet = new Set(points)
      render()
    },
    deselect() {
      selectedSet = new Set()
      render()
    },
    png() {
      return canvas.toDataURL('image/png')
    },
    destroy() {
      canvas.removeEventListener('mousedown', onDown)
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    },
  }
}

export function singleMap(canvas: HTMLCanvasElement, onSelect?: (cells: number[]) => void): PlotController {
  const rect = canvas.getBoundingClientRect()
  const width = Math.max(100, Math.round(rect.width || 400))
  const height = Math.max(100, Math.round(rect.height || 300))
  try {
    const plot = createScatterplot({
      canvas,
      width,
      height,
      pointSize: 4,
      lassoMinDelay: 0,
      lassoMinDist: 2,
      backgroundColor: '#f8fafc',
    })
    if (onSelect) {
      plot.subscribe('select', ({ points }: { points: number[] }) => onSelect(points))
      plot.subscribe('deselect', () => onSelect([]))
    }
    const resize = new ResizeObserver(() => {
      const r = canvas.getBoundingClientRect()
      if (r.width > 0 && r.height > 0) {
        plot.set({ width: Math.round(r.width), height: Math.round(r.height) })
      }
    })
    resize.observe(canvas)
    let pending: Promise<void> = Promise.resolve()
    return {
      draw(positions, colour) {
        pending = pending
          .catch(() => {})
          .then(async () => {
            if (colour.kind === 'category') {
              plot.set({ colorBy: 'valueA', pointColor: colour.palette })
              await plot.draw({ x: positions[0], y: positions[1], valueA: colour.codes })
            } else {
              plot.set({ colorBy: 'valueB', pointColor: colour.scale })
              await plot.draw({ x: positions[0], y: positions[1], valueB: colour.values })
            }
          })
        return pending
      },
      select(points) {
        plot.select(points, { preventEvent: true })
      },
      deselect() {
        plot.deselect({ preventEvent: true })
      },
      png() {
        return canvas.toDataURL('image/png')
      },
      destroy() {
        resize.disconnect()
        plot.destroy()
      },
    }
  } catch {
    return makeFallbackPlot(canvas, onSelect)
  }
}

export function linkedMaps(
  canvases: [HTMLCanvasElement, HTMLCanvasElement],
  onSelect: (cells: number[]) => void,
) {
  const plots: PlotController[] = []
  const handle = (index: number) => (points: number[]) => {
    const other = plots[1 - index]
    if (points.length === 0) other?.deselect()
    else other?.select(points)
    onSelect(points)
  }
  plots.push(singleMap(canvases[0], handle(0)))
  plots.push(singleMap(canvases[1], handle(1)))

  return {
    async draw(positions: [Float32Array, Float32Array][], colour: Colour) {
      await Promise.all(plots.map((plot, index) => plot.draw(positions[index], colour)))
    },
    clearSelection() {
      plots.forEach((plot) => plot.deselect())
      onSelect([])
    },
    png(index: 0 | 1) {
      return plots[index].png()
    },
    destroy() {
      plots.forEach((plot) => plot.destroy())
    },
  }
}

// The cells of each category, in all the cells and in the selection. The legend shows the 2 numbers.
export function countByCategory(codes: Uint16Array, categories: number, selection: number[]) {
  const all = new Uint32Array(categories)
  const selected = new Uint32Array(categories)
  for (let i = 0; i < codes.length; i++) {
    if (codes[i] < categories) all[codes[i]]++
  }
  for (const cell of selection) {
    if (codes[cell] < categories) selected[codes[cell]]++
  }
  return { all, selected }
}
