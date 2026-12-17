import createScatterplot from 'regl-scatterplot'

import { categoryPalette } from './colors'

// The frame of fit(): 1 centre and 1 half span for 2 columns, so a tissue keeps its shape.
export interface Frame {
  cx: number
  cy: number
  half: number
}

export function fitFrame(x: Float32Array, y: Float32Array): Frame {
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
  return { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, half: Math.max(maxX - minX, maxY - minY, 1e-9) / 2 }
}

export function applyFrame(frame: Frame, x: Float32Array, y: Float32Array): [Float32Array, Float32Array] {
  const outX = new Float32Array(x.length)
  const outY = new Float32Array(x.length)
  for (let i = 0; i < x.length; i++) {
    outX[i] = ((x[i] - frame.cx) / frame.half) * 0.92
    outY[i] = ((y[i] - frame.cy) / frame.half) * 0.92
  }
  return [outX, outY]
}

// Scale 2 columns into [-1, 1] with 1 factor, so a tissue keeps its shape.
export function fit(x: Float32Array, y: Float32Array): [Float32Array, Float32Array] {
  return applyFrame(fitFrame(x, y), x, y)
}

export const IDENTITY_VIEW: readonly number[] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

// The pixel of a point of [-1, 1] on a canvas of width x height under a camera view (a column-major 4 x 4 matrix).
// It is the math of getScreenPosition() of regl-scatterplot, so the overlay needs no drawn point to place a tile.
export function toScreen(view: ArrayLike<number>, width: number, height: number, x: number, y: number): [number, number] {
  const clipX = (view[0] * x + view[4] * y + view[12]) / (width / height)
  const clipY = view[1] * x + view[5] * y + view[13]
  return [(width * (clipX + 1)) / 2, height * (0.5 - clipY / 2)]
}

export interface TileRect {
  index: number
  left: number
  top: number
  width: number
  height: number
}

// The screen box of each tile. Tile [row, col] spans x in [col * pitch, col * pitch + 1] and y in
// [-row * pitch, -row * pitch + 1], as tiled_tissue_coordinates() writes x.bin and y.bin.
export function tileRects(
  tiles: [number, number][],
  pitch: number,
  frame: Frame,
  view: ArrayLike<number>,
  width: number,
  height: number,
): TileRect[] {
  const at = (x: number, y: number) =>
    toScreen(view, width, height, ((x - frame.cx) / frame.half) * 0.92, ((y - frame.cy) / frame.half) * 0.92)
  return tiles.map(([row, col], index) => {
    const [left, top] = at(col * pitch, -row * pitch + 1)
    const [right, bottom] = at(col * pitch + 1, -row * pitch)
    return { index, left, top, width: right - left, height: bottom - top }
  })
}

export const MISSING_COLOUR = '#e2e8f0'

// A number column as categories: 1 bin for each colour of the scale, and 1 last category for NaN. A slide whose
// panel lacks a gene, or whose obs lacks a column, has NaN and gets the colour of a missing value.
export function binned(values: Float32Array, scale: string[]): Colour {
  let min = Infinity
  let max = -Infinity
  for (const v of values) {
    if (Number.isFinite(v)) {
      if (v < min) min = v
      if (v > max) max = v
    }
  }
  const span = max - min > 1e-9 ? max - min : 1
  const bins = scale.length
  const codes = new Uint16Array(values.length)
  for (let i = 0; i < values.length; i++) {
    const v = values[i]
    codes[i] = Number.isFinite(v) ? Math.min(bins - 1, Math.floor(((v - min) / span) * bins)) : bins
  }
  return { kind: 'category', codes, palette: [...scale, MISSING_COLOUR] }
}

// The palette of a category column of obs. Its category "" is a slide without the column.
export function paletteWithMissing(categories: string[]): string[] {
  const palette = categoryPalette(Math.max(categories.length, 1))
  return categories.map((label, i) => (label === '' ? MISSING_COLOUR : palette[i]))
}

// The batch indices of the cells of 1 slide.
export function cellRange(offset: number, cells: number): number[] {
  return Array.from({ length: cells }, (_, i) => offset + i)
}

// A lasso selection limited to the cells of 1 slide (open question 23).
export function scopeTo(points: number[], offset: number, cells: number): number[] {
  return points.filter((p) => p >= offset && p < offset + cells)
}

// 1 for the cells of the focused slide, 0 for the other cells: the dimming of the Joint UMAP/PCA (open question 17).
export function focusMask(total: number, offset: number, cells: number): Float32Array {
  const mask = new Float32Array(total)
  mask.fill(1, offset, Math.min(total, offset + cells))
  return mask
}

export type Colour =
  | { kind: 'category'; codes: Uint16Array; palette: string[] } // 1 colour for each category
  | { kind: 'number'; values: Float32Array; scale: string[] } // values in [0, 1], and a colour scale

export type ViewHandler = (view: ArrayLike<number>, width: number, height: number) => void

export interface PlotController {
  // opacity: 1 for a point at full opacity, 0 for a dimmed point. null: no dimming.
  draw(positions: [Float32Array, Float32Array], colour: Colour, opacity?: Float32Array | null): Promise<void>
  select(points: number[]): void
  deselect(): void
  isolate(points: number[] | null): Promise<void> // show only these points and zoom to them. null: all points
  onView(handler: ViewHandler): () => void // the camera now, and after each pan, zoom or resize
  png(): string
  destroy(): void
}

const DIMMED = [0.12, 1]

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
  let lastOpacity: Float32Array | null = null
  let visible: Set<number> | null = null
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
      if (visible && !visible.has(i)) continue
      const px = ((xs[i] + 1) / 2) * w
      const py = ((1 - ys[i]) / 2) * h
      ctx.fillStyle =
        lastColour.kind === 'category'
          ? (lastColour.palette[lastColour.codes[i]] ?? '#64748b')
          : interpolateHex(lastColour.scale, lastColour.values[i])
      ctx.globalAlpha =
        lastOpacity && lastOpacity[i] < 0.5 ? 0.12 : selectedSet.size === 0 || selectedSet.has(i) ? 0.9 : 0.2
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
        if (visible && !visible.has(i)) continue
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
    async draw(positions, colour, opacity = null) {
      lastPos = positions
      lastColour = colour
      lastOpacity = opacity
      render()
    },
    async isolate(points) {
      visible = points ? new Set(points) : null
      render()
    },
    onView(handler) {
      handler(IDENTITY_VIEW, canvas.width, canvas.height)
      return () => {}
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
    const viewHandlers = new Set<ViewHandler>()
    const emitView = (view: ArrayLike<number>) => {
      const r = canvas.getBoundingClientRect()
      viewHandlers.forEach((handler) => handler(view, r.width || width, r.height || height))
    }
    plot.subscribe('view', ({ view }) => emitView(view))
    const resize = new ResizeObserver(() => {
      const r = canvas.getBoundingClientRect()
      if (r.width > 0 && r.height > 0) {
        plot.set({ width: Math.round(r.width), height: Math.round(r.height) })
        emitView(plot.get('cameraView'))
      }
    })
    resize.observe(canvas)
    let pending: Promise<void> = Promise.resolve()
    return {
      draw(positions, colour, opacity = null) {
        pending = pending
          .catch(() => {})
          .then(async () => {
            const [x, y] = positions
            // 2 data channels: the colour takes 1 of them and the dimming the other one. The filter of isolate()
            // stays, so a new colour does not show the hidden slides again.
            if (colour.kind === 'category') {
              await plot.set({
                colorBy: 'valueA',
                pointColor: colour.palette,
                opacityBy: opacity ? 'valueB' : null,
                opacity: opacity ? DIMMED : 1,
              })
              await plot.draw({ x, y, valueA: colour.codes, ...(opacity ? { valueB: opacity } : {}) }, { preventFilterReset: true })
            } else {
              const mask = opacity ? Uint16Array.from(opacity, (v) => (v > 0.5 ? 1 : 0)) : null
              await plot.set({
                colorBy: 'valueB',
                pointColor: colour.scale,
                opacityBy: mask ? 'valueA' : null,
                opacity: mask ? DIMMED : 1,
              })
              await plot.draw({ x, y, valueB: colour.values, ...(mask ? { valueA: mask } : {}) }, { preventFilterReset: true })
            }
          })
        return pending
      },
      isolate(points) {
        pending = pending
          .catch(() => {})
          .then(async () => {
            if (points) {
              await plot.filter(points, { preventEvent: true })
              await plot.zoomToPoints(points, { padding: 0.15, transition: true })
            } else {
              await plot.unfilter({ preventEvent: true })
              await plot.zoomToOrigin({ transition: true })
            }
          })
        return pending
      },
      onView(handler) {
        viewHandlers.add(handler)
        emitView(plot.get('cameraView'))
        return () => viewHandlers.delete(handler)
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
  scope: (cells: number[]) => number[] = (cells) => cells, // the lasso of a focused slide keeps only its cells
) {
  const plots: PlotController[] = []
  const handle = (index: number) => (points: number[]) => {
    const kept = scope(points)
    if (kept.length !== points.length) {
      if (kept.length === 0) plots[index]?.deselect()
      else plots[index]?.select(kept)
    }
    const other = plots[1 - index]
    if (kept.length === 0) other?.deselect()
    else other?.select(kept)
    onSelect(kept)
  }
  plots.push(singleMap(canvases[0], handle(0)))
  plots.push(singleMap(canvases[1], handle(1)))

  return {
    async draw(positions: [Float32Array, Float32Array][], colour: Colour, opacity: (Float32Array | null)[] = []) {
      await Promise.all(plots.map((plot, index) => plot.draw(positions[index], colour, opacity[index] ?? null)))
    },
    isolate: (index: 0 | 1, points: number[] | null) => plots[index].isolate(points),
    onView: (index: 0 | 1, handler: ViewHandler) => plots[index].onView(handler),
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
