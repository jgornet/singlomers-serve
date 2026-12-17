import { describe, expect, it, vi } from 'vitest'
import { fetchBatchCompare } from '../lib/api'
import { cohortClamps, clusterRows, leaderboardFromCsv, selectionCsv, sortBy } from '../lib/cohort'
import { binned, focusMask, IDENTITY_VIEW, MISSING_COLOUR, paletteWithMissing, scopeTo, tileRects, toScreen } from '../lib/maps'

describe('tiled tissue map and focus (T19)', () => {
  it('maps a point through the camera of the canvas', () => {
    expect(toScreen(IDENTITY_VIEW, 200, 100, 0, 0)).toEqual([100, 50])
    expect(toScreen(IDENTITY_VIEW, 200, 100, 1, 1)).toEqual([150, 0]) // x is divided by the aspect ratio 2
    const zoomPan = [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0.5, 0, 0, 1]
    expect(toScreen(zoomPan, 100, 100, 0, 0)).toEqual([75, 50])
  })

  it('moves the tile borders and the captions with the camera', () => {
    const frame = { cx: 1.11, cy: -0.11, half: 1.11 } // a 2 x 2 grid of pitch 1.22
    const still = tileRects([[0, 0], [0, 1], [1, 0]], 1.22, frame, IDENTITY_VIEW, 100, 100)
    const panned = tileRects([[0, 0]], 1.22, frame, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.2, 0, 0, 1], 100, 100)
    expect(still[0].left).toBeLessThan(still[1].left)
    expect(still[0].top).toBeLessThan(still[2].top)
    expect(still[0].width).toBeCloseTo(still[1].width)
    expect(panned[0].left - still[0].left).toBeCloseTo(10)
  })

  it('dims the other slides on the Joint UMAP and scopes the lasso to the focused slide', () => {
    expect(Array.from(focusMask(6, 2, 3))).toEqual([0, 0, 1, 1, 1, 0])
    expect(scopeTo([0, 2, 4, 5], 2, 3)).toEqual([2, 4])
  })

  it('draws a missing gene and a missing category in the colour of a missing value', () => {
    const colour = binned(new Float32Array([0, 1, Number.NaN, 0.5]), ['#aaaaaa', '#bbbbbb'])
    if (colour.kind !== 'category') throw new Error('binned gives categories')
    expect(Array.from(colour.codes)).toEqual([0, 1, 2, 1])
    expect(colour.palette[2]).toBe(MISSING_COLOUR)
    expect(paletteWithMissing(['a', '', 'b'])[1]).toBe(MISSING_COLOUR)
  })
})

describe('cohort tables (T19)', () => {
  it('sorts the share table and the leaderboard with missing values last', () => {
    const rows = [{ id: 'a', v: 0.2 }, { id: 'b', v: null }, { id: 'c', v: 0.9 }, { id: 'd', v: Number.NaN }]
    expect(sortBy(rows, (r) => r.v, true).map((r) => r.id)).toEqual(['c', 'a', 'b', 'd'])
    expect(sortBy(rows, (r) => r.v, false).map((r) => r.id)).toEqual(['a', 'c', 'b', 'd'])
  })

  it('reads the leaderboard of another step from table.csv', () => {
    const csv =
      'gene_id,symbol,samples_present,median_r_model,iqr_r_model,median_r_baseline,median_gain,r_model:41,r_model:42\n' +
      'ENSG1,"GFAP, astro",2,0.5,0.1,0.2,0.3,0.4,0.6\nENSG2,,1,NaN,,,,,0.1\n'
    const rows = leaderboardFromCsv(csv, [41, 42, 43])
    expect(rows[0]).toMatchObject({ id: 'ENSG1', symbol: 'GFAP, astro', samples_present: 2, median_model_r: 0.5, per_sample_model_r: [0.4, 0.6, null] })
    expect(rows[1]).toMatchObject({ symbol: null, iqr_model_r: null, per_sample_model_r: [null, 0.1, null] })
    expect(() => leaderboardFromCsv('a,b\n1,2\n', [])).toThrow('gene_id')
  })

  it('lists the clamps, the Cluster x Sample rows and the selection CSV', () => {
    const clamp = (symbol: string, id: string) => ({ id, symbol, value: -9.21, token: 'NKD' })
    const entries = [{ run_id: 1, clamps: [clamp('GFAP', 'ENSG1')] }, { run_id: 2, clamps: [clamp('GFAP', 'GFAP')] }]
    expect(cohortClamps(entries)).toEqual([{ label: 'GFAP: NKD (−9.21)', runs: 2 }])
    const columns = [{ name: 'cluster', kind: 'category' as const, dtype: 'uint16' as const, categories: ['0', '1'] }]
    expect(clusterRows({ cluster_by_sample: [[5, 0], [3, 3]], mixing_entropy: [0, 1], columns })[1]).toEqual({
      label: '1', counts: [3, 3], total: 6, samples: 2, entropy: 1,
    })
    const samples = [
      { run_id: 7, sample_id: 's1', sample_name: 'a,b', cells: 2, offset: 0, tile: [0, 0] as [number, number] },
      { run_id: 8, sample_id: 's2', sample_name: 'c', cells: 2, offset: 2, tile: [0, 1] as [number, number] },
    ]
    const csv = selectionCsv({ samples }, new Uint16Array([0, 0, 1, 1]), [1, 3], { name: 'cluster', value: (cell) => String(cell) })
    expect(csv).toBe('run_id,sample_id,sample_name,cell_index,cluster\n7,s1,"a,b",1,1\n8,s2,c,1,3\n')
  })

  it('asks the compare route with the bare column name', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ per_sample: [] }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)
    await fetchBatchCompare(4, 'obs:cell type')
    expect(fetchMock).toHaveBeenCalledWith('/api/batches/4/compare?obs=cell%20type')
    vi.unstubAllGlobals()
  })
})
