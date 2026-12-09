import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { tarHeader, xeniumTar } from './tar'

describe('xeniumTar (T12)', () => {
  it('writes a valid ustar archive readable by Python tarfile when python3 is available', async () => {
    const h5 = new File([new Uint8Array([1, 2, 3, 4, 5])], 'cell_feature_matrix.h5')
    const csv = new File([new TextEncoder().encode('cell_id,x_centroid,y_centroid\nc1,1,2\n')], 'cells.csv.gz')
    const extra = new File([new Uint8Array(100)], 'morphology.ome.tif')

    const blob = xeniumTar([extra, csv, h5], 1_700_000_000)
    const bytes = new Uint8Array(await blob.arrayBuffer())
    expect(bytes.length % 512).toBe(0)
    // Header magic at 257..262 is "ustar\0"
    expect(new TextDecoder().decode(bytes.slice(257, 263))).toBe('ustar\0')

    // Verify header checksum directly
    const hdr = tarHeader('cell_feature_matrix.h5', 5, 1_700_000_000)
    const stored = parseInt(new TextDecoder().decode(hdr.slice(148, 154)).trim(), 8)
    let sum = 0
    for (let i = 0; i < 512; i++) sum += i >= 148 && i < 156 ? 32 : hdr[i]
    expect(stored).toBe(sum)

    // Cross-check with Python tarfile if python3 is present on PATH
    const dir = mkdtempSync(join(tmpdir(), 'xenium-tar-'))
    try {
      const out = join(dir, 'x.tar')
      writeFileSync(out, bytes)
      try {
        const names = execFileSync(
          'python3',
          ['-c', 'import sys, tarfile; tf=tarfile.open(sys.argv[1]); print(",".join(m.name for m in tf.getmembers()))', out],
          { encoding: 'utf-8' },
        ).trim()
        expect(names).toBe('cell_feature_matrix.h5,cells.csv.gz')
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err
      }
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('rejects missing or duplicate Xenium files', () => {
    const h5 = new File([new Uint8Array([1])], 'cell_feature_matrix.h5')
    expect(() => xeniumTar([h5])).toThrow(/cells\.csv\.gz/)
    const csv1 = new File([new Uint8Array([1])], 'cells.csv.gz')
    const csv2 = new File([new Uint8Array([2])], 'cells.csv.gz')
    expect(() => xeniumTar([h5, csv1, csv2])).toThrow(/2 files/)
  })
})
