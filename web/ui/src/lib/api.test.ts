import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, column } from './api'
import { cn } from './utils'

function collectSvelte(dir: string): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) out.push(...collectSvelte(full))
    else if (entry.name.endsWith('.svelte')) out.push(full)
  }
  return out
}

describe('column reader, cn(), and XSS guard (T12)', () => {
  afterEach(() => vi.restoreAllMocks())

  it('reads float32 and uint16 typed arrays and rejects wrong length', async () => {
    const f32 = new Float32Array([1.5, -2.25, 3.0])
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(f32.buffer.slice(0), { status: 200, headers: { 'Content-Type': 'application/octet-stream' } }),
    )
    const gotFloat = await column('/samples/abc', 'x', 'float32', 3)
    expect(gotFloat).toBeInstanceOf(Float32Array)
    expect(Array.from(gotFloat)).toEqual([1.5, -2.25, 3.0])

    const u16 = new Uint16Array([0, 2, 1, 2])
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(u16.buffer.slice(0), { status: 200, headers: { 'Content-Type': 'application/octet-stream' } }),
    )
    const gotU16 = await column('/runs/1', 'cluster', 'uint16', 4)
    expect(gotU16).toBeInstanceOf(Uint16Array)
    expect(Array.from(gotU16)).toEqual([0, 2, 1, 2])

    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(new Float32Array([1]).buffer, { status: 200 }),
    )
    await expect(column('/runs/1', 'umap_1', 'float32', 3)).rejects.toBeInstanceOf(ApiError)
  })

  it('merges Tailwind classes via cn()', () => {
    expect(cn('px-3 py-2', 'px-4', false && 'hidden', 'text-accent')).toBe('py-2 px-4 text-accent')
  })

  it('contains no {@html in any Svelte component', () => {
    const files = collectSvelte(join(process.cwd(), 'src'))
    expect(files.length).toBeGreaterThan(0)
    for (const file of files) {
      const content = readFileSync(file, 'utf-8')
      expect(content, `${file} must not use {@html`).not.toContain('{@html')
    }
  })
})
