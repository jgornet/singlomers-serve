// @vitest-environment happy-dom
import { flushSync, mount, unmount } from 'svelte'
import { expect, it, vi } from 'vitest'
import type { ViewGene } from '../lib/types'
import GeneMatches from './GeneMatches.svelte'

it('lists genes that repeat an ID and gives the picked one (T1)', () => {
  const matches: ViewGene[] = [
    { id: 'ENSG2', symbol: 'MALAT1' },
    { id: 'ENSG2', symbol: 'MALAT1' },
    { id: 'ENSG4', symbol: null },
  ]
  const onpick = vi.fn()
  const list = mount(GeneMatches, { target: document.body, props: { matches, onpick } })
  flushSync()
  const rows = [...document.querySelectorAll('button')]
  expect(rows.map((row) => row.textContent?.replace(/\s+/g, ' ').trim())).toEqual(['MALAT1 ENSG2', 'MALAT1 ENSG2', 'ENSG4'])
  rows[2].dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true }))
  expect(onpick).toHaveBeenCalledWith(matches[2])
  unmount(list)
})
