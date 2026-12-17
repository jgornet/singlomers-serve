<script lang="ts">
  import { tileRects, type Frame } from '../lib/maps'
  import type { BatchSample } from '../lib/types'
  import { cn } from '../lib/utils'

  interface Props {
    samples: BatchSample[]
    pitch: number
    frame: Frame | null
    view: ArrayLike<number> // the camera of the tissue canvas, from PlotController.onView()
    width: number
    height: number
    focused: number | null
    onFocus: (index: number) => void
  }

  let { samples, pitch, frame, view, width, height, focused, onFocus }: Props = $props()

  const rects = $derived(
    frame && width > 0 && height > 0 ? tileRects(samples.map((s) => s.tile), pitch, frame, view, width, height) : [],
  )
</script>

<div class="pointer-events-none absolute inset-0 z-10 overflow-hidden" data-testid="tile-overlay">
  {#each rects as rect (rect.index)}
    {#if focused === null || focused === rect.index}
      <div
        class={cn('absolute rounded-sm border', focused === rect.index ? 'border-accent' : 'border-slate-400/70')}
        style:left="{rect.left}px"
        style:top="{rect.top}px"
        style:width="{rect.width}px"
        style:height="{rect.height}px"
      >
        <button
          type="button"
          class={cn(
            'absolute left-0 top-0 max-w-full truncate rounded-br bg-white/90 px-1.5 text-[11px] font-medium',
            focused === null ? 'pointer-events-auto hover:bg-muted' : 'pointer-events-none',
          )}
          data-testid="tile-caption"
          title={samples[rect.index].sample_name}
          disabled={focused !== null}
          onclick={() => onFocus(rect.index)}
        >
          {samples[rect.index].sample_name}
        </button>
      </div>
    {/if}
  {/each}
</div>
