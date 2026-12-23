<script lang="ts">
  import type { ViewGene } from '../lib/types'

  interface Props {
    matches: ViewGene[]
    onpick: (gene: ViewGene) => void
  }

  let { matches, onpick }: Props = $props()
</script>

<!-- The key has the position, because a gene_key column can repeat an ID. -->
<div
  class="absolute left-0 right-0 top-full z-20 mt-1 max-h-48 overflow-y-auto rounded-md border border-border bg-white shadow-md"
  data-testid="clamp-gene-dropdown"
>
  {#each matches as g, position (`${position}:${g.id}`)}
    <button
      type="button"
      class="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-xs hover:bg-muted"
      onmousedown={(e) => {
        e.preventDefault()
        onpick(g)
      }}
    >
      <span class="font-mono font-medium">{g.symbol ?? g.id}</span>
      {#if g.symbol}
        <span class="font-mono text-[11px] text-muted-foreground">{g.id}</span>
      {/if}
    </button>
  {/each}
</div>
