# The agent formats of a run

## agent.json: `singlomers.agent_run.v1`

16,384 bytes or less. `truncated` true means that a trim stage cut a list: the counts of what was cut
stay correct. Every task has:

- `run`: `id`, `task`, `model`, `classifier_id`, `form`, `created_at`, and from the run row of now:
  `state`, `finished_at`, `timings_seconds` (`wait`, `request`, `derive`).
- `sample`: `id`, `name`, `cells`, `genes`, `detected_scale`, `coordinates_key`, `gene_key`, `sample_key`.
- `sanity`: `passed`, `warning_count`, up to 10 `warnings`.
- `anomalies`: `zero_norm_cells_present`, `single_cluster_collapse`, `negative_median_delta_r`,
  `high_isolated_cell_fraction` (> 0.25), `low_median_confidence` (< 0.50).
- `artifacts`: the API paths of the visual, dense and agent files.

### embedding

- `dimensions`: `pca_variance_explained_top5`, `pca_variance_explained_total`.
- `embedding_norm`: quantiles of the L2 norm and `zero_norm_cells`.
- `clustering`: Leiden `resolution`, `cluster_count`, `mean_same_cluster_graph_edge_fraction`,
  `nmi_by_obs` (agreement with up to 4 categorical obs columns), `clusters` (32 largest at most),
  `omitted_clusters`, `omitted_cells`.
- Each cluster: `cells`, `fraction`, `umap_centroid`, `spatial` (`same_cluster_spatial_15nn_median`:
  the part of the 15 nearest cells with the same cluster, inside each section; `top_sections` when the
  run has a `sample_key`), `top_genes` (up to 8: `gene`, `log2_fc` on linear CP10K, `pct_in`), and
  `top_obs` (mode and purity of up to 3 obs columns).

A gene of `top_genes` has `pct_in` >= 0.05 unless the cluster has too few such genes. `gene` is the
symbol, or the gene ID when there is no symbol.

### simulation

- `graph`: `radius`, `scored_cells`, `isolated_cells` (no neighbour), `neighbors_per_cell`.
- `scores.gene_pearson_r` and `scores.cell_pearson_r`: `model`, `baseline` (the mean of the
  neighbours) and `delta_over_baseline` quantiles; `fraction_improved` and `count_improved_gt_0_05`.
- `top_predicted_genes`, `top_improved_over_baseline`, `hardest_expressed_genes`.
- `cell_r_by_neighbor_regime` (1..5, 6..20, > 20 neighbours) and `cell_r_by_obs`.

A model that helps has `delta_r` > 0 on most genes. A negative median `delta_r` means the model is
worse than the mean of the neighbours.

### classification

- `classifier`: `id`, `name`, `base_model`, `class_count`, `labels`.
- `summary`: `confidence`, `margin` quantiles, `mean_entropy_bits`, `low_confidence_cells_lt_0_5`,
  `ambiguous_margin_cells_lt_0_1`.
- `per_class` (48 at most): `cells`, `median_confidence`, `median_margin`, `low_confidence_count`,
  `same_class_spatial_15nn_median`.
- `top_confusion_boundaries`: pairs (`top1`, `top2`) with the most cells of margin < 0.20.
- `auto_obs_comparisons`: `accuracy`, `macro_f1` and `top_confusions` against up to 2 obs columns
  whose values match the labels.

## report.md

The same run as Markdown, 8,192 bytes or less: `singlomers_get_run` with `includeMarkdown` true.

## records.jsonl

`singlomers_query_run_records` gives `meta` (`total_matching`, `returned`, `offset`, `sort`) and
1..500 `records`. Fields of cells: `index`, `x`, `y`, `section`, and `cluster`, `umap_1`, `umap_2`
(embedding), `cell_r`, `neighbours` (simulation) or `pred_class`, `confidence`, `margin`
(classification); `gene:<id>` for each gene of `genes`. Fields of genes: `gene_id`, `symbol`, `mean`,
`pct`, and `r_model`, `r_baseline`, `delta_r` (simulation), or `log2_fc`, `pct_in`, `pct_out`,
`mean_log1p_in` (embedding with `cluster`). `sort` is `<field>:asc` or `<field>:desc`; a value that is
not finite sorts last.
