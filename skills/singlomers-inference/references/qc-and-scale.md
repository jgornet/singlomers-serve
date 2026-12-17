# Scale and Preprocess & QC

`singlomers_get_sample` gives `summary.detected_scale`. Only `log1p_cp10k` and `log1p_cp10k_subset`
can run (`ready_for_inference` true). Each other scale (`raw_counts`, `linear_normalized`, `unnormalized_log1p`, `wrong_log_base`,
`cpm_log1p`, `double_log1p`, `log1p_other_target`) needs `singlomers_preprocess_sample`; a sample with an error check cannot run at all.

Preprocess & QC filters cells and genes, normalizes to CP10K and takes log1p. It runs only on a raw
upload (h5ad or Xenium), and stores a new sample with `parent_sample_id`: 1 hop from the raw sample.

- `dryRun` true: the report of what a run would do, and no new sample.
- `preset`: `visium` (500 counts, 200 genes, 20 % mitochondrial at most), `xenium` (20 counts, 10 genes),
  `minimal`, or `custom` (the default); `qc` and `normalization` change single values.
- `targetModel`: keep only the genes of the vocabulary of that model.
- `coordinatesKey` (default `spatial`), `sampleKey` for sections, `geneKey` when the gene IDs are a
  var column.

Run the derived sample, not the raw one.
