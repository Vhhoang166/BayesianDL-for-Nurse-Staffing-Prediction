# Week 7 Diagnostics Interpretation Notes

These notes summarize the new Week 7 diagnostics. They are generated from Week 6 distance matrices and are exploratory only.

## CNA

- Spearman correlation between raw Euclidean and standardized Euclidean distance matrices: `-0.001`.
- Best Week 7 ablation/composite candidate: `clean_shape_level` with objective `65.77`, `25` clusters, largest cluster `71`, median level range `30.37`.
- Best clean three-component weight grid candidate: `grid_clean_dtw25_corr10_level65` with DTW `0.25`, correlation `0.10`, level difference `0.65`, objective `39.79`.

## RN

- Spearman correlation between raw Euclidean and standardized Euclidean distance matrices: `0.062`.
- Best Week 7 ablation/composite candidate: `clean_level_heavy` with objective `45.36`, `25` clusters, largest cluster `96`, median level range `17.82`.
- Best clean three-component weight grid candidate: `grid_clean_dtw10_corr10_level80` with DTW `0.10`, correlation `0.10`, level difference `0.80`, objective `32.35`.
