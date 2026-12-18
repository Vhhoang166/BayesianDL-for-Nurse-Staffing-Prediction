# Week 5: Full Output Summary (DTW + Clustering)

This note summarizes all current Week 5 outputs in `week 5/visualizations/`, what data was used, what each parameter means, what each image/file shows, and the key numbers for interpretation and threshold selection.

---

## 1) Dataset used

- Primary file: `dataset/pbj_data_florida_with_rating_q2_2025.csv`
- Fallback if missing: `dataset/pbj_data_florida_q2_2025.csv`
- Time column: `WorkDate`
- Facility ID: `PROVNUM`
- Staffing columns used:
  - CNA: `Hrs_CNA`
  - RN: `Hrs_RN`
- Census column used: `MDScensus`

Both targets are analyzed separately as minutes/resident/day:
- CNA minutes/resident = `Hrs_CNA * 60 / MDScensus`
- RN minutes/resident = `Hrs_RN * 60 / MDScensus`

---

## 2) Meaning of key parameters

- `MIN_DAYS = 14`
  - A facility must have at least 14 days of usable series to be kept in clustering.
- `MAX_SERIES_LEN = 120`
  - If a series is longer than 120 points, it is subsampled for DTW speed.
- `CUT_DEPTHS = [40, 45, 50, 55, 60]`
  - Distance thresholds used by `fcluster(..., criterion="distance")`.
  - Smaller `t` => more fragmented clusters.
  - Larger `t` => fewer, coarser clusters.
- `method="average"` in `linkage`
  - Average-linkage hierarchical clustering on DTW distances.
- `normalized=True` in DTW matrix building
  - DTW uses Z-score normalized series, so grouping is based on temporal shape rather than absolute level.

---

## 3) What each Week 5 output file means

- `baseline_all_facilities_cna.png`
  - Overlay of all CNA minutes/resident series.
  - Used to show global variability before clustering.
- `baseline_all_facilities_rn.png`
  - Same as above for RN.
- `dendrogram_cna.png`
  - Full hierarchical tree for CNA using saved DTW matrix and average linkage.
  - Visual structure of merges across facilities.
- `dendrogram_rn.png`
  - Same for RN.
- `week5_facilities.csv`
  - Facility order used by DTW matrices (critical index mapping).
- `week5_dtw_matrix_cna.npy`
  - Pairwise DTW distance matrix for CNA.
- `week5_dtw_matrix_rn.npy`
  - Pairwise DTW distance matrix for RN.

Per-scenario folders (`scenario_<i>_t<t>_<cna|rn>/`):
- `cluster_assignment.csv`
  - Facility-to-cluster mapping at threshold `t`.
- `temporal/cluster_XXX_nYYY.png`
  - One PNG per cluster.
  - `YYY` is number of facilities in that cluster.
  - Plot shows overlaid facility time series in that cluster.
- `map_clusters.html`
  - Interactive Florida map, cluster-colored markers.
  - Includes per-cluster layer toggles (LayerControl).
  - Includes search controls for both `PROVNAME` and `PROVNUM`.
  - Basemap `CartoDB positron` is only the background map style.

Threshold summary folder (`threshold_summary/`):
- `threshold_summary.csv`
  - For each target and threshold: number of clusters, singletons, singleton fraction, largest cluster, median/mean/std cluster size, and simple ranking score.
- `threshold_vs_num_clusters_*.png`
  - How cluster count changes with threshold.
- `threshold_vs_singletons_*.png`
  - How singleton count changes with threshold.
- `threshold_vs_singleton_fraction_*.png`
  - Fraction of singleton clusters versus threshold.
- `threshold_vs_largest_cluster_*.png`
  - Largest cluster size versus threshold.

---

## 4) Current output numbers (from generated files)

Temporal PNG counts (equals number of clusters in each scenario):
- `scenario_1_t40_cna`: 651
- `scenario_1_t40_rn`: 676
- `scenario_2_t45_cna`: 538
- `scenario_2_t45_rn`: 573
- `scenario_3_t50_cna`: 267
- `scenario_3_t50_rn`: 280
- `scenario_4_t55_cna`: 61
- `scenario_4_t55_rn`: 49
- `scenario_5_t60_cna`: 6
- `scenario_5_t60_rn`: 5

Cluster-size summary (`threshold_summary.csv`):

CNA:
- `t=40`: clusters 651, singletons 629, singleton_fraction 0.966, largest 8, median 1.0
- `t=45`: clusters 538, singletons 438, singleton_fraction 0.814, largest 14, median 1.0
- `t=50`: clusters 267, singletons 83, singleton_fraction 0.311, largest 31, median 2.0
- `t=55`: clusters 61, singletons 4, singleton_fraction 0.066, largest 88, median 6.0
- `t=60`: clusters 6, singletons 1, singleton_fraction 0.167, largest 416, median 7.5

RN:
- `t=40`: clusters 676, singletons 667, singleton_fraction 0.987, largest 4, median 1.0
- `t=45`: clusters 573, singletons 485, singleton_fraction 0.846, largest 8, median 1.0
- `t=50`: clusters 280, singletons 72, singleton_fraction 0.257, largest 35, median 2.0
- `t=55`: clusters 49, singletons 2, singleton_fraction 0.041, largest 116, median 4.0
- `t=60`: clusters 5, singletons 2, singleton_fraction 0.400, largest 681, median 2.0

Heuristic ranking from `threshold_summary.csv`:
- Best CNA threshold by score so far: `t=55`
- Best RN threshold by score so far: `t=50`

---

## 5) Interpretation guidance (what to say in report/presentation)

- Very low thresholds (`t=40`, `t=45`) are too fragmented (mostly singleton clusters).
- Very high thresholds (`t=60`) are too coarse (few clusters, giant dominant cluster).
- Middle thresholds (`t=50` to `t=55`) balance granularity and interpretability:
  - enough clusters to keep heterogeneity
  - not dominated by singleton noise
- For transfer learning:
  - same-cluster facilities are candidates for parameter/prior sharing
  - threshold choice should be justified using singleton fraction + largest cluster growth + temporal/spatial coherence.

---

## 6) Pipeline reminder (non-single-run Week 5)

- `week5_1_compute_dtw_matrix.py`
  - Run once to build DTW matrices and facility order.
- `week5_2_cluster_cna.py`
  - Uses saved CNA matrix; generates CNA baseline/dendrogram/scenarios.
- `week5_3_cluster_rn.py`
  - Uses saved RN matrix; generates RN baseline/dendrogram/scenarios.
- `week5_4_threshold_summary.py`
  - Generates threshold selection summaries and plots from saved DTW matrices.
