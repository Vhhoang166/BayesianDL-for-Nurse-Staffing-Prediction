# Week 5 Pipeline

This is the Week 5 end-to-end pipeline and what each step produces.

## Step 1. Compute DTW matrices

Command:

`python "code/week 5/week5_1_compute_dtw_matrix.py"`

Purpose:

- load Florida Q2 2025 PBJ data
- build CNA and RN minutes-per-resident time series
- compute pairwise DTW matrices once

Outputs:

- `visualizations/week5/week5_facilities.csv`
- `visualizations/week5/week5_dtw_matrix_cna.npy`
- `visualizations/week5/week5_dtw_matrix_rn.npy`

## Step 2. Run CNA clustering

Command:

`python "code/week 5/week5_2_cluster_cna.py"`

Purpose:

- build hierarchical clustering from saved CNA DTW matrix
- cut the tree at all `CUT_DEPTHS`
- save temporal and spatial outputs for each scenario

Outputs:

- `visualizations/week5/baseline_all_facilities_cna.png`
- `visualizations/week5/dendrogram_cna.png`
- `visualizations/week5/scenario_*_cna/cluster_assignment.csv`
- `visualizations/week5/scenario_*_cna/temporal/*.png`
- `visualizations/week5/scenario_*_cna/map_clusters.html`

## Step 3. Run RN clustering

Command:

`python "code/week 5/week5_3_cluster_rn.py"`

Purpose:

- same as CNA, but for RN

Outputs:

- `visualizations/week5/baseline_all_facilities_rn.png`
- `visualizations/week5/dendrogram_rn.png`
- `visualizations/week5/scenario_*_rn/cluster_assignment.csv`
- `visualizations/week5/scenario_*_rn/temporal/*.png`
- `visualizations/week5/scenario_*_rn/map_clusters.html`

## Step 4. Threshold summary

Command:

`python "code/week 5/week5_4_threshold_summary.py"`

Purpose:

- compare the cut-depth scenarios
- show which thresholds are too fragmented or too coarse

Outputs:

- `visualizations/week5/threshold_summary/threshold_summary.csv`
- `visualizations/week5/threshold_summary/threshold_vs_num_clusters_*.png`
- `visualizations/week5/threshold_summary/threshold_vs_singletons_*.png`
- `visualizations/week5/threshold_summary/threshold_vs_largest_cluster_*.png`
- `visualizations/week5/threshold_summary/threshold_vs_singleton_fraction_*.png`

## Quick test option

To do a smaller trial run first:

`FL_CLUSTER_MAX_FAC=50 python "code/week 5/week5_1_compute_dtw_matrix.py"`
