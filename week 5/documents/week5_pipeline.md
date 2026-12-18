# Week 5 Pipeline

This is the Week 5 end-to-end pipeline and what each step produces.

## Step 1. Compute DTW matrices

Command:

`python "week 5/code/week5_1_compute_dtw_matrix.py"`

Purpose:

- load Florida Q2 2025 PBJ data
- build CNA and RN minutes-per-resident time series
- compute pairwise DTW matrices once

Outputs:

- `week 5/visualizations/week5_facilities.csv`
- `week 5/visualizations/week5_dtw_matrix_cna.npy`
- `week 5/visualizations/week5_dtw_matrix_rn.npy`

## Step 2. Run CNA clustering

Command:

`python "week 5/code/week5_2_cluster_cna.py"`

Purpose:

- build hierarchical clustering from saved CNA DTW matrix
- cut the tree at all `CUT_DEPTHS`
- save temporal and spatial outputs for each scenario

Outputs:

- `week 5/visualizations/baseline_all_facilities_cna.png`
- `week 5/visualizations/dendrogram_cna.png`
- `week 5/visualizations/scenario_*_cna/cluster_assignment.csv`
- `week 5/visualizations/scenario_*_cna/temporal/*.png`
- `week 5/visualizations/scenario_*_cna/map_clusters.html`

## Step 3. Run RN clustering

Command:

`python "week 5/code/week5_3_cluster_rn.py"`

Purpose:

- same as CNA, but for RN

Outputs:

- `week 5/visualizations/baseline_all_facilities_rn.png`
- `week 5/visualizations/dendrogram_rn.png`
- `week 5/visualizations/scenario_*_rn/cluster_assignment.csv`
- `week 5/visualizations/scenario_*_rn/temporal/*.png`
- `week 5/visualizations/scenario_*_rn/map_clusters.html`

## Step 4. Threshold summary

Command:

`python "week 5/code/week5_4_threshold_summary.py"`

Purpose:

- compare the cut-depth scenarios
- show which thresholds are too fragmented or too coarse

Outputs:

- `week 5/visualizations/threshold_summary/threshold_summary.csv`
- `week 5/visualizations/threshold_summary/threshold_vs_num_clusters_*.png`
- `week 5/visualizations/threshold_summary/threshold_vs_singletons_*.png`
- `week 5/visualizations/threshold_summary/threshold_vs_largest_cluster_*.png`
- `week 5/visualizations/threshold_summary/threshold_vs_singleton_fraction_*.png`

## Quick test option

To do a smaller trial run first:

`FL_CLUSTER_MAX_FAC=50 python "week 5/code/week5_1_compute_dtw_matrix.py"`
