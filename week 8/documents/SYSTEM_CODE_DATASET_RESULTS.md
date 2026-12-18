# System map: Code → Dataset → Results

One place to see which code uses which data and what it produces. All paths are relative to project root (`dataset/`, `visualizations/`, `reports and documents/`).

---

## Week 1

**01_download_data.py**
- **Uses:** CMS API (no local file).
- **Produces:** `dataset/pbj_data_connecticut_q2_2025.csv`, `pbj_data_florida_q2_2025.csv`, `pbj_data_indiana_q2_2025.csv`.

**02_merge_and_visualize.py**
- **Uses:** `pbj_data_connecticut_q2_2025.csv`, `pbj_data_florida_q2_2025.csv`, `pbj_data_indiana_q2_2025.csv`.
- **Produces:** `dataset/pbj_data_all_states_q2_2025.csv`; `visualizations/`: `01_distributions_by_state.png` … `16_density_plots.png` (16 PNGs).

**03_analyze_statistics.py**
- **Uses:** `pbj_data_all_states_q2_2025.csv`.
- **Produces:** Console only (no files written).

**04_train_bayesian_model.py**
- **Uses:** `pbj_data_all_states_q2_2025.csv`.
- **Produces:** `dataset/bayesian_staffing_model/`, `bayesian_predictions.csv`; `visualizations/`: `bayesian_training_history.png`, `bayesian_predictions_uncertainty.png`, `bayesian_scatter_predictions.png`, `bayesian_uncertainty_distribution.png`, `bayesian_residuals.png`.

**05_create_model_visualizations.py**
- **Uses:** `pbj_data_all_states_q2_2025.csv`.
- **Produces:** `visualizations/`: `model_feature_importance.png`, `model_io_schema.png`, `model_expected_performance.png`, `model_training_process.png`, `model_uncertainty_concept.png`.

**06_advanced_model_analysis.py**
- **Uses:** `pbj_data_all_states_q2_2025.csv`, `bayesian_staffing_model/`, `bayesian_predictions.csv`.
- **Produces:** `visualizations/`: `model_feature_importance.png`, `model_prediction_distributions.png`, `model_uncertainty_heatmap.png`, `model_performance_by_state.png`, `model_coverage_analysis.png`, `model_error_analysis.png`, `model_summary_dashboard.png`.

**07_census_variation_analysis.py**
- **Uses:** `pbj_data_all_states_q2_2025.csv`.
- **Produces:** `visualizations/17_census_variation_analysis.png`.

**merge_all_quarters_with_star_rating.py**
- **Uses:** `dataset/PBJ_Daily_Nurse_Staffing_Q*.csv` (by quarter), `star_rating_*.csv` (e.g. `star_rating_q2_2025.csv`).
- **Produces:** `dataset/pbj_data_florida_with_rating_q1_2024.csv`, … (one per quarter merged).

---

## Week 2

**11_merge_rating_with_pbj.py**
- **Uses:** `cms_nursing_home_ratings.csv`, `pbj_data_all_states_q2_2025.csv`.
- **Produces:** `dataset/pbj_data_florida_with_rating_q2_2025.csv`.

---

## Week 3

**12_rating_group_analysis.py**
- **Uses:** `pbj_data_florida_with_rating_q2_2025.csv` (fallback: `pbj_data_all_states_q2_2025.csv`).
- **Produces:** `week 3/visualizations/`: Group D grids (`20_d_group_*.png`), overlays (`34_group_d_census_overlay.png`, `35_group_d_rn_minutes_overlay.png`), correlation/DTW (`36_*`, `37_*`, `dtw_34_*`, `dtw_35_*`).

**13_summary_table_correlation_dtw.py**
- **Uses:** `pbj_data_all_states_q2_2025.csv`, `pbj_data_florida_with_rating_q2_2025.csv`.
- **Produces:** `reports and documents/summary_table_and_conclusion.md`; `week 3/visualizations/summary_table_visualization.png`.

**15_cna_benchmark_sarima_xgb_lstm.py**
- **Uses:** 2024 merged data + Jan/Feb 2025 for benchmark.
- **Produces:** `reports and documents/`: `benchmark_table_cna.csv`, `benchmark_table_cna.md`, `benchmark_table_rn.csv`, `benchmark_table_rn.md`, `task2_conclusion.md`; `week 3/visualizations/`: `benchmark_cna_visualization.png`, `benchmark_rn_visualization.png`, `*_actual_vs_predicted.csv`, `*_actual_vs_predicted.png`.

---

## Week 4

**merge_florida_with_star_rating.py**
- **Uses:** `pbj_data_florida_q2_2025.csv`, `star_rating_q2_2025.csv`.
- **Produces:** `dataset/pbj_data_florida_with_rating_q2_2025.csv`.

**16_florida_dtw_clustering_gis.py**
- **Uses:** `pbj_data_florida_with_rating_q2_2025.csv` (fallback: `pbj_data_florida_q2_2025.csv`).
- **Produces:** `week 4/visualizations/`: `florida_dtw_dendrogram_cna.png`, `florida_dtw_dendrogram_rn.png`, `florida_dtw_cluster_assignment_cna.csv`, `florida_dtw_cluster_assignment_rn.csv`, `florida_dtw_clusters_map_cna.html`, `florida_dtw_clusters_map_rn.html`.

**17_cluster_pattern_from_csv.py**
- **Uses:** `florida_dtw_cluster_assignment_cna.csv`, `florida_dtw_cluster_assignment_rn.csv` (from week4), `pbj_data_florida_with_rating_q2_2025.csv`.
- **Produces:** `week 4/visualizations/`: `florida_dtw_cluster_pattern_cna.csv`, `florida_dtw_cluster_pattern_rn.csv`.

**18_cluster_pattern_visualization.py**
- **Uses:** `florida_dtw_cluster_pattern_cna.csv`, `florida_dtw_cluster_pattern_rn.csv` (from 17).
- **Produces:** `week 4/visualizations/`: `florida_dtw_cluster_pattern_cna.png`, `florida_dtw_cluster_pattern_rn.png`.

---

## Week 5

**week5_common.py**
- Shared config only (no main). No inputs/outputs.

**week5_1_compute_dtw_matrix.py**
- **Uses:** `pbj_data_florida_with_rating_q2_2025.csv` (fallback: `pbj_data_florida_q2_2025.csv`).
- **Produces:** `week 5/visualizations/`: `week5_facilities.csv`, `week5_dtw_matrix_cna.npy`, `week5_dtw_matrix_rn.npy`.

**week5_2_cluster_cna.py**
- **Uses:** `week5_facilities.csv`, `week5_dtw_matrix_cna.npy` (from step 1), `pbj_data_florida_with_rating_q2_2025.csv`.
- **Produces:** `week 5/visualizations/`: `baseline_all_facilities_cna.png`, `dendrogram_cna.png`, `scenario_1_t40_cna/` … (each: `cluster_assignment.csv`, `temporal/*.png`, `map_clusters.html`).

**week5_3_cluster_rn.py**
- **Uses:** `week5_facilities.csv`, `week5_dtw_matrix_rn.npy` (from step 1), `pbj_data_florida_with_rating_q2_2025.csv`.
- **Produces:** `week 5/visualizations/`: `baseline_all_facilities_rn.png`, `dendrogram_rn.png`, `scenario_1_t40_rn/` … (same structure as CNA).

**week5_single_script_clustering.py**
- **Uses:** `pbj_data_florida_with_rating_q2_2025.csv` (fallback: `pbj_data_florida_q2_2025.csv`).
- **Produces:** Same as running week5_1 + week5_2 + week5_3; does not save/load `.npy`, recomputes DTW each run.

---

## Report documents (by week)

- **week1_report.pdf** — Week 1. Not produced by code.
- **week2_report.pdf** — Week 2. Not produced by code.
- **week3_report.pdf** — Week 3. Not produced by code.
- **week4_report.pdf** — Week 4. Not produced by code.
- **week5_clustering_analysis.pdf** — Week 5. Not produced by code.
- **summary_table_and_conclusion.pdf** — Week 3. Produced by `13_summary_table_correlation_dtw.py`.
- **benchmark_table_cna.pdf**, **benchmark_table_rn.pdf** — Week 3. Produced by `15_cna_benchmark_sarima_xgb_lstm.py`.
- **task2_conclusion.pdf** — Week 3. Produced by `15_cna_benchmark_sarima_xgb_lstm.py`.
- **DATA_RATING_NOTE.md** — General (rating data source). Not produced by code.
