# Report 4: Extensions After Report 3 — Group D, DTW, Summary Table, and Task 2 Benchmark

## Summary of New Work Since Report 3

This report summarizes all analyses and deliverables added **after Report 3** (Ownership and Location Analysis):

1. **Group D (Quality Rating)** — Same visualization suite as Groups A/B/C, but grouped by CMS star rating (2–5 stars; 1-star excluded).
2. **DTW (Dynamic Time Warping)** — Shape-based similarity for Groups A, B, C, and D (Z-score normalized); heatmaps in `week 3/visualizations/`.
3. **Summary table and conclusion** — One table comparing Pearson and DTW by Ownership, Location, and Quality Rating; short conclusion and bar-chart visualization.
4. **Data: rating merge and quarterly files** — Merging CMS star rating with PBJ (Census/RN from PBJ); quarterly merged files (q1_2024 … q2_2025).
5. **Task 2 Benchmark** — Single-facility forecast benchmark: SARIMA, XGBoost, LSTM for **CNA** and **RN** hours; 16 facilities (4 per star), 2024 train, Jan–Feb 2025 test; LSTM with proper scaling and inverse_transform.
6. **Task 2 Conclusion** — Three-bullet summary and rationale for Task 3 (Smart Borrowing / Data Augmentation).

---

## Table of Contents

1. [Group D: Quality Rating (2–5 Stars)](#1-group-d-quality-rating-25-stars)
2. [DTW Analysis](#2-dtw-analysis)
3. [Summary Table and Conclusion](#3-summary-table-and-conclusion)
4. [Data: Rating Merge and Quarterly Files](#4-data-rating-merge-and-quarterly-files)
5. [Task 2 Benchmark (CNA & RN Forecast)](#5-task-2-benchmark-cna--rn-forecast)
6. [Task 2 Conclusion](#6-task-2-conclusion)
7. [How to Run](#7-how-to-run)

---

## 1. Group D: Quality Rating (2–5 Stars)

### Purpose

Assess whether facilities with the **same CMS quality rating** (star rating) show similar census and staffing patterns, in the same style as Group A (Ownership) and Group B (Location). This supports transfer learning and benchmarking by quality tier.

### Data and Grouping

- **Source:** Florida PBJ with rating merged (`pbj_data_florida_with_rating_q2_2025.csv`). Census and RN (and other staffing) come from PBJ; only the star rating is added from CMS (see [DATA_RATING_NOTE.md](DATA_RATING_NOTE.md)).
- **Group D:** 2-, 3-, 4-, and 5-star facilities only (1-star excluded). Up to 4 facilities per star = 16 facilities.
- **NaN handling:** Facilities without a valid rating are excluded when building Group D.

### Visualizations (all in `week 3/visualizations/`)

- **Facility grids:** `20_d_group_01.png` … `20_d_group_04.png` — Same layout as Group A/B/C: census, staffing hours, staffing-to-resident ratio per facility.
- **Overlay:** Overlay figures (e.g. 34–35) — Census and RN minutes overlaid by star rating.
- **Pearson correlation:** `36_group_d_census_corr.png`, `37_group_d_rn_minutes_corr.png` (or equivalent) — Within-rating correlation matrices.
- **DTW:** `dtw_34_group_d_census.png`, `dtw_35_group_d_rn_minutes.png` — DTW distance heatmaps per star (one panel per rating).

### Script

- **`12_rating_group_analysis.py`** — Builds Group D, facility grids, overlays, Pearson matrices, and DTW heatmaps. If no CMS rating is present, uses a synthetic rating (quintile of mean RN minutes per resident) so the script still runs.

---

## 2. DTW Analysis

### Purpose

Complement **Pearson correlation** (Report 3) with **Dynamic Time Warping (DTW)** to measure **shape similarity** of time series (e.g. census or RN minutes over time), not just linear correlation.

### Method

- **Z-score normalization:** All series are Z-score normalized before DTW so that DTW reflects **pattern/shape**, not magnitude (e.g. census 50 vs 150).
- **Distance:** Lower DTW = more similar shape; higher DTW = less similar.
- **Groups:** Same structure as Report 3: Group A (ownership), Group B (location), Group C (control), plus Group D (rating) in script 12.

### Outputs (in `week 3/visualizations/`)

- **A (Ownership):** Census `dtw_22_group_a_census.png`, RN minutes `dtw_23_group_a_rn_minutes.png`
- **B (Location):** Census `dtw_24_group_b_census.png`, RN minutes `dtw_25_group_b_rn_minutes.png`
- **C (Control):** Census `dtw_30_group_c_census.png`, RN minutes `dtw_31_group_c_rn_minutes.png`
- **D (Rating):** Census `dtw_34_group_d_census.png`, RN minutes `dtw_35_group_d_rn_minutes.png`

Each file contains heatmaps of pairwise DTW distances (e.g. 4×4 per owner/city/rating subset).

### Scripts

- **`10_dtw_analysis.py`** — DTW for Groups A, B, C (uses `pbj_data_all_states_q2_2025.csv`).
- **`12_rating_group_analysis.py`** — DTW for Group D (rating), same Z-score + DTW logic.

---

## 3. Summary Table and Conclusion

### Purpose

One **comparison table** of within-group similarity for **Ownership**, **Location**, and **Quality Rating**, using both **Pearson** and **DTW**, and a short **conclusion** (which feature best explains Census vs RN similarity).

### Outputs

- **`summary_table_and_conclusion.md`** — Table (mean Pearson and mean DTW for Census and for RN minutes per resident by feature) + conclusion paragraph.
- **`week 3/visualizations/summary_table_visualization.png`** — Bar chart of the summary metrics (e.g. Pearson and DTW by feature for Census and RN).

### Example Conclusion (from the generated file)

For Florida PBJ and the three features (Ownership, Location, Quality Rating), **Ownership** best explains similarity in **Census** (highest within-group Pearson and lowest DTW). For **RN** (minutes per resident), **Ownership** also best explains similarity. Thus both **Census** and **RN** similarity are driven more by **Ownership** than by Location or Quality Rating.

### Script

- **`13_summary_table_correlation_dtw.py`** — Builds the summary table, writes the conclusion, and saves the bar-chart visualization.

---

## 4. Data: Rating Merge and Quarterly Files

### Rating + PBJ (same source/time)

- **Census and RN** (and all staffing columns) remain from the **PBJ** dataset (data.cms.gov).
- **Star rating** is added by merging a CMS rating file (e.g. Nursing Home Compare or Provider Data Catalog) on facility ID (e.g. PROVNUM). See **DATA_RATING_NOTE.md** for rationale and steps.

### Scripts and files

- **`11_merge_rating_with_pbj.py`** — Merges CMS rating into Florida PBJ; writes e.g. `pbj_data_florida_with_rating_q2_2025.csv`.
- **`merge_florida_with_star_rating.py`** / **`merge_all_quarters_with_star_rating.py`** — Build merged files per quarter.
- **Quarterly merged files:** `pbj_data_florida_with_rating_q1_2024.csv` … `q4_2024.csv`, `q1_2025.csv`, `q2_2025.csv` (one file per quarter).

---

## 5. Task 2 Benchmark (CNA & RN Forecast)

### Purpose

Establish a **single-facility baseline** for staffing forecast: same train/test setup and features for **SARIMA**, **XGBoost**, and **LSTM**, for both **CNA** and **RN** hours, so that (1) CNA vs RN difficulty can be compared and (2) Task 3 (Smart Borrowing) is motivated by RN’s higher/variable error.

### Setup

- **Facilities:** 16 (4 per star rating 5, 4, 3, 2), selected from merged Florida-with-rating data.
- **Train:** All 2024 (merged q1–q4 2024).
- **Test:** Jan 2025 and Feb 2025.
- **Targets:** `Hrs_CNA`, `Hrs_RN`.
- **Features:** Lags 1, 2, 7; DayOfWeek; IsWeekend; Month.

### LSTM Implementation (critical fix)

- **Scale:** MinMaxScaler fit on training target; all LSTM inputs and targets (train/test) are scaled.
- **Predict:** Model predicts in scaled space.
- **Inverse transform:** Predictions are converted back to hours with `scaler.inverse_transform(...)` before computing RMSE/MAE against actuals. Without this, LSTM RMSE would be in scaled units and appear absurd (e.g. hundreds of “hours”).
- **Result:** LSTM RMSE is now in the same range as SARIMA and XGBoost (e.g. roughly 5–30+ hours depending on facility).

### Outputs

- `benchmark_table_cna.csv` — Per-facility, per-model RMSE/MAE for CNA (Jan & Feb 2025).
- `benchmark_table_cna.md` — Same in markdown (pivot + full metrics).
- `benchmark_table_rn.csv` — Same for RN.
- `benchmark_table_rn.md` — Same in markdown.
- `week 3/visualizations/benchmark_cna_visualization.png` — Bar chart: mean RMSE by model (Jan/Feb) for CNA.
- `week 3/visualizations/benchmark_rn_visualization.png` — Bar chart: mean RMSE by model (Jan/Feb) for RN.

### Script

- **`15_cna_benchmark_sarima_xgb_lstm.py`** — Runs benchmark for **Hrs_CNA** then **Hrs_RN** (if column exists), writes CSV/MD and PNGs, then writes **task2_conclusion.md**.

---

## 6. Task 2 Conclusion

### Purpose

Short, report-ready summary for the professor: baseline single-facility models, CNA vs RN performance, and need for Task 3.

### Content (in `task2_conclusion.md`)

1. **Baseline single-facility:** We ran baseline models (SARIMA, XGBoost, LSTM) for one facility at a time using only that facility’s 2024 history; test period Jan–Feb 2025.
2. **CNA (stable data):** For CNA hours, models achieve reasonable errors (e.g. XGBoost/LSTM mean RMSE in a low–mid range). Single-facility baselines are adequate for this target.
3. **RN (stochastic / “nasty” data):** For RN hours, error is higher or more variable across facilities. Relying only on one facility’s history is insufficient for RN.
4. **Next step (Task 3):** We should use data from facilities in the same ownership (or similar group) to borrow signal and improve RN forecasts (Smart Borrowing / Data Augmentation).

---

## 7. How to Run

### Prerequisites

- Python 3.7+
- Packages: pandas, numpy, matplotlib, seaborn, scikit-learn, statsmodels, xgboost, tensorflow/keras (for LSTM). Optional: pmdarima for SARIMA auto-order.
- Data: Florida PBJ; for Group D and benchmark, merged Florida-with-rating files (see DATA_RATING_NOTE and merge scripts).

### Scripts (in execution order if building from scratch)

- `11_merge_rating_with_pbj.py` — Merge rating into Florida PBJ → e.g. `pbj_data_florida_with_rating_q2_2025.csv`.
- `merge_all_quarters_with_star_rating.py` — Build quarterly merged files (q1_2024 … q2_2025).
- `10_dtw_analysis.py` — DTW for Groups A, B, C → `week 3/visualizations/dtw_22_…` through `dtw_31_…`.
- `12_rating_group_analysis.py` — Group D: grids, overlay, Pearson, DTW → `20_d_group_*.png`, `dtw_34`, `dtw_35`, etc.
- `13_summary_table_correlation_dtw.py` — Summary table + conclusion + `summary_table_visualization.png`.
- `15_cna_benchmark_sarima_xgb_lstm.py` — CNA and RN benchmark tables, PNGs, and `task2_conclusion.md`.

### Key output locations

- **`week 3/visualizations/`** — Group D grids, overlays, correlation/DTW heatmaps (A/B/C/D), summary bar chart, CNA/RN benchmark bar charts.
- **Project root** — `summary_table_and_conclusion.md`, `benchmark_table_cna.csv/md`, `benchmark_table_rn.csv/md`, `task2_conclusion.md`.

### Notes

- Group D and the benchmark use **16 facilities** (4 per star 5,4,3,2). Rating can come from merged CMS data or, if missing, a synthetic rating so scripts still run.
- DTW is always applied **after Z-score normalization** so heatmaps reflect shape similarity.
- LSTM must use **scale → train → predict → inverse_transform** before RMSE/MAE so results are in hours.

---

## Conclusion

Report 4 documents all new work after Report 3:

- **Group D** extends the Ownership/Location analysis to **Quality Rating** (2–5 stars) with the same viz suite.
- **DTW** adds shape-based similarity (Z-score normalized) for Groups A, B, C, and D.
- The **summary table and conclusion** compare Ownership, Location, and Rating and state that **Ownership** best explains Census and RN similarity.
- **Rating merge** and **quarterly merged files** support Group D and the benchmark.
- **Task 2 benchmark** provides CNA and RN single-facility baselines (SARIMA, XGBoost, LSTM) with correct LSTM scaling/inverse_transform, plus **Task 2 conclusion** to justify Task 3 (Smart Borrowing / Data Augmentation).
