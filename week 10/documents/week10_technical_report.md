# Week 10 — technical notes

The professor-facing starting point is [the main HTML report](week10_main_report.html). These notes keep the checks and implementation details out of the main story.

## What stayed the same

This reading-package update changed report order, wording, navigation, and figure presentation. It did not refit models, retune settings, change the saved forecasts, or recalculate and overwrite metrics.

The experiment uses only each facility's own CNA staffing history. There are no peer features, pooled fits, Bayesian neural models, or early-warning thresholds in this Week 10 benchmark.

## Dates and selection

Facilities were selected from Jan-Sep data. Q4 completeness was checked afterwards, with no replacements. All 15 of the 15 selected facilities were evaluated.

Initial fitting used Jan-Jun. Jul-Sep rolling H1 MAE selected settings. The final models were refit on Jan-Sep. Those same settings were used for H1-H10. This tests longer-horizon behavior of H1-selected settings; it does not find separately optimized H7/H10 models.

Forecast origins run from September 30 to December 21. The primary comparison uses the same target dates, October 10-December 22, at every horizon. The `*_all_origins.csv` files keep the alternative summaries using each horizon's full available date range.

Q4 had already been inspected in previous project work. It is a retrospective comparison, not an untouched confirmation period.

## Input and forecast mechanism

The 17-value vector is ordered as `[y_t, ..., y_(t-13), mean7, mean14, std7]`. The 7-day standard deviation uses `ddof=0`. Each window ends at the current history endpoint. The supervised rows start after a 14-day warm-up.

At H2, the nearest lag is the H1 forecast, followed by `y_t`, `y_(t-1)`, and older history. Rolling summaries are rebuilt at every recursive step. Scalers are learned during fitting; predictions are clipped at zero.

Linear AR(p) uses only its selected lag count and near-zero Ridge regularization. The internal CSV name is `AutoReg`; it is not `statsmodels.AutoReg`. SARIMA uses its native state-space multi-step forecast. Neither recursive models nor SARIMA receive future actual Q4 values within a forecast path.

## Chosen model settings

| model | Distinct chosen settings |
| --- | --- |
| Linear AR(p) | 3 |
| Decision Tree | 2 |
| Gradient Boosting | 2 |
| Lasso | 4 |
| MLP | 2 |
| Random Forest | 2 |
| Ridge | 3 |
| SARIMA | 5 |
| SVR | 2 |

The complete per-facility settings, seeds, validation errors, and MLP epoch counts are in `week10_selected_hyperparameters.csv`. SARIMA candidates include moving-average terms (`q > 0`).

## Training-fit diagnostics

The fit table has 15,600 rows: 15 facilities × four displayed models × 260 days (Jan 15-Sep 30). It uses final Jan-Sep fits, so these values are in-sample diagnostics. They never enter the forecast MAE/RMSE tables.

The standalone diagnostic script reuses saved settings, seeds, and MLP epoch counts without a new search. It recomputes staffing from the original PBJ files at source precision. Its first-Q4-H1 reconstruction checks passed for 60/60 facility/model pairs.

Figure 8 is available as a combined three-facility image and as separate single-facility images. All 15 individual images remain under `figures/appendix_training_fit/`.

Figure 9 reuses saved AR(p) predictions for the middle-bed-count medium facility. Both panels show November 2-11. One uses daily H1 predictions from changing origins; the other uses H1-H10 from November 1. The first prediction matches. No models were fit to create this figure.

## Metrics and figure calculations

MAE and RMSE are primary; normalized MAE is secondary. Normalized errors divide by the facility's mean over unique Q4 outcome dates.

Figure 6 averages each facility/model's horizon MAEs using their prediction counts, then subtracts the smallest MAE in that row. Its values are extra CNA minutes per resident-day of error above the best observed Q4 model. The color map uses a square-root transformation to make small gaps visible; printed values are untransformed. Positive gaps below 0.01 are marked as such, rather than rounded to zero. The absolute-MAE view is saved separately. The stars are retrospective observations, not validation-selected baseline choices.

Figure 4 reads saved horizon MAEs and prints the H1/H10 values and percentage change. It does not change the metric calculation.

## Data checks and extreme values

The loader rejects duplicate facility-date rows. CNA staffing rates are valid only when census is positive. Development histories must be complete; no interpolation fills missing observations.

The primary results retain reported zero CNA staffing and high staffing ratios. `week10_extreme_observation_audit.csv` records the source hours, census, and ratio checks. `week10_extreme_value_sensitivity.csv` gives the audit-driven sensitivity that excludes actual values equal to zero or above 300. It is not described as prespecified and does not replace the primary results.

The bed metadata came from Q2 2025. It is a later size proxy, not verified 2024 capacity.

## Reproducibility records

- Base seed: 202410
- Git commit at forecast generation: 7698b9706a0278d0292951957bc0f42d7759af0a
- Clean worktree at forecast generation: False
- Original benchmark checks: 35/35
- Code files hashed at forecast generation: 13

`week10_run_manifest.json` keeps the original forecast-run state. `week10_training_fit_manifest.json` keeps the later diagnostic snapshot, its runtime versions, and refit checks. These older manifests are not rewritten to pretend that today's reporting code generated the earlier forecasts.

`week10_reporting_manifest.json` separately records the current presentation-code hashes, the hashes of preserved result files, and generated figure/report hashes. Folder and results navigation are rebuilt by the report script. Existing CSV/manifest paths are kept so the full experiment still works.

Before an untouched confirmation, freeze and commit the analysis code, save settings/seeds and data hashes, and run on an independent period. The current worktree is not represented as clean.

## Benchmark validation checks

| check | passed |
| --- | --- |
| exactly_15_primary_facilities | 1 |
| exactly_5_small_facilities | 1 |
| exactly_5_medium_facilities | 1 |
| exactly_5_large_facilities | 1 |
| selection_input_max_date_is_sep30 | 1 |
| raw_selection_rows_end_by_sep30 | 1 |
| selected_census_positive_all_jan_sep_days | 1 |
| selected_cna_valid_all_jan_sep_days | 1 |
| q4_availability_checked_only_after_selection | 1 |
| evaluated_facilities_are_selected_subset | 1 |
| evaluated_set_matches_postselection_q4_availability | 1 |
| prediction_facilities_match_postselection_q4_complete_set | 1 |
| development_ends_before_retrospective_evaluation | 1 |
| no_development_evaluation_overlap | 1 |
| validation_within_development | 1 |
| predictions_only_q4_targets | 1 |
| origins_never_after_target | 1 |
| horizons_are_1_to_10 | 1 |
| exactly_10_horizons_per_origin_model | 1 |
| target_date_matches_declared_horizon | 1 |
| no_incomplete_future_labels | 1 |
| all_values_finite | 1 |
| output_rows_unique | 1 |
| all_expected_models_present | 1 |
| all_models_have_expected_origins | 1 |
| common_target_comparison_has_74_dates_per_horizon | 1 |
| common_target_date_set_is_oct10_to_dec22 | 1 |
| lag_model_recursive_mode_explicit | 1 |
| sarima_native_multistep_mode_explicit | 1 |
| h1_is_one_day_after_origin | 1 |
| hyperparameters_selected_on_jul_sep | 1 |
| hyperparameter_models_match_tunable_models | 1 |
| all_models_use_same_validation_objective | 1 |
| max_training_input_date_is_sep30 | 1 |
| seeds_recorded | 1 |
