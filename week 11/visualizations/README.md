# Week 11 results

Read the main report under `week 11/documents` first.

`audit/`: protocol, point-model lock, hashes and validation checks. `selection/`: every candidate score/failure, training-only rankings and final choices. `models/`: 120 fitted final models (load only trusted artifacts with the pinned runtime). `diagnostics/`: data audit, feature dictionary, development predictions and calibration quantiles. `predictions/`: new Q4 point forecasts and later assessed intervals. `metrics/`: MAE/MAPE, paired gains, coverage, width and MIS. `figures/`: main plots and a 30-plot facility appendix.

No old-week output is replaced. Point and interval evaluation dates differ and are labeled explicitly.

Reporting-only additions: `diagnostics/h1_period_metrics.csv` has 360 absolute H1 error cells from saved daily predictions; `report_diagnostics.json` records plotting choices and the measured band example. Figures 05-07 add the three period heatmaps, expanded ARX-MLP comparisons and a 90% band. `audit/report_diagnostics_checks.json` is the current reporting audit; `audit/validation_checks.json` retains the original full model audit and its historical hashes. Existing model artifacts, point predictions, intervals and original numerical metrics are unchanged.
