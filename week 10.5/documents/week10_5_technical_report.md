# Week 10.5 technical report

Week 10.5 rebuilds development diagnostics using settings already chosen in Week 10. It does not search for new settings, choose new MLP epochs or replace saved Q4 forecasts. The latest update changes the report order, case explanations, validation-choice comparison and appendix links only.

## What was checked

- 270 replay checks passed: 135 validation scores and 135 first-saved-Q4 predictions. Tolerances were 1e-6 absolute and 1e-7 relative.
- All 165 facility/model Q4 H1 MAEs match the saved Week 10 metrics within 1e-10 absolute error.
- The latest input date is before the target date for every record. Training remains an in-sample diagnostic; this date check does not make training an out-of-sample test.
- The original Week 10 code, reports and result hashes were unchanged by reconstruction and plotting.
- Fitting used PBJ ratios at their original precision, not rounded outcome CSVs.
- After the shared 14-day warm-up, training has 168 targets and validation 92. Q4 scoring has 74 targets; saved Q4 H1 plots have 83.
- SARIMA training values are one-step filtered predictions. During validation, actual values are appended with refit=False. Parameters stay fixed.
- Both raw and nonnegative development predictions are saved. Selection replay follows Week 10's original rule: raw for supervised models, nonnegative for SARIMA. There were 0 negative raw development predictions.

## How the case examples were chosen

The AR case has the largest winner-to-runner-up margin among Q4 H1 AR winners. The regularized-linear case has the largest AR-minus-best-Ridge/Lasso gap. The nonlinear case has the largest AR-minus-winner gap among Tree, RF, Boosting, RBF-SVR and MLP winners. The near-tie case has the smallest first-to-second Q4 H1 gap. The training-gap case has the largest minimum of validation/train and Q4/train error ratios among Tree, RF, Boosting and MLP.

These choices are retrospective examples, not deployment decisions or tests of cause. More than one case category can use the same facility.

## Validation choice versus Q4 winner

For each facility, choose the model with the lowest saved validation H1 MAE across all 11 models. Look up its saved Q4 H1 MAE, then subtract the lowest Q4 H1 MAE. The comparison uses Oct 10-Dec 22 for every model. It does not refit models or change predictions. Exact match is 1/15; the median extra MAE is 0.598597.

The model choice is a comparison made for this report from already-known validation scores. It was not a previously frozen deployment policy. We do not treat the observed Q4 winner as an independently selected baseline. Ties follow the saved metric row order. The half-minute example in the main report is a reading aid, not a validated operational threshold.

## Reproduce the reports and checks

Run `python3 "week 10.5/code/build_week10_5_reports.py"` from the repository root to rebuild the reports from saved results without fitting. Optional `--source-root` and `--output-root` arguments allow a separate output folder. Run `export_week10_5_pdf.cjs` to print the main HTML, with supporting sections open at the end. It records matching HTML and PDF hashes.

Run `python3 "week 10.5/code/validate_week10_5.py"` after export. It checks the source hashes, replay checks, all 495 H1 period MAEs, all 13,695 saved Q4 H1 predictions, report links, comparison values and matching PDF hashes.

For a full diagnostic replay, use `run_week10_5.py` and the original fitting versions: NumPy 2.3.4, pandas 2.3.3, scikit-learn 1.7.2 and statsmodels 0.14.5. Stop if replay scores do not match. `create_week10_5_figures.py` rebuilds figures from saved diagnostics without fitting.

## Reproducibility status

The original diagnostic run recorded git commit `7698b9706a0278d0292951957bc0f42d7759af0a` and dirty-tree status `True`. Current source hashes, per-facility seeds/settings, cohort and dates are saved in Results. The report revision updates the delivered report-code hashes, while retaining the earlier hash record. This was not a clean-commit confirmatory run.

## Next work, in order

Review diagnostics, compare a shared candidate input set, design interval calibration, then consider more facilities or sharing. No new predictors, common-input refitting experiment, calibrated intervals, new facilities, sharing model or untouched confirmation result is claimed here. The Q4 benchmark stays as the reference.
