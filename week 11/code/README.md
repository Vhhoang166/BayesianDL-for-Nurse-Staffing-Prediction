# Week 11 code

This week uses the same 15 facilities and new shared-candidate-predictor experiments. It never edits earlier weeks. Install the pinned Python requirements in an isolated environment. Fitted joblib files should only be loaded from this trusted experiment, using the compatible runtime.

From the repository root, run these in order:

```
python3 "week 11/code/run_week11.py" prepare
python3 "week 11/code/run_week11.py" select --workers 3
python3 "week 11/code/run_week11.py" evaluate
python3 "week 11/code/run_week11.py" intervals
python3 "week 11/code/week11_plots.py" "week 11/visualizations"
python3 "week 11/code/build_week11_reports.py"
```

The prepared protocol, selection lock and saved predictions cannot be silently overwritten. For a new experiment, use a separate explicitly labeled output root with the same folder structure. Do not retune the completed retrospective run using its Q4 results.

`export_week11_pdf.cjs` prints the main HTML using Node, Playwright and local Chrome. The report builder removes cross-file hyperlinks from all generated documents. Main HTML and PDF have no hyperlinks to other files; figures are embedded. Appendix links only navigate within the appendix, so the documents do not depend on being uploaded to one folder. Public method-reference URLs in the technical report are kept. `validate_week11.py` audits the completed modelling run. Method code changes invalidate the modelling lock. The one recorded library-compatibility repair retains all original hashes and does not change fitted models or selection.

## Rebuild the diagnostics without fitting models

The completed experiment does not need to be run again. Use:

```
python3 "week 11/code/week11_report_diagnostics.py" "week 11/visualizations"
python3 "week 11/code/build_week11_reports.py"
node "week 11/code/export_week11_pdf.cjs" "week 11/documents/week11_main_report.html"
python3 "week 11/code/validate_week11_reports.py" --root .
```

The diagnostic module reads saved development, Q4 and interval predictions only. It writes 360 train/validation/Q4 H1 error cells, three same-scale absolute-MAE heatmaps, two expanded ARX-MLP comparisons and a facility 90% interval band. `week11_plots.py` also calls it when rebuilding all figures. No model fitting, feature selection or interval recalibration happens in either plotting script.

The original `audit/validation_checks.json` preserves the full modelling audit and the file hashes at that time. `audit/report_diagnostics_checks.json` records checks for this reporting revision. The report validator can also take `--baseline` with a hash snapshot saved before a revision; see `--snapshot` and `--help`.

Read the code walkthrough in `week 11/documents` for feature formulas, selection, future-covariate persistence, common dates, MAPE and interval scoring.
