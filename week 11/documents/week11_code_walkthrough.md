# Week 11 code walkthrough

## The order of work

The four run commands are `prepare`, `select`, `evaluate` and `intervals`. They must be used in that order. Reports read saved outputs only. Existing Weeks 10 and 10.5 are never edited.

## week11_features.py

`SOURCES` lists nine histories and exact CSV fields. `dictionary()` writes 90 feature definitions with units, formulas, windows, purpose and latest allowed input date. `vector(history)` sees only the supplied past prefix. `matrix(values)` builds training/validation rows with the target one day after the last input. `load_quarters()` loads only the requested quarters. Selection requests Q1-Q3; only evaluation requests Q4. `facility_array()` checks dates/targets, audits missing and zero values, and forward-fills from the past only. `source_hashes()` protects the older weeks.

## week11_models.py

`Prep` holds selected columns, fit-only medians, scaling and optional SARIMAX rank encoding. `rank_features()` uses training labels only: Spearman for ARX/SARIMAX, a small screening forest for RF, and mutual information for MLP. `recipes()` gives every family the same lag/subset-size options and canonical column order. `fit()` learns one candidate, with Q3 used only for MLP stopping checks. Chosen epoch counts are replayed in the final fit.

`Forecaster.validation()` uses one-step predictions from past filtered states, not smoothed or current-target-fitted estimates. `path()` receives only past observations. It writes predicted CNA into later rows and persists the last observed non-CNA values. `observe()` updates SARIMAX state with the next actual only after a complete forecast path. These operations do not refit model parameters. A library-specific one-row specification check is disabled during state updates; the already-fitted model structure and parameters stay unchanged.

## run_week11.py

`prepare()` writes protocol/config/data/source hashes, reuses the 15-facility cohort and audits Q1-Q3 sources. Q4 is only hashed, not loaded. `select_facility()` fits candidate models on Jan-Jun, evaluates Q3 H1, saves every score/failure, selects both input regimes and refits the chosen models on Jan-Sep. `select()` saves all 120 fitted models and a lock file. Changing method code or data invalidates the lock.

`evaluate()` checks those locks before loading Q4. It saves 44,550 forecasts, including three simple baselines. Model parameters stay fixed while daily observed histories update. `build_metrics()` saves all-origin and common-date MAE, RMSE and guarded MAPE. `intervals()` uses October residuals and later common November-December targets. It cannot overwrite a saved interval run silently.

## Figures, reports and checks

`week11_plots.py` builds the main comparisons, facility information-gain maps, interval plots and 30 appendix plots, then calls `week11_report_diagnostics.py`. That module reads saved predictions only to create the three absolute H1 MAE maps, period error table, expanded ARX-MLP plots and one measured 90% interval band. It never loads fitted models. `build_week11_reports.py` creates matching Markdown/HTML, case error tables, a navigable facility appendix, technical notes and this walkthrough. It strips cross-file hyperlinks from the generated documents and embeds figures in HTML. The appendix navigation stays within the appendix. `export_week11_pdf.cjs` prints the main HTML with supporting sections open; its link check provides another safeguard against cross-file actions. `validate_week11.py` is the full modelling audit. `validate_week11_reports.py` checks the reporting-only revision, including link-free main HTML/PDF and embedded figures. No reporting function retunes models.

## Reading a negative result

An expanded pipeline can be worse on Q4 even though its validation score was no worse, because the larger candidate search and a changed period can affect generalization. A source selected by the model does not prove it is useful by itself or causal. An interval is not called calibrated just because it was computed; measured coverage must be compared with its nominal level.
