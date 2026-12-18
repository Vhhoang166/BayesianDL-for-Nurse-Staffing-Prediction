# Week 11 technical report

## Status and provenance

This is a new retrospective experiment, not a rewrite of the Week 10/10.5 forecasts. The protocol was saved at 2026-10-16T04:22:18.457332+00:00. All point choices and 120 refits were locked at 2026-10-16T04:24:58.686867+00:00, before the new Q4 predictions. The original git commit was `7698b9706a0278d0292951957bc0f42d7759af0a`; dirty-tree status was `True`. Exact method, data, cohort and model hashes are saved. There are no peers: all models are single-facility.

An early development-only pass was stopped to canonicalize feature order. It never evaluated Q4. All delivered selections were rerun with sorted feature indices. Identical candidate feature sets and settings therefore use identical ordering and seeds across the two input regimes.

The first Q4 attempt stopped before writing results: statsmodels 0.14.5 treats every nonzero exogenous column in a one-row update as constant when a constant trend is present. The repair disables only repeated specification validation on `extend`. All 120 fitted-model hashes, chosen features, settings, epochs and seeds stayed unchanged. `compatibility_repair.json` retains the original protocol/freeze and links them to the repaired code hashes. No Q4 performance result was used for tuning, and no completed failed-attempt result file is represented as a valid run.

## Shared opportunity, different fitted approaches

All four families start with the same 90-name dictionary, identical raw source availability, 14-day warm-up and p candidates. Training-only ranking differs by family. Subset size, lag block and model settings are selected by Q3 H1 MAE. The expanded set includes the CNA-only candidates. This gives all families access to the sources, not identical final representations or selected inputs.

ARX is Ridge regression on explicit autoregressive lags plus chosen extras. SARIMAX is regression on the same type of shared vector with an MA(0/1), optionally seasonal-AR(1) error process. Native orders are (0,0,0), (0,0,1), and (0,0,1)x(1,0,0,7). This separates explicit CNA autoregression from error dynamics rather than duplicating the same AR lags inside the native order. It is a limited candidate grid, not an exhaustive SARIMAX search.

SARIMAX standardizes inputs and projects onto the training-design nonzero singular-vector span, threshold 1e-10 times max(first singular value,1). This removes exact/near-machine-precision dependencies without choosing new source variables. Final refit updates scaling and rank encoding on Jan-Sep but keeps the chosen raw feature list fixed. All families scale the outcome using their fitting sample. Input medians and scalers are fit only on that sample.

There were 2160 candidate entries and 116 rejections. Cache reuse means entry counts are not counts of distinct fitted objects. Nonconverged SARIMAX candidates are rejected. Final selected SARIMAX refits must converge within 500 iterations; there is no silent substitute model. Screening-forest importance can favor variable/correlated inputs, and mutual-information screening can be noisy with 168 training days. These are selection heuristics, not inferential feature importance.

The original main report examples were chosen after evaluation: the largest H1 improvement, largest H1 deterioration, and largest RF improvement. The diagnostics revision adds the requested expanded ARX-MLP comparisons for 105250 and 105631. The interval-band example is the lowest observed H1 90% coverage among expanded RF/MLP facility results. These are descriptive illustrations and never feed back into selection or fitting. All 15 facilities remain available in the appendix.

## Reporting-only diagnostics revision

No models were loaded, refit or retuned to add these diagnostics. `h1_period_metrics.csv` recomputes 360 facility/approach/input/period cells from saved daily predictions. Training uses 168 Jan-Jun fitted targets per cell, validation uses 92 Q3 one-step targets from the Jan-Jun fit, and Q4 uses the 88 common targets from the Jan-Sep refit. Three absolute-MAE heatmaps share one color range and ordering. Case tables and prediction-minus-actual biases come from these same rows. The candidate pool has 90 features, but only 24 of 60 expanded selections use a non-CNA source.

The original full model audit remains in `audit/validation_checks.json`; its hashes describe that earlier completed delivery, not the revised report files. A separate `audit/report_diagnostics_checks.json` checks the new diagnostics, unchanged scientific artifacts and current report figures. The main report has been edited for clearer wording. All generated Week 11 documents omit cross-file hyperlinks, so they do not depend on the reader's folder paths. Main and appendix HTML files embed their figures. Same-document appendix navigation and public method-reference URLs remain available. No external upload is performed by the build scripts.

## Forecast dates and unknown covariates

Origins run Sep 30-Dec 28, providing 90 complete three-day paths. Horizon-specific targets differ at the edges; primary metrics restrict every horizon to Oct 3-Dec 29, giving 88 common days. All-origin metrics are saved separately. Native SARIMAX advances one step at a time because later exogenous feature rows depend on earlier CNA predictions. A path extends with the predicted CNA and copied origin values for the other histories. Between origins, only observed data update the filtered state. Parameters do not refit in Q4.

MAPE is 100 times mean absolute percentage error only where actual > 1. Excluded counts are reported. MAE includes zero actuals. This cutoff was fixed before Q4 and is a numerical guard, not a staffing threshold.

## Interval assessment

Point models are fixed on Jan-Sep. Calibration uses Oct 3-31 target residuals, n=29 for each facility/model/horizon. At nominal levels 0.8, 0.9, 0.95, the finite-sample ranks are 24, 27 and 29. Quantiles are never silently clamped if n is insufficient. Assessment targets Nov 3-Dec 29 have origins no earlier than Oct 31, so all calibration targets are known at every assessed origin. Lower bounds are clipped to zero, upper bounds are point+q.

MIS = mean of width + (2/alpha)(lower-actual) when below lower + (2/alpha)(actual-upper) when above upper. Coverage, width and MIS are saved per facility, horizon and overall for all three levels. There is no marginal/conditional coverage guarantee asserted for these dependent series. [Oliveira et al., split conformal with non-exchangeable data](https://jmlr.org/papers/v25/23-1553.html) explains why dependence requires care; standard exchangeability-based conclusions cannot simply be assumed here.

## Implementation references

[statsmodels state-space extend](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAXResults.extend.html) describes filtering new observations without parameter refitting. Prefix-invariance checks verify batch Q3 filtering gives the same early predictions as a shorter prefix. [Scikit-learn mutual information](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) supports the MLP screening heuristic. [Scikit-learn forest-importance example](https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_importances.html) notes the limitations of impurity-based rankings. These references explain methods, not the empirical outcomes of this repository.

## Limits and next work

The control and expanded pipelines have different search sizes; paired gains include changes in selected settings as well as inputs. No separate resident-only/staffing-only ablation or causal interpretation is claimed. No Bayesian neural network, dropout, Monte Carlo or bootstrap uncertainty method is newly implemented. The finite calibration window and potential drift limit the interval results. No larger cohort, sharing experiment, real-time system or untouched confirmation is claimed.
