# Week 9.5 code walkthrough

## Purpose

This document explains everything implemented in `week 9.5/code`: what every file does, how data move through the pipeline, how the models are trained, how leakage is prevented, how risk and alerts are calculated, what the outputs mean, and how to rerun or safely extend the work.

Week 9.5 converts the Week 9 point-forecasting project into a probabilistic early-warning prototype for low CNA staffing. It does not replace Week 9. It builds on Week 9’s cohort rules, feature engineering, similarity matrix, and rolling-origin framework.

## 1. Code structure

```text
week 9.5/code/
├── staffing_thresholds.json
├── thresholds.py
├── early_warning_targets.py
├── probabilistic_baselines.py
├── bayesian_mlp.py
├── posterior_prediction.py
├── risk_calibration.py
├── risk_metrics.py
├── run_week9_5_early_warning.py
├── early_warning_postprocess.py
├── interval_postprocess.py
├── early_warning_plots.py
├── run_week9_5_early_warning.sh
└── requirements-week9_5.txt
```

The output directory is `week 9.5/visualizations/archive_147_historical/`.

The entire pipeline is started with:

```bash
"week 9.5/code/run_week9_5_early_warning.sh"
```

That shell script executes:

```text
run_week9_5_early_warning.py
        ↓
early_warning_postprocess.py
        ↓
interval_postprocess.py
        ↓
early_warning_plots.py
```

`set -eu` stops execution if an earlier stage fails, preventing later files from being built from incomplete results.

## 2. Dependencies and runtime setup

`requirements-week9_5.txt` records NumPy, pandas, SciPy, scikit-learn, and Matplotlib.

The shell runner sets:

```text
MPLCONFIGDIR
XDG_CACHE_HOME
MPLBACKEND=Agg
```

This gives Matplotlib writable cache locations and allows figure generation without a graphical desktop session.

## 3. Chronology and leakage control

| Stage | Dates | Use |
| --- | --- | --- |
| Model training | 2024-01-01 to 2024-06-30 | Regressors, classifiers, neural encoder |
| Peer construction | 2024-07-01 to 2024-09-30 | Frozen Week 9 similarity matrix and kNN-10 |
| Development | 2024-10-01 to 2024-12-31 | Probability calibration, interval calibration, alert cutoffs |
| Frozen retrospective evaluation | 2025-04-01 to 2025-05-31 | Evaluation only |

The 2025 outcomes are never used to fit models, select peers, train or early-stop the neural encoder, fit probability calibration, select alert cutoffs, or calculate interval multipliers.

The 2025 period remains retrospective because it was inspected during earlier project work. It is not an untouched confirmation period.

## 4. Week 9 code and data reused by Week 9.5

Week 9.5 imports these Week 9 components:

- `ValidationConfig` for established dates and cohort rules;
- `load_pbj_2024` for PBJ loading and CNA outcome calculation;
- `build_development_cohort` for 2024 eligibility;
- `align_facilities` for aligned series and facility normalization;
- `select_portfolio` for the 64-facility development sample;
- `make_features` for lag, rolling, calendar, and trend features;
- `supervised_arrays` for supervised training arrays.

Week 9.5 also loads the frozen Jul-Sep 2024 Week 9 similarity artifacts:

```text
week 9/visualizations/rolling_origin_2024/similarity_matrices/
    cna_jul_sep_2024_composite.npy
    facility_order.csv
```

Peers are therefore never created from 2025 outcomes.

## 5. Threshold configuration

### `staffing_thresholds.json`

This is the single threshold source. Each record stores:

- a unique ID;
- outcome and units;
- threshold in minutes per resident-day;
- source HPRD value and staffing category;
- analysis staffing category;
- measurement-alignment status;
- dates and primary status;
- policy and legal-context sources;
- limitation notes.

The primary CNA proxy is calculated as:

```text
2.45 hours × 60 = 147 minutes per resident-day
```

The JSON explicitly states that the source category is broader nurse-aide staffing while the analysis uses only `Hrs_CNA`. It also prevents the project from describing the value as a currently enforceable requirement.

The RN 33-minute record is stored for future robustness work but is not primary.

### `thresholds.py`

`StaffingThreshold` is a frozen dataclass mirroring the JSON schema.

`load_thresholds(path)` validates schema version 1, converts records to dataclasses, and rejects duplicate IDs.

`primary_threshold(path, outcome)` requires exactly one primary threshold for an outcome. It raises an error rather than silently choosing among missing or duplicated primary records.

## 6. Event-label helpers

### `early_warning_targets.py`

`add_event_labels` adds the threshold and an event indicator defined as:

```text
actual staffing < threshold
```

Missing outcomes remain missing.

`prevalence_summary` calculates observation counts, event prevalence, facilities with any event, facility-level event fraction, and median facility event rate.

`origin_event_targets` collapses H1-H7 labels into `any_below_threshold_next_7_days`.

The current main runner performs an equivalent grouping directly, so `origin_event_targets` is a reusable helper rather than an active call in the main execution path.

## 7. Feature representation and normalization

The inherited Week 9 feature vector contains:

```text
lag1, lag2, lag7, lag14
rolling7_mean, rolling14_mean, rolling7_std
is_weekend
day-of-week sine and cosine
trend
```

Each facility is normalized using only its Jan-Jun 2024 mean and standard deviation:

```text
z = (staffing - facility training mean) / facility training standard deviation
```

This lets pooled models learn shared temporal behavior without assuming every facility has the same staffing level.

Direct classifiers receive four more context fields:

```text
horizon / 7
(threshold - facility mean) / facility std
facility mean / 100
facility std / 100
```

The normalized threshold tells a pooled classifier where 147 raw minutes lie relative to each facility’s historical level.

## 8. Probabilistic baselines

### `probabilistic_baselines.py`

#### Bayesian Ridge distributions

`BayesianRidgeDistribution` stores a `StandardScaler` and scikit-learn `BayesianRidge` model.

`predict_distribution(x)` returns predictive mean and standard deviation using `return_std=True`. Standard deviation is floored at `1e-6` to avoid zero-variance calculations.

`fit_bayesian_ridge_distribution` is used for:

- one facility-only model per target;
- one all-facility pooled model;
- one target-specific kNN-10 model trained on target plus peers.

#### Logistic classifier

`fit_logistic_event_classifier` standardizes its inputs and fits logistic regression with `C=1.0`, `max_iter=500`, and seed 42.

#### Random-forest classifier

`fit_random_forest_event_classifier` fits 200 trees with maximum depth 10, minimum leaf size 10, square-root feature sampling, and seed 42.

#### Single-class fallback

If a training set contains only one event class, the wrapper returns the Laplace-smoothed constant probability:

```text
(events + 1) / (observations + 2)
```

All probabilities are clipped to `[1e-6, 1 - 1e-6]` so log loss remains finite.

## 9. Bayesian neural prototype

### `bayesian_mlp.py`

The model is a Bayesian **last-layer** MLP:

```text
11 input features
      ↓
32-unit ReLU layer
      ↓
16-unit ReLU layer
      ↓
Bayesian Ridge output head
      ↓
predictive mean and standard deviation
```

It is not a full variational neural network because the hidden-layer weights are deterministic.

`fit_bayesian_last_layer_mlp`:

1. reserves the final 28 training days for training-only early stopping;
2. fits the input scaler on earlier Jan-Jun rows;
3. trains the MLP one epoch at a time with `partial_fit` and `shuffle=False`;
4. measures standardized MSE on the last 28 training days;
5. deep-copies the best weights and intercepts;
6. stops after 12 non-improving epochs or 80 maximum;
7. removes the deterministic output layer;
8. creates the 16-dimensional hidden representation for all Jan-Jun rows;
9. fits Bayesian Ridge as the final probabilistic head.

The completed run found the best encoder at epoch 32 and stopped after 44 epochs. The Bayesian head used 113,064 supervised rows.

`hidden_features` manually applies the saved scaler and ReLU transformations. `predict_distribution` obtains posterior-predictive mean and standard deviation from the Bayesian head.

## 10. Risk probability, posterior draws, and severity

### `posterior_prediction.py`

For a Gaussian future staffing distribution:

```text
Y ~ Normal(μ, σ²)
```

`gaussian_deficiency_risk` calculates:

```text
P(Y < T) = Φ((T - μ) / σ)
```

It also calculates expected shortfall:

```text
E[max(T - Y, 0)]
= (T - μ) Φ(z) + σ φ(z)
```

where `z = (T - μ) / σ`.

Expected shortfall measures anticipated deficiency severity in CNA minutes per resident-day.

`posterior_samples` can draw any requested number of Gaussian predictive samples. The current main runner uses the exact analytic formulas instead of saving hundreds of draws for each of 1.77 million prediction rows. The sampling helper remains available for future scenario plots or trajectory simulation.

## 11. Main orchestration

### `run_week9_5_early_warning.py`

This is the main model-fitting and daily-risk script.

`EvaluationSeries` stores facility ID, Jan-Jun mean and standard deviation, normalized pre-evaluation history, and raw evaluation outcomes.

`sha256` hashes input files in 1 MB chunks. `git_info` records commit, dirty-worktree status, and changed-path count.

`load_cna_frame` parses dates and calculates:

```text
CNA minutes per resident-day = 60 × Hrs_CNA / MDScensus
```

Rows with non-positive census receive a missing outcome.

`interpolate` linearly fills pre-evaluation history in both directions and raises an error if missing values remain.

`build_retro_series` combines 2024 and Q1 2025 history through March 31, then loads April-May 2025 as outcomes. Model coefficients still come only from Jan-Jun 2024; later observed history is used to form rolling lag features.

`q4_series` converts Week 9 facility objects to the simpler Week 9.5 structure, with history ending September 30 and Q4 held as outcomes.

### Rolling history

`observed_history` includes only information known before the origin. Already-observed evaluation values are appended. If an already-observed value is missing, the last known normalized value is carried forward. Future values are never inserted.

### Recursive probabilistic regression

`regression_rows` loops over every origin and H1-H7. For each horizon it:

1. builds lag/calendar/trend features;
2. obtains normalized predictive mean and standard deviation;
3. converts them to raw CNA minutes;
4. floors the mean at zero and standard deviation at `1e-6`;
5. computes raw deficiency probability and expected shortfall;
6. saves the prediction row;
7. appends the predicted normalized mean before forecasting the next horizon.

Appending the prediction makes H2-H7 recursive without using future actual staffing.

### Direct classifiers

`classifier_training_design` constructs Jan-Jun labels for horizons 1-7. `classifier_design` builds the matching Q4 and 2025 matrices.

The direct classifiers use the history available at the origin and an explicit horizon feature. They do not recursively insert predicted staffing.

`classifier_rows` uses the common output schema but deliberately leaves `predicted_mean`, `predicted_std`, and expected shortfall missing because direct classifiers do not define a staffing distribution.

### Training arrays and peers

`training_arrays` returns facility-specific arrays plus pooled statewide arrays and dates.

`nearest_neighbors` loads the frozen Week 9 composite matrix, sorts each facility’s distance row, removes the target, and selects ten peers. Exact IDs and ranks are saved to `peer_memberships.csv.gz`.

### Q4 calibration

`apply_q4_calibration` works separately by method and horizon. It fits Platt calibration on Q4, applies it to all periods, selects a Q4 alert cutoff, and saves coefficients and cutoffs. No 2025 outcome is used.

### Complete `main()` sequence

`main()`:

1. loads the primary CNA threshold;
2. loads 2024 PBJ data;
3. rebuilds the 2024 cohort and verifies 673 eligible facilities;
4. selects 64 Q4 development targets;
5. loads 667 retrospective targets;
6. builds Q4 and 2025 series;
7. creates training arrays and kNN peers;
8. saves target and peer manifests;
9. fits all-facility Bayesian Ridge;
10. fits the Bayesian last-layer MLP;
11. fits pooled logistic and RF classifiers;
12. fits local and kNN Bayesian Ridge models;
13. produces rolling predictions for six methods;
14. adds observed event labels;
15. calibrates probabilities and freezes alert cutoffs on Q4;
16. calculates metrics, prevalence, facility summaries, and expected shortfall;
17. runs eleven validation checks;
18. saves all outputs, settings, hashes, and versions.

## 12. Probability calibration and alert cutoffs

### `risk_calibration.py`

`PlattCalibrator` uses:

```text
logit(p_calibrated)
= coefficient × logit(p_raw) + intercept
```

`fit_platt_calibrator` fits nearly unregularized logistic regression on Q4. If Q4 contains only one class, it returns an identity calibrator.

`select_youden_cutoff` searches cutoffs from 0.01 to 0.99 and maximizes:

```text
Youden J = sensitivity + specificity - 1
```

Ties are resolved toward the cutoff closest to 0.5. A single-class target falls back to 0.5.

## 13. Probability and alert metrics

### `risk_metrics.py`

The main report groups results as overall H1-H7, H1, H3, and H7.

`calibration_bins` builds ten fixed risk bins and calculates mean predicted risk, observed event rate, and expected calibration error:

```text
ECE = Σ bin weight × |predicted risk - observed rate|
```

`probabilistic_metrics` calculates event prevalence, Brier score, log loss, AUROC, AUPRC, and ECE. AUROC/AUPRC remain missing when only one class exists.

`score_probability_table` applies those calculations by period, method, and horizon group.

`alert_metrics` calculates the confusion matrix, sensitivity, specificity, precision, false-alarm rate, and F1 score.

## 14. Any-event-in-next-seven-days processing

### `early_warning_postprocess.py`

`origin_scores` combines H1-H7 risk at each origin. The actual label is the maximum of the seven event labels.

The initial union probability is:

```text
P(any event) = 1 - ∏(1 - p_h)
```

This assumes conditional independence across horizons before calibration. The assumption is explicitly stored in the output. The combined risk is then recalibrated on Q4, and a separate Q4 any-seven-day cutoff is frozen.

`event_onset_leads` defines an onset when the current day is below threshold and the prior observed day was not. It searches the prior seven origin dates for alerts. Lead time is measured from the earliest qualifying alert to the onset.

The script reports event onsets, detected onsets, detection fraction, mean lead time, and median lead time. It updates `alert_metrics.csv` and writes origin-level risk predictions and metrics.

## 15. Predictive interval processing

### `interval_postprocess.py`

Only models with predictive mean and standard deviation enter this stage.

For Q4 it calculates:

```text
standardized absolute error
= |actual - predicted mean| / predicted standard deviation
```

For each method, horizon, and 80%/90%/95% level, it obtains a finite-sample quantile using:

```text
ceil((n + 1) × coverage)
```

The calibrated interval is:

```text
lower = max(0, mean - q × std)
upper = mean + q × std
```

The script evaluates raw Gaussian intervals and Q4 standardized-residual conformal intervals. Metrics are coverage, mean width, and interval score.

## 16. Figures

### `early_warning_plots.py`

This script reads saved results and does not refit models.

- `plot_prevalence` compares 120/130/140/147-minute event definitions.
- `plot_model_metrics` compares Brier score and AUPRC.
- `plot_calibration` plots observed versus predicted risk by bin.
- `plot_facility_timeline` shows actual staffing, H7 mean, interval, threshold, and risk.
- `plot_dashboard` compares H1/H3/H7 Brier and alert sensitivity.
- `plot_lead_time` compares onset detection and warning time.
- `plot_interval_calibration` compares nominal and observed interval coverage.

The example-facility function deterministically selects a facility with event prevalence nearest 50% among facilities between 20% and 80%. It selected facility 105961 and records that choice in `figure_metadata.txt`.

## 17. Validation checks

The runner verifies:

1. 64 Q4 targets;
2. 667 retrospective targets;
3. all horizons 1-7;
4. six methods;
5. bounded finite probabilities;
6. Q4-only probability calibration;
7. Q4-only alert selection;
8. one configured primary threshold;
9. no current-enforcement claim;
10. disclosure of the nurse-aide/CNA mismatch;
11. no 2025 outcome-driven selection.

Failure raises an error before successful completion is reported.

The verified run contains:

```text
1,771,938 daily prediction rows
253,134 origin-alert rows
6,670 peer-membership rows
731 cohort-stage rows
7 figures
11 passed checks
```

## 18. Output guide

### Core prediction and summary files

- `daily_risk_predictions.csv.gz`: H1-H7 staffing distributions, event risk, calibration, and shortfall.
- `facility_risk_summary.csv`: facility-level event rate, risk, Brier score, and shortfall.
- `event_prevalence.csv`: primary prevalence and threshold sensitivity.
- `expected_shortfall_metrics.csv`: predicted and observed severity summaries.

### Probability and alert files

- `probabilistic_model_metrics.csv`: Brier, log loss, AUROC, AUPRC, and ECE.
- `calibration_metrics.csv`: ten-bin calibration data.
- `q4_probability_calibrators.csv`: Platt parameters.
- `q4_frozen_alert_cutoffs.csv`: frozen horizon and any-seven-day cutoffs.
- `alert_metrics.csv`: alert and lead-time metrics.

### Origin-level files

- `early_warning_targets.csv.gz`: any-event labels by origin.
- `origin_early_warning_predictions.csv.gz`: raw/calibrated combined risk and alerts.
- `origin_early_warning_metrics.csv`: any-seven-day probability metrics.

### Interval files

- `q4_interval_scale_factors.csv`: Q4 standardized-residual quantiles.
- `predictive_interval_metrics.csv`: raw and calibrated coverage, width, and score.

### Reproducibility files

- `target_cohort.csv`: Q4 and 2025 targets with stage labels.
- `peer_memberships.csv.gz`: exact kNN-10 IDs and ranks.
- `run_config.json`: chronology, threshold, models, seed, versions, Git state, and hashes.
- `validation_checks.csv`: audit results.

## 19. Important limitations encoded or documented in the code

- The outcome is CNA-only while the policy source uses a broader nurse-aide category.
- At 147 minutes, the event is very common and behaves more like persistent-risk monitoring than rare-event detection.
- Generative models forecast recursively; direct classifiers use origin information and a horizon feature.
- Predictive standard deviation is conditional on recursively constructed mean features; full uncertainty is not propagated through future lags.
- The MLP is Bayesian only in the output layer.
- The raw any-seven-day union risk assumes horizon independence before Q4 calibration.
- Q4 is a development period, so its calibrated results are not an unbiased external test.
- The worktree is dirty, which blocks a formal untouched confirmation run.

## 20. Changing the threshold safely

Do not replace `147` throughout the Python code.

Instead:

1. edit `staffing_thresholds.json`;
2. retain exactly one primary record for the selected outcome;
3. update source and measurement-alignment notes;
4. rerun the full shell script;
5. inspect prevalence before interpreting model performance.

A threshold change affects classifier labels, observed events, Gaussian risks, expected shortfall, probability calibration, alert cutoffs, prevalence, and every risk metric.

## 21. Adding another model

A generative model should implement:

```python
predict_distribution(x) -> (mean, std)
```

Both values must be on the normalized target scale because `regression_rows` converts them to raw minutes.

After adding a model:

1. fit it on Jan-Jun 2024 only;
2. add it to the main method list;
3. add its plot color and short name;
4. update the expected method-count validation;
5. rerun probability, alert, interval, and figure stages;
6. do not tune it using 2025 outcomes.

A direct classifier should implement:

```python
predict_probability(x) -> probability array
```

It will not automatically provide staffing means, expected shortfall, or intervals.

## 22. Reproducing Week 9.5

From the repository root:

```bash
"week 9.5/code/run_week9_5_early_warning.sh"
```

Successful completion prints four messages:

```text
Week 9.5 probabilistic early-warning prototype complete.
Origin-level any-next-7-days alerts and lead-time metrics complete.
Q4-scaled predictive interval metrics complete.
Week 9.5 figures complete.
```

Syntax can be checked with:

```bash
python3 -m py_compile "week 9.5/code/"*.py
```

The most important files to inspect after rerunning are:

```text
week 9.5/visualizations/archive_147_historical/validation_checks.csv
week 9.5/visualizations/archive_147_historical/run_config.json
week 9.5/visualizations/archive_147_historical/probabilistic_model_metrics.csv
week 9.5/visualizations/archive_147_historical/origin_early_warning_metrics.csv
week 9.5/visualizations/archive_147_historical/predictive_interval_metrics.csv
```

## 23. Related documents and code

- [Week 9.5 main report](week9_5_main_report.pdf)
- [Week 9.5 comprehensive results analysis](week9_5_comprehensive_results_analysis.pdf)
- [Week 9.5 code directory](../../week%2010/code/)
- [Week 9.5 results directory](../../visualizations/archive_147_historical)
