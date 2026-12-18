# Week 9.5 Code Walkthrough

This document explains the current Week 9.5 implementation file by file and follows data from raw PBJ rows to final results.

## 1. How to run the pipeline

The entry point is:

```bash
sh "week 9.5/code/run_week9_5_early_warning.sh"
```

It executes, in order:

1. `run_week9_5_early_warning.py`
2. `early_warning_postprocess.py`
3. `interval_postprocess.py`
4. `calibration_cohort_sensitivity.py`
5. `week9_5_inference.py`
6. `reproducibility_audit.py`
7. `early_warning_plots.py`

The shell script sets a noninteractive Matplotlib backend and isolated cache directories so the run works reproducibly outside a desktop session.

## 2. Threshold configuration

### `staffing_thresholds.json`

This is the single threshold registry. No primary threshold is hard-coded in model code.

It contains:

- `fl_state_cna_benchmark_proxy`: primary CNA-only 120-minute endpoint.
- `cms_2024_na_benchmark_proxy`: secondary historical 147-minute endpoint.
- `florida_2024_cna_plus_natrn_sensitivity`: 120-minute CNA-plus-trainee definition.
- `cms_2024_rn_policy_benchmark_proxy`: reserved for later RN robustness analysis.

Each record stores the source category, analysis category, measurement alignment, source URL, status, date scope, and interpretation note.

The primary record explicitly says the outcome is a research proxy and not a legal-compliance determination. Its notes explain why `Hrs_NAtrn` can be relevant and why `Hrs_MedAide` is excluded.

### `thresholds.py`

`StaffingThreshold` is an immutable dataclass matching the JSON schema.

`load_thresholds()` validates schema version and unique IDs.

`primary_threshold()` requires exactly one primary record for the requested outcome. The main runner requests `CNA minutes per resident-day`, so the 120-minute definition is selected centrally.

## 3. Main training and daily prediction runner

### `run_week9_5_early_warning.py`

This file performs the largest part of the analysis.

### 3.1 Global chronology

Constants define:

- Seed: 42
- Maximum horizon: 7
- Q4 development dates: October 1–December 31, 2024
- Retrospective dates: April 1–May 31, 2025

The code reuses the Week 9 cohort, feature, and similarity artifacts rather than recreating peer groups using 2025 outcomes.

### 3.2 Input integrity

`sha256()` hashes files in streaming chunks.

`git_info()` records the current commit, whether the worktree is dirty, and how many paths are changed.

`load_cna_frame()` parses PBJ dates and calculates both:

```text
cna_minutes = 60 × Hrs_CNA / MDScensus
cna_plus_natrn_minutes = 60 × (Hrs_CNA + Hrs_NAtrn) / MDScensus
```

It never adds `Hrs_MedAide`.

### 3.3 Evaluation series

`EvaluationSeries` stores a facility ID, its Jan–Jun normalization parameters, standardized prehistory, and raw evaluation outcomes.

`q4_series()` uses each facility's Jan–Sep prehistory and raw Q4 values.

`build_retro_series()` concatenates 2024 and Q1 2025 as prehistory, ending March 31, then uses April–May Q2 rows as evaluation outcomes.

`observed_history()` implements rolling origin. At each origin, it includes only observations already available. Missing prior evaluation values are carried forward from the last known standardized value. No future evaluation outcome enters the feature history.

### 3.4 Generative forecasting rows

`regression_rows()` recursively predicts horizons 1–7. Each output row records:

- Forecast origin and date
- Horizon
- Current staffing and current threshold status
- Actual future staffing
- Predictive mean and standard deviation
- Event probability
- Expected shortfall below 120 minutes

For Bayesian Ridge and the last-layer MLP, risk and expected shortfall use their Gaussian posterior-predictive mean and variance.

For the full BNN, `predict_staffing_risk()` integrates these quantities over 100 posterior weight draws and each draw's aleatoric variance. It does not collapse weight uncertainty before computing risk.

### 3.5 Event classifiers

`classifier_feature()` extends the shared 11 forecasting features with:

- Horizon scaled by seven
- Threshold relative to the target facility's training mean and standard deviation
- Facility training mean
- Facility training standard deviation

`classifier_training_design()` creates Jan–Jun daily event labels at horizons 1–7.

`classifier_design()` creates Q4 and 2025 feature rows and carries the known current staffing state into every row.

`classifier_rows()` obtains risk predictions from the pooled logistic and random-forest classifiers.

### 3.6 Transition baseline

`fit_transition_risk_baseline()` in `probabilistic_baselines.py` estimates, using Jan–Jun data only:

```text
P(future event at horizon h | current state safe/deficient)
```

Laplace smoothing prevents exact probabilities of zero or one.

`transition_rows()` applies this two-state, horizon-specific table at each evaluation origin. It is deliberately simple and acts as the Brier Skill Score reference.

### 3.7 Direct onset training

`onset_training_design()` filters Jan–Jun origins to those currently at or above 120 minutes. Its label is one if any of the next seven days is below 120.

`onset_evaluation_design()` applies the same rule in Q4 and 2025. It also requires all seven future staffing values to be observed.

The code fits:

- Direct seven-day logistic classifier
- Direct seven-day random forest
- Constant safe-origin onset-prevalence baseline

These raw predictions are written before postprocessing to `direct_onset_predictions_raw.csv.gz`.

### 3.8 Training data and peers

`training_arrays()` creates the common 11-feature supervised matrices for each of 673 eligible 2024 facilities and a pooled matrix.

`nearest_neighbors()` reads the frozen Jul–Sep 2024 composite distance matrix and facility order, then selects the ten nearest other facilities for every target. It never uses Q4 or 2025 outcomes to define peers.

The main runner evaluates a 64-facility Q4 development portfolio and the 667-facility Week 9 statewide retrospective cohort.

### 3.9 Models fitted in the main runner

The runner fits one statewide all-facility Bayesian Ridge and one statewide neural model of each type. It also fits 667 local Bayesian Ridge models and 667 target-plus-kNN-10 models.

The eight daily methods are:

```text
Facility-only Bayesian Ridge
All-facility Bayesian Ridge
kNN-10 Bayesian Ridge
Bayesian last-layer MLP
Full variational Bayesian MLP
Pooled logistic event classifier
Pooled RF event classifier
Current-state transition baseline
```

### 3.10 Complete-origin filtering

After all raw rows are built, the code identifies facility-origin groups with exactly seven observed future labels. Every method is restricted to those origins. This ensures fair paired comparisons and makes the audit statement “seven horizons exactly once” executable rather than documentary.

### 3.11 Q4 probability calibration

`apply_q4_calibration()` loops over method and horizon. It fits a Platt calibrator on Q4 labels only, applies it to both periods, and selects a Q4 maximum-Youden alert cutoff.

The 2025 outcomes are not used to refit either component.

### 3.12 Metrics and Brier skill

`score_probability_table()` calculates raw Q4/2025 metrics and calibrated 2025 metrics for overall H1–H7, H1, H3, and H7.

The runner joins each method to the transition baseline and calculates:

```text
Brier Skill Score = 1 − model Brier / transition-baseline Brier
```

`facility_summary()` separately aggregates Brier score and expected shortfall by facility and method.

### 3.13 Prevalence sensitivity

The runner calculates CNA-only prevalence at 100, 110, 120, 130, and 147 minutes, then calculates CNA-plus-trainee prevalence at 120 and 147 minutes. Outcome definitions are saved explicitly on every row.

### 3.14 Run manifest

`run_config.json` contains:

- Exact chronology
- Threshold record and endpoint definition
- Model list and neural training summaries
- Seed and package versions
- Git state
- Raw PBJ file hashes
- Threshold JSON hash
- Peer matrix hash
- Facility order hash
- Week 9 target-cohort hash
- Week 9.5 cohort hash

## 4. Probabilistic baseline implementations

### `probabilistic_baselines.py`

`BayesianRidgeDistribution` standardizes features, fits scikit-learn Bayesian Ridge, and returns posterior-predictive mean and standard deviation.

`EventClassifier` gives logistic and RF a common probability interface and handles a degenerate one-class training set with a smoothed constant probability.

`fit_logistic_event_classifier()` standardizes features and fits fixed `C=1.0` logistic regression.

`fit_random_forest_event_classifier()` uses 200 trees, depth 10, minimum leaf size 10, square-root feature sampling, and seed 42.

`TransitionRiskBaseline` stores the training-only state/horizon probability table.

## 5. Corrected Bayesian last-layer MLP

### `bayesian_mlp.py`

The architecture is 32 and 16 ReLU hidden units followed by a Bayesian Ridge head.

The fitting procedure is now:

1. Reserve the final 28 Jan–Jun days as an internal chronological stopping set.
2. Train one epoch at a time and select the epoch with minimum stopping-set MSE.
3. Fit a fresh scaler on all Jan–Jun rows.
4. Initialize a fresh MLP with the same seed.
5. Train it on all Jan–Jun rows for exactly the selected epoch count.
6. Freeze the two hidden layers.
7. Generate hidden features for all Jan–Jun rows.
8. Fit a Bayesian Ridge output head on all rows.

This is a training-only refit and does not use 2025 results.

## 6. Full variational Bayesian MLP

### `variational_bnn.py`

The fixed architecture is:

```text
11 inputs
→ Bayesian linear 32
→ ReLU
→ Bayesian linear 16
→ ReLU
→ Bayesian linear 2
→ predictive mean and log aleatoric SD
```

Every weight and bias has a diagonal Gaussian posterior parameterized by `mu` and `rho`, where standard deviation is `softplus(rho)`.

Training minimizes sampled Gaussian negative log likelihood plus the analytic normal-prior KL gradient using Adam. It uses all Jan–Jun rows, 24 epochs, batch size 512, and no architecture search.

After fitting, 100 reproducible posterior weight samples are cached for daily prediction. `predict_components()` performs vectorized forward passes across those samples. `predict_staffing_risk()` integrates:

- Predictive staffing mean and variance
- Probability of staffing below the threshold
- Expected minutes of shortfall

The predictive intervals are subsequently Q4 residual-calibrated in the same way as other regression models.

The model also exposes `draw_weight_samples()` for nested Monte Carlo checks and `sample_predictive_step()` for one-to-one posterior trajectory simulation. Training saves epoch-level mean NLL, KL divergence, and negative ELBO, plus layer-level posterior-SD summaries.

## 7. Probability and alert utilities

### `posterior_prediction.py`

`gaussian_deficiency_risk()` computes normal-CDF event probability and the closed-form expected shortfall for Gaussian regression models.

### `risk_calibration.py`

This file fits one-dimensional Platt calibrators and selects Youden-J cutoffs. It also contains identity fallbacks when calibration cannot be estimated safely.

### `risk_metrics.py`

This file provides:

- Brier score
- Log loss
- AUROC
- AUPRC
- 10-bin expected calibration error
- Reliability-bin tables
- Sensitivity, specificity, precision, false-alarm rate, and F1

## 8. Origin-level postprocessing

### `early_warning_postprocess.py`

`horizon_union_scores()` combines daily raw risks as:

```text
1 − product(1 − p_h), h=1,…,7
```

It labels this explicitly as a conditional-independence approximation.

The code then creates two branches.

### Secondary persistent-risk branch

All complete origins are retained and the target is named `persistent_or_future_deficiency_within_7d`.

### Primary onset branch

Only origins with `current_below_threshold == 0` are retained. The horizon-union methods are combined with direct logistic, direct RF, and the constant onset baseline. Every method is calibrated and assigned a cutoff using Q4 only.

`true_onsets()` fixes the former boundary bug. It extracts the known state immediately before the evaluation period from `current_below_threshold` on the first origin, prepends it to the observed sequence, and counts only 0→1 transitions.

`true_onsets()` also records the most recent previous deficient day for each onset. `onset_lead_metrics()` starts the eligible alert window at the later of `T−7` and the day after that previous deficiency. It stops at `T−1`. The saved metrics are explicitly named `episode_specific_onset_detection_fraction` and `episode_specific_mean_lead_time_days`. This prevents an alert for an earlier episode from receiving credit for a later onset.

The same function separately marks a `full_warning_window` onset only when every calendar origin from `T−7` through `T−1` lies inside that method's evaluated origin range. It saves left-boundary, right-boundary, eligible-onset, detected-onset, detection-fraction, and lead-time fields while leaving the original all-onset fields unchanged. This makes boundary censoring visible instead of silently changing the denominator.

The postprocessor also reads the separate BNN trajectory output. The trajectory method enters Q4 calibration and primary-onset evaluation beside the direct and horizon-union methods, but its construction remains explicitly labeled.

## 9. Interval calibration

### `interval_postprocess.py`

For each regression method and horizon, Q4 standardized absolute errors are calculated:

```text
abs(actual − mean) / predicted SD
```

Finite-sample quantiles are saved for 80%, 90%, and 95% intervals. Evaluation reports both raw Gaussian and Q4 residual-conformal intervals using coverage, mean width, and interval score.

## 10. Facility-level inference

### `week9_5_inference.py`

The script first aggregates squared probability error to one Brier score per facility and method. It then executes the five prespecified paired comparisons.

For each daily and primary-onset comparison it reports:

- Mean candidate-minus-reference facility Brier difference
- 10,000-repetition facility bootstrap 95% interval
- Fraction of facilities improved
- Fraction tied
- Paired Wilcoxon statistic and p-value
- Holm-adjusted p-value

The bootstrap samples facilities, never individual rolling rows.

Primary-onset comparisons include direct logistic versus all-facility Bayesian Ridge, full BNN versus direct logistic, BNN trajectories versus direct logistic, pooled-logistic union versus all-facility Bayesian Ridge, and all-facility versus facility-only Bayesian Ridge.

The script also computes AUROC and AUPRC within each facility that contains both classes, then performs paired facility inference for full BNN versus all-facility Bayesian Ridge. This estimand is distinct from pooled statewide AUROC/AUPRC and prevents a pooled ranking difference from being described as a proven facility-wide improvement.

## 11. BNN diagnostics and posterior trajectories

`bnn_training_history.csv` records all 24 epochs with mean Gaussian NLL, analytic mean-field KL, and negative ELBO per training row.

`bnn_posterior_summary.csv` reports parameter counts and mean, median, and maximum posterior standard deviation for each Bayesian layer.

`bnn_monte_carlo_convergence.csv` evaluates nested 50, 100, and 200-draw estimates on the same fixed 2,048-row Q4 H1 subset. Production daily prediction uses 100 draws because its mean absolute risk difference from 200 draws is below 0.001 in this check.

`bnn_trajectory_rows()` runs 200 trajectories for every complete safe origin. Each trajectory uses one posterior weight draw and its own sampled future staffing path. At each horizon, sampled staffing is appended to that trajectory's lag history before the next feature vector is built. Outputs include:

- Any threshold crossing within seven days
- First-crossing probability for each day H1–H7
- Expected minimum staffing
- Expected cumulative shortfall
- Expected first-passage day conditional on crossing

This experiment propagates future-lag uncertainty and does not use `1 − product(1 − p_h)`.

## 12. Calibration-cohort sensitivity

### `calibration_cohort_sensitivity.py`

This script refits the deterministic pooled Bayesian Ridge and direct logistic models from Jan–Jun, constructs Q4 calibration rows for all 673 eligible facilities, and compares them with the primary 64-facility calibration rule on the same frozen 2025 predictions.

It reports probability metrics, interval coverage/width/score, alert performance, and direct-onset metrics. The output is labeled sensitivity throughout. It does not replace the primary calibration or select a rule from 2025 results.

## 13. Reproducibility audit

### `reproducibility_audit.py`

This script reloads final outputs and verifies actual state rather than relying on hard-coded declarations. Checks include:

- Q4 dates precede 2025 dates
- Every calibrator and cutoff is labeled Q4
- Exactly seven unique horizons occur per facility-origin-method
- Every evaluated origin has seven observed labels
- Every origin has a known current/prior state
- Primary onset rows contain safe origins only
- Primary onset rows have seven observed future days
- Medication-aide exclusion is recorded
- Threshold, peer matrix, facility order, Week 9 cohort, and Week 9.5 cohort hashes recompute exactly

It also verifies BNN diagnostic completeness, nested draw counts, 200 trajectories per origin, first-crossing probability reconciliation, primary-onset inference, and the 673-facility calibration cohort. It checks the dual lead-time denominators: 2,466 all observed onsets and 2,003 onsets with a complete seven-day warning opportunity, partitioned into 246 left-boundary and 217 right-boundary exclusions. It merges these with the main-run checks and fails the pipeline if any check is false. The current run passes all 41 checks.

## 14. Figures

### `early_warning_plots.py`

The plot script reads final CSV outputs rather than recalculating models.

The facility example now matches the primary endpoint:

- The upper panel displays observed CNA staffing and the configured 120-minute benchmark.
- The lower panel displays the direct logistic probability of a new onset within seven days.
- The frozen Q4 alert cutoff is drawn explicitly.

The onset figures filter `new_onset_next_7_days` and use episode-specific detection and clean lead time. `week9_5_event_onset_lead_time.png` retains all observed onsets as a conservative boundary-censored analysis. `week9_5_event_onset_lead_time_full_window.png` reports the separate complete-warning-window sensitivity. Neither figure displays the old persistent-risk endpoint or cross-episode warning credit as incident early warning.

## 15. Historical archive and freeze state

The former 147-minute run was moved intact to `week 9.5/visualizations/archive_147_historical/`. Its three reports are in `week 9.5/documents/archive_147/`.

The new analysis is complete and reproducible, but the repository is not yet clean. Existing Week 8 and Week 9 user changes coexist with Week 9.5. No broad Git commit or Q3 2025 construction was performed, because an untouched confirmation run should begin only after the exact commit scope is reviewed and frozen.
