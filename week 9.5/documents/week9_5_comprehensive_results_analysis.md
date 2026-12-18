# Week 9.5 Comprehensive Results and Figure Analysis

## 1. What changed in this revision

This revision rebuilds Week 9.5 around a genuine pre-deficiency prediction problem.

The previous analysis used CNA-only staffing below 147 minutes as the primary event and combined all origins, including facilities already below the threshold. It also treated the first evaluation day as if the previous state were safe. Those choices made the target common and partly measured persistence rather than early warning.

The corrected analysis makes five fundamental distinctions:

1. The primary research proxy is CNA-only staffing below 120 minutes per resident-day.
2. The 147-minute federal value is retained only as a historical sensitivity benchmark.
3. CNA-only and CNA-plus-trainee definitions are reported separately; medication-aide hours are excluded.
4. Persistent/current deficiency risk is separated from new-onset risk.
5. Primary early-warning evaluation includes only origins currently at or above 120 minutes.

## 2. Endpoint analysis

### 2.1 Daily prevalence

The primary daily event prevalence is 13.16% in Q4 2024 and 12.02% in Apr–May 2025. The lower prevalence is appropriate for an early-warning event and avoids the near-saturation seen at 147 minutes.

Threshold sensitivity is nonlinear:

| Threshold | Q4 2024 | Apr–May 2025 |
|---:|---:|---:|
| 100 minutes | 1.08% | 0.70% |
| 110 minutes | 2.88% | 2.53% |
| 120 minutes | 13.16% | 12.02% |
| 130 minutes | 42.72% | 40.28% |
| 147 minutes | 76.02% | 76.01% |

This sharp change is substantively important: a paper cannot treat 120 and 147 as interchangeable cutoffs.

### 2.2 Outcome-definition sensitivity

Adding `Hrs_NAtrn` while continuing to exclude `Hrs_MedAide` reduces prevalence:

| Definition | Threshold | Q4 2024 | Apr–May 2025 |
|---|---:|---:|---:|
| CNA-only | 120 | 13.16% | 12.02% |
| CNA + nurse aide in training | 120 | 11.16% | 9.40% |
| CNA-only | 147 | 76.02% | 76.01% |
| CNA + nurse aide in training | 147 | 75.43% | 75.30% |

The trainee category matters most near the state benchmark. It does not eliminate the measurement caveat because aggregate PBJ cannot verify whether the trainee hours meet Florida's duty restrictions.

### 2.3 Seven-day targets

There are two intentionally different origin-level targets:

- `persistent_or_future_deficiency_within_7d`: all complete origins; prevalence 33.63% in 2025.
- `new_onset_within_7_days`: safe origins only; prevalence 26.47% in 2025.

The latter is primary. It asks whether a currently safe facility crosses below the threshold during days 1–7.

## 3. Onset correction

For each facility, the onset algorithm now prepends the known immediately prior state from prehistory. September 30 is used before Q4 2024, and March 31 is used before April 2025. An event onset is counted only when the sequence contains an observed 0→1 transition.

The corrected primary-threshold onset counts are:

| Period | Known 0→1 onsets |
|---|---:|
| Q4 2024 | 449 |
| Apr–May 2025 | 2,466 |

These values should not be compared directly with the old 147-minute counts because the threshold changed. The important correction is that boundary cases are no longer automatically labeled as onsets.

## 4. Daily H1–H7 probability prediction

### 4.1 Main ranking

Across 256,795 complete 2025 facility-origin-horizon rows, the all-facility Bayesian Ridge has the lowest calibrated Brier score, 0.07384. The full BNN is close at 0.07433 and has the highest observed pooled AUROC and AUPRC.

The transition baseline Brier score is 0.09117. Therefore:

- All-facility Bayesian Ridge Brier skill: 19.00%.
- Full BNN Brier skill: 18.47%.
- Logistic classifier Brier skill: 17.33%.
- kNN-10 Bayesian Ridge Brier skill: 14.01%.
- Facility-only Bayesian Ridge Brier skill: −4.42%.

This makes the information-sharing result clearer than raw AUPRC alone. Facility-only estimation is not merely worse than pooled models; after Q4 calibration, it is also worse than a simple training-only transition baseline.

### 4.2 Neural-network interpretation

The corrected last-layer MLP improves substantially after calibration but remains behind pooled linear and tree baselines.

The full BNN changes the conclusion in a nuanced way:

- It does not lower Brier score below all-facility Bayesian Ridge.
- It has the highest observed pooled discrimination: AUROC 0.8945 and AUPRC 0.5933.
- Its Q4-to-2025 probability calibration is less stable: ECE 0.0392 versus 0.0103 for all-facility Bayesian Ridge.
- Its interval performance is strong after residual calibration.

This pooled ranking difference must not be described as a proven general improvement. Across the 399 facilities with both event classes, the mean within-facility BNN-minus-Bayesian-Ridge AUROC difference is −0.02398, with a 95% facility-bootstrap interval of [−0.03290, −0.01529]. The mean AUPRC difference is −0.00222 [−0.00770, +0.00361]. The BNN has the highest pooled observed metrics, but facility-level inference does not establish a broad discrimination advantage.

## 5. Direct new-onset prediction

The direct models use only information available at origin time and are trained on Jan–Jun safe origins labeled by whether a new deficiency occurs in days 1–7.

In 2025, the direct logistic model achieves:

- Brier score: 0.12475
- Log loss: 0.38779
- AUROC: 0.86958
- AUPRC: 0.70567
- ECE: 0.01274

It has the lowest observed Brier score and ECE and slightly improves on both horizon-union pooled logistic and horizon-union all-facility Bayesian Ridge. Facility-bootstrap inference shows that the direct-logistic minus all-facility-Bayesian-Ridge Brier difference is only −0.00063, with a 95% interval of [−0.00396, +0.00271]. Therefore, the observed advantage is not clearly established. The direct model remains the cleanest primary specification, while `1 − ∏(1 − p_h)` is a secondary generative approximation.

The direct RF is less accurate by Brier score (0.13208). The full BNN horizon union has Brier 0.13278. A new 200-trajectory simulation propagates posterior weight, aleatoric, and future-lag uncertainty and directly estimates first passage without the horizon-independence formula. Its Brier score is 0.13213. This improves slightly on the BNN horizon union but does not beat direct logistic.

## 6. Alert operating characteristics

All alert thresholds were selected in Q4 2024 by maximum Youden J and then frozen.

Selected 2025 examples:

| Method | Sensitivity | Specificity | Precision | False-alarm rate | Episode-specific detection | Mean clean lead |
|---|---:|---:|---:|---:|---:|---:|
| Direct 7-day logistic | 80.2% | 77.2% | 55.9% | 22.8% | 84.2% | 3.51 days |
| All-facility Bayesian Ridge union | 85.0% | 72.5% | 52.7% | 27.5% | 88.2% | 3.54 days |
| Full BNN union | 87.9% | 70.9% | 52.1% | 29.1% | 90.0% | 3.59 days |
| BNN posterior trajectories | 84.6% | 74.6% | 54.5% | 25.4% | 88.8% | 3.54 days |
| Last-layer MLP union | 40.0% | 93.3% | 68.4% | 6.7% | 57.1% | 2.82 days |

Row-level sensitivity and onset-level detection answer different questions. Sensitivity evaluates every safe origin. Episode-specific detection asks whether at least one alert occurred after the previous deficient episode ended and during the seven days before the new onset. This clean attribution prevents an alert for an earlier episode from being credited to a later one. The retired approximately 5.9-day figures used the broader window and overestimated warning time.

The all-onset denominator is conservative because origin predictions span March 31–May 24, whereas onsets span April 1–May 31. There are 246 left-boundary and 217 right-boundary onsets without a complete seven-day warning opportunity. The separate `full_warning_window` analysis retains 2,003 onsets:

| Method | All-onset detection | Full-window detection | All-onset mean lead | Full-window mean lead |
|---|---:|---:|---:|---:|
| All-facility Bayesian Ridge union | 88.2% | 94.2% | 3.54 | 3.58 |
| Direct seven-day logistic | 84.2% | 89.8% | 3.51 | 3.55 |
| BNN posterior trajectories | 88.8% | 94.9% | 3.54 | 3.59 |
| Full BNN horizon union | 90.0% | 95.9% | 3.59 | 3.63 |

Both views are reported. The all-onset result reflects the complete observed evaluation period, including limited warning opportunity at its boundaries; the full-window analysis isolates onsets for which all seven preceding origin dates were evaluable.

The Q4-selected cutoffs are research operating points, not clinical deployment thresholds. Real use would require a prespecified alert-budget or utility analysis.

## 7. Calibration analysis

The 2025 raw-to-calibrated Brier changes show why calibration must not be described as universally beneficial:

| Method | Raw Brier | Q4-Platt Brier | Direction |
|---|---:|---:|---|
| All-facility Bayesian Ridge | 0.07378 | 0.07384 | Slightly worse |
| Facility-only Bayesian Ridge | 0.12548 | 0.09520 | Much better |
| kNN-10 Bayesian Ridge | 0.08258 | 0.07840 | Better |
| Pooled logistic | 0.07677 | 0.07536 | Better |
| Pooled RF | 0.07906 | 0.07903 | Essentially unchanged |
| Last-layer MLP | 0.08696 | 0.08285 | Better |
| Full BNN | 0.08677 | 0.07433 | Much better |
| Transition baseline | 0.09042 | 0.09117 | Worse |

Correct wording:

> Q4 Platt calibration materially improves several miscalibrated models, especially local/kNN/neural models, but it does not uniformly improve models whose raw probabilities are already well scaled.

## 8. Prediction intervals

Intervals are calibrated using Q4 standardized absolute residual quantiles. They are evaluated at 80%, 90%, and 95% levels, with coverage, mean width, and interval score.

For H1/H3/H7 averaged together:

| Method | 90% coverage | Mean width | Mean interval score |
|---|---:|---:|---:|
| Full BNN | 91.02% | 35.18 | **44.10** |
| All-facility Bayesian Ridge | 92.47% | 37.32 | 45.06 |
| kNN-10 Bayesian Ridge | 90.64% | 37.75 | 48.48 |
| Last-layer MLP | 84.42% | 37.12 | 53.65 |
| Facility-only Bayesian Ridge | 85.92% | 46.27 | 69.98 |

The conformalized full BNN has the best width/coverage tradeoff by interval score. This is its clearest uncertainty result, but it must be attributed to the combined Bayesian-plus-conformal procedure. Raw 90% BNN coverage is 91.2% at H1, 86.0% at H3, and 77.8% at H7. Q4 residual-conformal calibration raises H7 coverage to 90.9%. Raw Bayesian posterior uncertainty becomes increasingly under-covered at longer horizons. Interval calibration remains documented in its dedicated coverage figure; the facility example is reserved for the primary new-onset probability endpoint.

## 9. Facility-level inference

The inference unit is the facility. Rolling rows are never independently bootstrapped.

All-facility Bayesian Ridge improves over facility-only Bayesian Ridge by a mean Brier difference of −0.02135, with a facility-bootstrap 95% CI of [−0.02658, −0.01646]; 71.7% of facilities improve.

kNN-10 shows a similar but smaller benefit: −0.01680 [−0.02174, −0.01211], with 70.6% improved.

Logistic versus all-facility Bayesian Ridge has a small positive difference, +0.00152, and is not significant after Holm correction by Wilcoxon (`p=0.104`).

The full BNN versus all-facility Bayesian Ridge has a mean difference of +0.00049 with a bootstrap interval [−0.00126, +0.00214]. Although the Wilcoxon test is significant because the paired distribution is highly asymmetric, the average-effect conclusion is no Brier improvement.

For the primary safe-origin endpoint, direct logistic versus all-facility Bayesian Ridge has a mean facility Brier difference of −0.00063 [−0.00396, +0.00271], with 60.5% of facilities favoring direct logistic and Holm-adjusted `p=0.127`. The correct conclusion is that direct logistic achieved the lowest observed Brier and ECE, not that it is definitively superior.

## 10. BNN diagnostics and trajectory experiment

The BNN now saves epoch-level mean Gaussian NLL, KL divergence, and negative ELBO per training row. Mean NLL declines from 0.5483 at epoch 1 to 0.2999 at epoch 24. Negative ELBO declines from 0.5780 to 0.3270. Training remained stable and continued improving through 24 epochs, with no late divergence. This is not described as full convergence.

Posterior standard deviations are summarized by layer:

| Layer | Mean posterior SD | Median | Maximum |
|---|---:|---:|---:|
| Bayesian Linear 11→32 | 0.02470 | 0.02419 | 0.03586 |
| Bayesian Linear 32→16 | 0.03031 | 0.02359 | 0.17690 |
| Bayesian output 16→2 | 0.01284 | 0.01239 | 0.02145 |

On a fixed 2,048-row Q4 H1 subset, nested Monte Carlo estimates are stable enough to use 100 draws for daily prediction:

| Draws | Brier | Mean absolute risk difference vs 200 |
|---:|---:|---:|
| 50 | 0.08126 | 0.00206 |
| 100 | 0.08091 | 0.00077 |
| 200 | 0.08081 | 0.00000 |

The separate trajectory experiment uses 200 simulations per origin. Each trajectory samples weights, samples staffing at day 1, appends that sampled value to its own lag history, and repeats through day 7. It produces any-crossing probability, first-crossing-day probabilities, expected minimum staffing, and cumulative expected shortfall. This removes the horizon-independence approximation for that BNN experiment. It remains a secondary analysis because its onset Brier does not beat direct logistic.

## 11. Calibration-cohort sensitivity

The primary calibration remains the preselected 64-facility stratified Q4 portfolio. A separate sensitivity fits calibration on all 673 eligible Q4 facilities without changing the primary rule.

| Model/metric | 64 Q4 facilities | All 673 Q4 facilities |
|---|---:|---:|
| All-facility BR 2025 Brier | 0.07384 | 0.07420 |
| All-facility BR 2025 ECE | 0.01030 | 0.01318 |
| Direct-logistic onset Brier | 0.12475 | 0.12483 |
| Direct-logistic onset ECE | 0.01274 | 0.00846 |

Interval coverage is also similar. For all-facility Bayesian Ridge H7 90% intervals, coverage is 92.44% after 64-facility calibration and 91.15% after all-673 calibration. Alert cutoffs differ more than probability scores, especially at H3, so operational thresholds remain calibration-cohort-sensitive. No rule is selected from the 2025 comparison.

## 12. Figure-by-figure interpretation

### `week9_5_event_prevalence_sensitivity.png`

Shows the steep dependence of prevalence on the threshold. The 120-minute endpoint creates a minority-event prediction problem; 147 minutes creates a majority-event problem.

### `week9_5_probabilistic_model_comparison.png`

Contrasts Brier score and AUPRC. It visually separates probability accuracy from ranking: all-facility Bayesian Ridge wins Brier, while the full BNN wins AUPRC.

### `week9_5_probability_calibration.png`

Shows Q4-calibrated 2025 reliability curves. All-facility Bayesian Ridge and pooled logistic stay closest to the diagonal. Neural methods retain visible transport miscalibration.

### `week9_5_facility_early_warning_example.png`

Matches the primary endpoint for deterministically selected facility 105416. The upper panel shows observed CNA staffing and the 120-minute benchmark. The lower panel shows the direct logistic probability of a new deficiency onset within seven days, conditional on the facility being safe at the origin, together with the frozen Q4 alert cutoff.

### `week9_5_early_warning_dashboard.png`

Shows how Brier score and alert sensitivity change from H1 to H3 to H7. Longer horizons increase uncertainty and expose model differences.

### `week9_5_event_onset_lead_time.png`

Uses the corrected safe-origin target, known prior-day state, and episode-specific attribution window for all 2,466 observed onsets. It is the conservative, boundary-censored result.

### `week9_5_event_onset_lead_time_full_window.png`

Repeats the onset analysis for the 2,003 onsets with a complete seven-day warning opportunity. It excludes 246 left-boundary and 217 right-boundary cases without replacing the conservative all-onset figure.

### `week9_5_predictive_interval_calibration.png`

Compares nominal and observed coverage. The full BNN, all-facility Bayesian Ridge, and kNN are close to nominal; the last-layer and facility-only models under-cover.

## 13. Output map

| Output | Meaning |
|---|---|
| `daily_risk_predictions.csv.gz` | H1–H7 staffing, risk, shortfall, current state, and labels |
| `origin_early_warning_predictions.csv.gz` | Primary safe-origin seven-day onset probabilities and alerts |
| `persistent_risk_predictions.csv.gz` | Secondary persistent-or-future seven-day monitoring target |
| `direct_onset_predictions_raw.csv.gz` | Direct logistic/RF and onset-prevalence predictions before Q4 calibration |
| `probabilistic_model_metrics.csv` | Daily Brier, skill, NLL, discrimination, and calibration |
| `origin_early_warning_metrics.csv` | Primary seven-day onset metrics |
| `persistent_risk_metrics.csv` | Secondary monitoring metrics |
| `predictive_interval_metrics.csv` | Coverage, width, and interval score |
| `facility_paired_inference.csv` | 10,000-repetition paired facility inference |
| `primary_onset_facility_paired_inference.csv` | Primary-endpoint paired facility inference |
| `facility_paired_discrimination_inference.csv` | Within-facility AUROC/AUPRC inference for BNN versus pooled Bayesian Ridge |
| `bnn_training_history.csv` | Epoch-level NLL, KL, and negative ELBO |
| `bnn_posterior_summary.csv` | Posterior-SD summaries by layer |
| `bnn_monte_carlo_convergence.csv` | Nested 50/100/200-draw convergence check |
| `bnn_trajectory_predictions_raw.csv.gz` | Recursive 200-trajectory first-passage experiment |
| `calibration_cohort_sensitivity_*.csv` | 64-versus-673 Q4 calibration sensitivity outputs |
| `true_event_onsets.csv` | Corrected known 0→1 transitions |
| `q4_probability_calibrators.csv` | Q4-only Platt parameters |
| `q4_frozen_alert_cutoffs.csv` | Q4-only frozen alert thresholds |
| `q4_interval_scale_factors.csv` | Q4 residual-conformal multipliers |
| `validation_checks.csv` | 41 executable audit checks |
| `run_config.json` | chronology, versions, seeds, definitions, and hashes |

## 14. Remaining limitations and next action

The current results are development plus retrospective validation, not confirmation. This study evaluates a retrospective early-warning framework assuming daily staffing observations are available at the forecast origin; operational deployment would require sufficiently timely staffing-data access.

Week 9.5 model development stops here. No Transformer, LSTM, attention model, or additional BNN architecture is added. The closest safe next action is to create a clean, deliberately scoped Git commit after reviewing the mixed Week 8–10 worktree. Only then should the project-specific Florida Q3 2025 dataset be built, hashed without inspecting outcomes, and evaluated exactly once using the frozen configuration.
