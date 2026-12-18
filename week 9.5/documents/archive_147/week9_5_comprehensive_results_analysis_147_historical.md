# Week 9.5 comprehensive output and figure analysis

## 1. Purpose and status

This document explains every major Week 9.5 output and what the results do and do not support. Week 9.5 is a retrospective probabilistic early-warning prototype. It is not the untouched confirmation study.

The primary outcome label is standardized as **CNA minutes per resident-day**. The configured 147-minute event threshold is a policy-benchmark proxy and is not an enforceable-regulation claim.

## 2. Data flow

The pipeline follows this chronology:

```text
Jan-Jun 2024 model fitting
        ↓
Jul-Sep 2024 kNN peer construction
        ↓
Q4 2024 probability, interval, and alert calibration
        ↓
frozen Apr-May 2025 statewide retrospective evaluation
```

The Q4 development portfolio contains 64 facilities selected before Q4 outcomes. The statewide retrospective target cohort contains 667 facilities. All six methods produce horizons 1 through 7 at daily rolling origins.

## 3. Threshold module and event prevalence

The threshold configuration is stored in `week 9.5/code/staffing_thresholds.json`. It records the outcome, units, source staffing category, analysis staffing category, policy source, current legal context, dates, and limitation notes.

The threshold-sensitivity analysis shows that the early-warning problem changes dramatically with the cutoff:

| Threshold | Q4 2024 prevalence | Apr-May 2025 prevalence |
| ---: | ---: | ---: |
| 120 minutes | 13.2% | 12.0% |
| 130 minutes | 42.7% | 40.3% |
| 140 minutes | 66.0% | 64.9% |
| 147 minutes | 76.0% | 76.0% |

This is the most important Week 9.5 diagnostic. At 147 minutes, “deficiency” is not rare. The any-event-in-next-seven-days prevalence rises to 88.2%. Metrics such as accuracy or precision would therefore look strong even for weak models, which is why Week 9.5 emphasizes Brier score, log loss, calibration, AUROC, and AUPRC.

## 4. Model definitions

### 4.1 Bayesian Ridge distributions

Three Bayesian Ridge variants return a posterior-predictive mean and standard deviation:

- facility-only;
- all-facility normalized pooling;
- kNN-10 normalized pooling using the frozen 2024 similarity matrix.

For a threshold \(T\), predicted mean \(\mu\), and predicted standard deviation \(\sigma\), the raw deficiency probability is:

```text
P(Y < T) = Φ((T - μ) / σ)
```

Expected shortfall is:

```text
E[max(T - Y, 0)]
```

This gives both risk and predicted severity.

### 4.2 Direct classifiers

The pooled logistic and random-forest classifiers predict the below-threshold event directly. They are trained only on Jan-Jun 2024. Their horizon-specific features include the available lag history, future calendar position, horizon, facility training mean and variability, and the threshold expressed on the facility-specific normalized scale.

These classifiers do not produce staffing-level means, standard deviations, or expected shortfall. They are discrimination and probability baselines, not complete generative forecasting systems.

### 4.3 Bayesian last-layer MLP

The neural prototype uses a 32-16 ReLU encoder followed by a Bayesian Ridge output head. The encoder stopped at epoch 32 based on the final 28 training-only days; training ran 44 epochs before patience was exhausted. The Bayesian head used all 113,064 Jan-Jun supervised rows.

This model places a posterior on the output layer only. It is less ambitious than a fully variational Bayesian neural network but is methodologically honest and runs with the existing dependency environment.

## 5. Daily probability results

### 5.1 Aggregate H1-H7 results

| Method | Brier | Log loss | AUROC | AUPRC | ECE-10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic classifier | **0.0732** | **0.2441** | 0.9453 | 0.9802 | 0.0255 |
| All-facility Bayesian Ridge | 0.0742 | 0.2473 | **0.9458** | **0.9803** | 0.0339 |
| RF classifier | 0.0756 | 0.2554 | 0.9378 | 0.9773 | **0.0145** |
| kNN-10 Bayesian Ridge | 0.0769 | 0.2548 | 0.9389 | 0.9777 | 0.0171 |
| Bayesian last-layer MLP | 0.0871 | 0.2854 | 0.9361 | 0.9767 | 0.0727 |
| Facility-only Bayesian Ridge | 0.1041 | 0.3344 | 0.8919 | 0.9597 | 0.0294 |

No single method dominates every dimension. Logistic regression is best by Brier and log loss, all-facility Bayesian Ridge is best by AUROC/AUPRC and supplies a full predictive distribution, and RF classification has the lowest calibration error.

### 5.2 Horizon degradation

The leading Brier scores are:

| Horizon | Best method | Brier |
| --- | --- | ---: |
| H1 | All-facility Bayesian Ridge | 0.0663 |
| H3 | Logistic classifier | 0.0727 |
| H7 | Logistic classifier | 0.0756 |

All methods degrade with horizon. Facility-only Bayesian Ridge degrades most sharply, from 0.0887 at H1 to 0.1134 at H7. Pooling helps stabilize longer-horizon probabilities.

### 5.3 Point accuracy of generative methods

The Week 9.5 models use only Jan-Jun 2024 for fitting, so these numbers are not directly interchangeable with the Week 9 models retrained through March 2025.

| Generative method | Mean facility MAE | Mean facility RMSE |
| --- | ---: | ---: |
| All-facility Bayesian Ridge | **7.58** | **9.49** |
| kNN-10 Bayesian Ridge | 8.71 | 10.66 |
| Facility-only Bayesian Ridge | 13.33 | 15.34 |
| Bayesian last-layer MLP | 14.93 | 16.93 |

The neural model’s probability weakness is partly a point-forecast problem, not only a calibration problem.

## 6. Calibration analysis

Platt calibration is fit separately by model and horizon on Q4 2024, then frozen. The 2025 calibration plot shows:

- all-facility Bayesian Ridge underpredicts observed risk in several middle-risk bins;
- RF classification is closest to the diagonal overall;
- facility-only Bayesian Ridge shows moderate mid-range distortion;
- the Bayesian MLP systematically underpredicts observed risk through much of the 0.2-0.8 range.

The aggregate ECE confirms the visual pattern: 0.0145 for RF classification versus 0.0727 for the Bayesian MLP.

Q4 calibration improves absolute probability scale but cannot repair weak ordering or distribution shift. This is why AUROC/AUPRC and interval coverage remain necessary.

## 7. Predictive interval analysis

Standardized absolute residual quantiles are estimated on Q4 for 80%, 90%, and 95% intervals, separately by model and horizon. The frozen 2025 coverage is:

| Method | 80% | 90% | 95% |
| --- | ---: | ---: | ---: |
| All-facility Bayesian Ridge | 82.2% | 92.5% | 96.9% |
| kNN-10 Bayesian Ridge | 80.2% | 90.6% | 96.0% |
| Facility-only Bayesian Ridge | 73.7% | 85.9% | 93.0% |
| Bayesian last-layer MLP | 62.6% | 78.2% | 89.2% |

The two pooled linear models transfer best. The Bayesian MLP remains under-covered after Q4 scaling, especially at 80% and 90%. This suggests its predictive variance does not respond adequately to facility- and time-specific errors.

## 8. Alert and lead-time analysis

The horizon-specific cutoff for each model is chosen by maximum Youden J on Q4 and frozen. For example, the 2025 H7 results are:

| Method | Cutoff | Sensitivity | Specificity | Precision | False-alarm rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic classifier | 0.72 | 88.8% | 83.7% | 94.5% | 16.3% |
| All-facility Bayesian Ridge | 0.69 | 89.1% | 82.7% | 94.2% | 17.3% |
| RF classifier | 0.77 | 87.0% | 83.9% | 94.5% | 16.1% |
| kNN-10 Bayesian Ridge | 0.74 | 84.8% | 85.2% | 94.8% | 14.8% |
| Bayesian last-layer MLP | 0.73 | 74.3% | **92.0%** | **96.7%** | **8.0%** |
| Facility-only Bayesian Ridge | 0.72 | 77.3% | 79.7% | 92.3% | 20.3% |

The Bayesian MLP’s H7 alerts are conservative: fewer false alarms but substantially lower sensitivity.

For event-onset detection, the any-next-seven-days system finds 87.7% of onsets with all-facility Bayesian Ridge and 87.3% with logistic classification. Detected onsets receive about 5.4 days of average warning. Median lead time is seven days because the 147-minute event is frequent and many risk periods are persistent. The lead-time result should therefore be interpreted jointly with the 88.2% any-seven-day prevalence.

## 9. Facility heterogeneity

Facility-level Brier winners among 667 facilities are:

| Method | Facility wins |
| --- | ---: |
| All-facility Bayesian Ridge | 138 |
| RF classifier | 134 |
| kNN-10 Bayesian Ridge | 124 |
| Bayesian last-layer MLP | 119 |
| Facility-only Bayesian Ridge | 101 |
| Logistic classifier | 51 |

Aggregate and facility-level conclusions differ. Logistic classification has the best aggregate Brier score but only 51 facility wins. All-facility Bayesian Ridge is more broadly competitive. The Bayesian MLP is best for 119 facilities despite being weak on average, suggesting a future heterogeneity analysis may identify where nonlinear representation helps.

Important paired summaries:

- kNN-10 improves on facility-only Bayesian Ridge at 74.1% of facilities;
- logistic improves on all-facility Bayesian Ridge at 47.4%;
- Bayesian last-layer MLP improves on all-facility Bayesian Ridge at 28.0%.

## 10. Expected shortfall

`expected_shortfall_metrics.csv` summarizes the expected number of minutes below the benchmark, conditional on the predictive distribution. This severity measure is available for the four generative models. The classifier-only methods intentionally leave it unavailable rather than inventing a staffing distribution.

Expected shortfall is valuable for operational ranking because two facilities can have similar event probabilities but very different predicted deficiency magnitude. It should be retained in the final system even if a direct classifier wins Brier score.

## 11. Figure-by-figure interpretation

### `week9_5_event_prevalence_sensitivity.png`

This figure demonstrates that the endpoint definition controls the problem. Moving the threshold from 120 to 147 minutes raises prevalence from about 12-13% to 76%. It should be shown early in any advisor discussion.

### `week9_5_probabilistic_model_comparison.png`

The Brier panel shows the logistic and all-facility Bayesian Ridge models nearly tied. The AUPRC panel shows that ranking is strong for all methods because the event is common; AUPRC must be compared against the 76% prevalence baseline.

### `week9_5_probability_calibration.png`

The diagonal is perfect calibration. The Bayesian MLP sits above the diagonal for much of the middle-risk range, meaning observed events occur more often than its predicted probabilities imply.

### `week9_5_early_warning_dashboard.png`

The left panel shows worsening Brier score from H1 to H7. The right panel shows that high alert sensitivity is maintained by the leading pooled methods, while the Bayesian MLP loses sensitivity as horizon increases.

### `week9_5_facility_early_warning_example.png`

Facility 105961 was selected deterministically because its event rate is near 50%, making risk changes visible. The upper panel combines actual staffing, H7 predictive mean, a 90% model interval, and the research benchmark. The lower panel shows calibrated deficiency risk. The interval is intentionally wide, reflecting uncertainty that a point forecast would hide.

### `week9_5_event_onset_lead_time.png`

All-facility Bayesian Ridge and logistic classification detect the largest fraction of event onsets. Mean lead time is similar across methods, so the principal difference is missed-event frequency rather than timing among detected events.

### `week9_5_predictive_interval_calibration.png`

All-facility and kNN-10 Bayesian Ridge lie close to or slightly above nominal coverage. Facility-only Bayesian Ridge and the Bayesian MLP lie below the nominal line, particularly at 80% and 90%.

## 12. Output catalog

### Core outputs

- `event_prevalence.csv`: statewide event prevalence and threshold sensitivity.
- `daily_risk_predictions.csv.gz`: daily H1-H7 actual staffing, predictive mean/std where available, raw/calibrated risk, threshold, event label, and expected shortfall.
- `probabilistic_model_metrics.csv`: Brier, log loss, AUROC, AUPRC, and ECE for overall/H1/H3/H7.
- `calibration_metrics.csv`: fixed-bin predicted versus observed risk rates.
- `alert_metrics.csv`: horizon and any-next-seven-days sensitivity, specificity, precision, false-alarm rate, and lead-time summaries.
- `expected_shortfall_metrics.csv`: severity summaries for generative models.
- `facility_risk_summary.csv`: facility-level prevalence, mean risk, Brier score, and expected shortfall.

### Development and calibration outputs

- `q4_probability_calibrators.csv`: frozen Platt coefficients by model and target.
- `q4_frozen_alert_cutoffs.csv`: Q4-selected Youden cutoffs.
- `q4_interval_scale_factors.csv`: Q4 standardized-residual interval multipliers.
- `predictive_interval_metrics.csv`: raw and Q4-scaled interval coverage, width, and interval score.

### Origin-level early-warning outputs

- `early_warning_targets.csv.gz`: any-event-in-next-seven-days labels by origin.
- `origin_early_warning_predictions.csv.gz`: raw/calibrated any-seven-day risk and frozen alerts.
- `origin_early_warning_metrics.csv`: any-seven-day Brier, log loss, discrimination, and calibration.

### Reproducibility outputs

- `run_config.json`: dates, model definitions, threshold record, seed, package versions, Git state, and SHA-256 input hashes.
- `target_cohort.csv`: the 64 Q4 development targets and 667 statewide retrospective targets, with stage labels.
- `peer_memberships.csv.gz`: the exact frozen Jul-Sep 2024 kNN-10 peer IDs and ranks for every statewide target.
- `validation_checks.csv`: eleven passed checks covering cohort sizes, horizons, probability bounds, Q4-only calibration and alert selection, threshold governance, and no 2025 model selection.
- `figure_metadata.txt`: deterministic representative-facility selection.

## 13. Reproducibility and audit status

All Week 9.5 validation checks pass. The run records seed 42, Python and package versions, the current Git commit, dirty-worktree status, and input hashes for Q1 2024 through Q2 2025.

The worktree remains dirty because Week 8, Week 9, and Week 9.5 changes are not committed. This does not invalidate the retrospective outputs, but it blocks an untouched confirmatory run under the project’s own protocol.

The complete pipeline can be rerun with:

```bash
"week 9.5/code/run_week9_5_early_warning.sh"
```

## 14. Limitations

1. The 147-minute outcome is a CNA-only proxy for a broader nurse-aide policy category.
2. The federal rule provisions supplying the benchmark are not currently enforceable through September 30, 2034.
3. The event is highly prevalent, so this is not a rare-event warning task.
4. Platt calibration and cutoff selection use the same Q4 development period; this is valid for frozen 2025 evaluation but not for claiming unbiased Q4 performance.
5. The any-next-seven-days raw probability uses a conditional-independence approximation before Q4 recalibration.
6. The Bayesian MLP has a Bayesian output layer only.
7. Rolling prediction rows are correlated within facilities and origins; formal uncertainty for metric differences is not yet included.
8. The frozen 2025 period was already inspected in Week 9 and is retrospective, not confirmatory.
9. RN has not been rerun under the Week 9.5 risk formulation.

## 15. Recommended next code step

Do not tune another neural architecture against 2025. First freeze the event definition with the advisor. Then implement one full variational Bayesian MLP using the same Jan-Jun/Q4/2025 chronology and compare it against the all-facility Bayesian Ridge and logistic baselines. The acceptance criteria should include Brier score, calibration error, interval coverage, and event-onset detection—not only RMSE.

## 16. Artifact links

- [Results directory](../../visualizations/archive_147_historical)
- [Figures directory](../../visualizations/archive_147_historical/figures)
- [Week 9.5 runner](../../week%2010/code/run_week9_5_early_warning.py)
- [Threshold configuration](../../week%2010/code/staffing_thresholds.json)
- [Run configuration](../../visualizations/archive_147_historical/run_config.json)
- [Validation checks](../../visualizations/archive_147_historical/validation_checks.csv)
