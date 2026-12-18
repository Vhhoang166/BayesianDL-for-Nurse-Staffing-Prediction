# Week 9.5: Bayesian Early Warning for CNA Staffing Deficiency

## Status

Week 9.5 now implements a statewide retrospective early-warning framework for 667 Florida nursing homes. The primary question is no longer whether a facility that is already below a staffing benchmark will remain below it. It is:

> Among facilities currently at or above the benchmark, what is the probability of a new staffing-deficiency onset during the next seven days?

The full pipeline was rerun after correcting the endpoint, episode-specific onset attribution, boundary censoring, model fitting, uncertainty analysis, inference, figures, and reproducibility checks. All 41 audit checks passed. The analysis remains retrospective, not an untouched confirmatory test.

## Primary endpoint

The primary outcome is **CNA minutes per resident-day**, defined as:

```text
60 × Hrs_CNA / MDScensus
```

The primary event is CNA staffing below **120 minutes per resident-day**, a PBJ CNA-only research proxy for the 2.0-hour Florida benchmark in section 400.23, Florida Statutes.

This must not be called Florida legal compliance. Florida can count some qualifying nursing assistants in training, while aggregate PBJ data cannot verify whether every trainee's duties qualify. Medication-aide hours are explicitly excluded.

Two prespecified sensitivity definitions are retained:

- Historical federal benchmark: CNA-only staffing below 147 minutes per resident-day.
- Broader staffing category: `60 × (Hrs_CNA + Hrs_NAtrn) / MDScensus`, with `Hrs_MedAide` still excluded.

Official sources:

- Florida benchmark: https://www.flsenate.gov/Laws/Statutes/2024/400.23
- CMS PBJ data and category definitions: https://data.cms.gov/quality-of-care/payroll-based-journal-daily-nurse-staffing

## Data chronology and leakage control

| Stage | Dates | Purpose |
|---|---:|---|
| Model training | Jan 1–Jun 30, 2024 | Fit all point, probabilistic, neural, and direct-onset models |
| Peer construction | Jul 1–Sep 30, 2024 | Reuse frozen Week 9 composite distance and kNN-10 peers |
| Development | Oct 1–Dec 31, 2024 | Platt calibration, alert cutoffs, interval scale factors |
| Retrospective evaluation | Apr 1–May 31, 2025 | Frozen statewide assessment on 667 facilities |

Only forecast origins with all seven future outcomes observed are evaluated. Every origin-method pair contains horizons 1–7 exactly once.

## Models

The daily H1–H7 comparison contains eight methods:

1. Facility-only Bayesian Ridge
2. All-facility Bayesian Ridge
3. kNN-10 Bayesian Ridge
4. Pooled logistic event classifier
5. Pooled random-forest event classifier
6. Bayesian last-layer MLP
7. Full variational Bayesian MLP
8. Current-state transition baseline

The primary safe-origin seven-day endpoint also includes direct logistic and random-forest classifiers plus a training-only onset-prevalence baseline.

The last-layer MLP now follows proper refit-after-selection: an internal chronological split selects the epoch count, then a fresh scaler and fresh MLP are fit on all Jan–Jun data for exactly that count before fitting the Bayesian output head.

The full Bayesian network uses the fixed architecture 11 → 32 ReLU → 16 ReLU → two probabilistic outputs. A mean-field variational posterior is placed on every weight and bias. One hundred posterior weight draws are used for daily predictions. A convergence check compares nested 50, 100, and 200-draw estimates. A separate experiment simulates 200 recursive posterior trajectories per safe origin.

## Event prevalence

For the primary 120-minute CNA-only endpoint:

| Period | Daily event prevalence | Facilities with at least one event |
|---|---:|---:|
| Q4 2024 | 13.16% | 69.54% |
| Apr–May 2025 | 12.02% | 60.27% |

The endpoint choice materially changes the task. In Apr–May 2025, daily prevalence is 12.02% at 120 minutes but 76.01% at 147 minutes. Adding nurse aides in training reduces the 120-minute daily prevalence to 9.40%.

Among safe 2025 origins with seven complete future days, 26.47% experienced a new deficiency within seven days. This is the primary early-warning prevalence. The broader persistent-or-future target has 33.63% prevalence.

## Main daily-risk results

Q4-Platt-calibrated Apr–May 2025 results across H1–H7:

| Method | Brier | Brier skill vs transition baseline | AUROC | AUPRC | ECE |
|---|---:|---:|---:|---:|---:|
| All-facility Bayesian Ridge | **0.07384** | **0.1900** | 0.8888 | 0.5667 | 0.0103 |
| Full variational Bayesian MLP | 0.07433 | 0.1847 | **0.8945** | **0.5933** | 0.0392 |
| Pooled logistic classifier | 0.07536 | 0.1733 | 0.8850 | 0.5465 | **0.0098** |
| kNN-10 Bayesian Ridge | 0.07840 | 0.1401 | 0.8730 | 0.5212 | 0.0113 |
| Pooled RF classifier | 0.07903 | 0.1331 | 0.8771 | 0.4985 | 0.0159 |
| Bayesian last-layer MLP | 0.08285 | 0.0912 | 0.8728 | 0.5219 | 0.0504 |
| Transition baseline | 0.09117 | 0.0000 | 0.6997 | 0.3113 | 0.0268 |
| Facility-only Bayesian Ridge | 0.09520 | -0.0442 | 0.7921 | 0.3462 | 0.0262 |

Interpretation:

- All-facility Bayesian Ridge has the lowest observed daily Brier score.
- The full variational BNN is competitive and ranks first on AUROC and AUPRC, but it does not beat all-facility Bayesian Ridge on Brier score or calibration.
- Within Bayesian Ridge, statewide pooled and kNN models improve probability prediction relative to facility-only fitting.
- The simple transition baseline is meaningful and is stronger than facility-only Bayesian Ridge after Q4 calibration, but the best pooled models still improve substantially over it.

## Primary new-onset results

For 32,290 safe-origin predictions in Apr–May 2025, with 8,546 positive seven-day labels:

| Method | Brier | AUROC | AUPRC | ECE |
|---|---:|---:|---:|---:|
| Direct 7-day logistic | **0.12475** | 0.8696 | 0.7057 | **0.0127** |
| Horizon-union pooled logistic | 0.12621 | 0.8668 | 0.7002 | 0.0135 |
| Horizon-union all-facility Bayesian Ridge | 0.12672 | 0.8667 | 0.6974 | 0.0157 |
| Direct 7-day RF | 0.13208 | 0.8555 | 0.6964 | 0.0360 |
| Full BNN posterior trajectory simulation | 0.13213 | 0.8739 | 0.6988 | 0.0818 |
| Full variational BNN horizon union | 0.13278 | **0.8763** | **0.7117** | 0.0909 |
| Safe-origin prevalence baseline | 0.19780 | 0.5000 | 0.2647 | 0.0565 |

The direct seven-day logistic classifier achieved the lowest observed Brier score and ECE. Its observed advantage over the all-facility Bayesian Ridge union is small and is not clearly established by facility-level inference. The BNN ranks events well but its probability scale is less stable after transport from Q4 to 2025.

The corrected onset series contains 2,466 known 0→1 transitions in Apr–May 2025. No evaluation-boundary day is treated as an onset without using the known prior-day state.

Lead time is episode-specific. For each onset, alerts are eligible only after the most recent previous deficient day and before the new onset. This prevents an alert for one episode from receiving credit for a later episode. In 2025:

| Method | Episode-specific onset detection | Mean clean lead time |
|---|---:|---:|
| Full BNN horizon union | 90.0% | 3.59 days |
| BNN posterior trajectories | 88.8% | 3.54 days |
| All-facility Bayesian Ridge union | 88.2% | 3.54 days |
| Direct seven-day logistic | 84.2% | 3.51 days |

These all-onset results deliberately retain boundary-censored events and are therefore conservative. The forecast-origin range is March 31–May 24, while observed onsets span April 1–May 31. Of 2,466 onsets, 246 occur too close to the left boundary and 217 too close to the right boundary to have all seven possible alert origins. A prespecified `full_warning_window` sensitivity therefore evaluates the remaining 2,003 onsets:

| Method | All-onset detection | Full-window detection | Full-window mean lead |
|---|---:|---:|---:|
| Full BNN horizon union | 90.0% | **95.9%** | 3.63 days |
| BNN posterior trajectories | 88.8% | **94.9%** | 3.59 days |
| All-facility Bayesian Ridge union | 88.2% | **94.2%** | 3.58 days |
| Direct seven-day logistic | 84.2% | **89.8%** | 3.55 days |

The previous approximately 5.9-day values were inflated by cross-episode alert attribution and are retired. The conservative all-onset and complete-window results are both retained rather than substituting one denominator for the other.

## Statistical inference

Inference resamples facilities, not correlated rolling rows. Each prespecified comparison uses 10,000 paired facility bootstrap repetitions, a paired Wilcoxon test, and Holm correction.

| Candidate − reference | Mean Brier difference | 95% bootstrap CI | Facilities improved | Holm p |
|---|---:|---:|---:|---:|
| All-facility BR − facility-only BR | **−0.02135** | [−0.02658, −0.01646] | 71.7% | 2.29×10⁻³³ |
| kNN-10 BR − facility-only BR | **−0.01680** | [−0.02174, −0.01211] | 70.6% | 2.07×10⁻²² |
| Logistic − all-facility BR | +0.00152 | [+0.00083, +0.00226] | 43.3% | 0.104 |
| Last-layer MLP − all-facility BR | +0.00901 | [+0.00674, +0.01135] | 53.4% | 0.0152 |
| Full BNN − all-facility BR | +0.00049 | [−0.00126, +0.00214] | 26.1% | 7.92×10⁻¹³ |

Negative differences favor the candidate. The full-BNN result illustrates why both effect size and distributional tests are reported: the mean bootstrap interval includes zero, while the Wilcoxon test detects a nonzero shift in the paired facility distribution. This is not evidence that the BNN improves average Brier score.

For the primary safe-origin endpoint:

| Candidate − reference | Mean facility Brier difference | 95% bootstrap CI | Facilities favoring candidate | Holm p |
|---|---:|---:|---:|---:|
| Direct logistic − all-facility BR union | −0.00063 | [−0.00396, +0.00271] | 60.5% | 0.127 |
| Full BNN union − direct logistic | +0.00306 | [−0.00337, +0.00950] | 35.7% | 0.0021 |
| BNN trajectory − direct logistic | +0.00274 | [−0.00334, +0.00882] | 35.2% | 0.0014 |
| Pooled logistic union − all-facility BR union | +0.00025 | [−0.00137, +0.00178] | 52.6% | 0.127 |
| All-facility BR union − facility-only BR union | −0.05086 | [−0.06111, −0.04086] | 70.5% | 7.07×10⁻²⁶ |

Direct logistic has the lowest observed Brier score, but its advantage over all-facility Bayesian Ridge is small and the bootstrap interval crosses zero.

## Calibration and intervals

Platt calibration is not universally beneficial. On 2025 daily predictions it materially improves facility-only Bayesian Ridge, kNN-10, the last-layer MLP, and the full BNN. It slightly worsens Brier score for all-facility Bayesian Ridge and the transition baseline, while improving or nearly preserving other metrics for some methods.

Q4 residual-conformal interval coverage averaged over H1/H3/H7:

| Method | 80% coverage | 90% coverage | 95% coverage |
|---|---:|---:|---:|
| All-facility Bayesian Ridge | 82.2% | 92.5% | 96.9% |
| Full variational BNN | 80.9% | 91.0% | 96.0% |
| kNN-10 Bayesian Ridge | 80.2% | 90.6% | 96.0% |
| Last-layer Bayesian MLP | 68.7% | 84.4% | 93.7% |
| Facility-only Bayesian Ridge | 73.7% | 85.9% | 93.0% |

The full BNN produces the best conformalized mean interval scores among the neural/probabilistic regression models and coverage close to nominal. This performance depends on Q4 residual-conformal calibration. Raw 90% BNN coverage declines from 91.2% at H1 to 86.0% at H3 and 77.8% at H7; conformalized H7 coverage is 90.9%. Bayesian posterior uncertainty alone is not calibrated at longer horizons.

The 50/100/200-draw Q4 convergence check supports 100 draws for daily prediction: relative to 200 draws, the 100-draw mean absolute risk difference is 0.00077 and the Brier difference is approximately 0.00010. Training remained stable and continued improving through 24 epochs, with no late divergence. Posterior-SD summaries are saved by layer.

The all-673 Q4 calibration sensitivity is close to the primary 64-facility calibration. For all-facility Bayesian Ridge, 2025 Brier is 0.07384 with 64-facility calibration and 0.07420 with all-673 calibration. Direct-logistic onset Brier is 0.12475 versus 0.12483. The primary 64-facility rule remains unchanged; this is robustness evidence, not 2025-based rule selection.

## Paper-ready conclusion

The strongest supported conclusion is:

> Within Bayesian Ridge, statewide pooled and kNN models improve probability prediction relative to facility-only fitting. A simple pooled Bayesian Ridge has the lowest observed daily Brier score. The full variational BNN has the highest observed pooled AUROC and AUPRC and competitive conformalized intervals, but it does not improve mean Brier score and facility-level discrimination inference does not establish a general ranking advantage. For true safe-origin early warning, direct seven-day logistic has the lowest observed Brier score and ECE, with only a small, statistically uncertain advantage over all-facility Bayesian Ridge.

This separates three questions cleanly:

- Does sharing help? Yes, strongly relative to facility-only Bayesian Ridge.
- Does deep learning help ranking? It has the highest observed pooled AUROC/AUPRC, but this advantage is not supported by mean within-facility discrimination inference.
- Does deep learning improve probability accuracy? Not beyond pooled Bayesian Ridge in this retrospective evaluation.

## What is not yet complete

- The repository worktree is still dirty because it contains existing Week 8, Week 9, and Week 9.5 changes. No broad commit was made because that would mix unrelated user work.
- Week 9.5 is methodologically rerun but not yet sealed by a clean Git commit.
- The later untouched quarter has not been built or inspected. Although CMS now publishes later PBJ quarters, the project-specific merged Florida file must be constructed only after a clean freeze.
- The Apr–May 2025 results are retrospective and must not be described as untouched confirmation.
- This study evaluates a retrospective early-warning framework assuming daily staffing observations are available at the forecast origin; operational deployment would require sufficiently timely staffing-data access.

## Reproducibility artifacts

The final run records raw PBJ hashes, threshold JSON hash, Week 9 peer-matrix hash, facility-order hash, statewide cohort hash, code/config versions, target and peer IDs, daily predictions, facility metrics, aggregate metrics, BNN diagnostics, trajectory outputs, calibration-cohort sensitivity, interval factors, alert cutoffs, and 41 validation checks.

Historical 147-minute outputs and reports were preserved in:

- `week 9.5/visualizations/archive_147_historical/`
- `week 9.5/documents/archive_147/`
