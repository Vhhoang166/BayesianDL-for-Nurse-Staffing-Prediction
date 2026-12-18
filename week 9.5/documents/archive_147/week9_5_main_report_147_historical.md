# Week 9.5 main report: probabilistic staffing-deficiency early warning

## Executive conclusion

Week 9.5 successfully changes the project from point forecasting into a retrospective probabilistic early-warning prototype. The Week 9 benchmark remains frozen background evidence. Week 9.5 adds staffing-deficiency event labels, posterior-predictive risk, expected shortfall, Q4-only probability calibration, frozen alert thresholds, event-onset lead time, and 80%/90%/95% interval evaluation.

The strongest full probabilistic baseline is **all-facility Bayesian Ridge**. On the frozen April-May 2025 retrospective evaluation, it achieved:

- overall H1-H7 Brier score: **0.0742**;
- AUROC: **0.9458**;
- AUPRC: **0.9803**;
- any-deficiency-in-next-7-days Brier score: **0.0297**;
- event-onset detection in the prior seven days: **87.7%**;
- mean warning lead time among detected onsets: **5.43 days**;
- Q4-scaled 80%/90%/95% interval coverage: **82.2% / 92.5% / 96.9%**.

The pooled logistic classifier has the best overall daily Brier score, **0.0732**, but it does not produce a future staffing distribution or expected shortfall. It should be retained as the strongest direct event-classification baseline.

The Week 9.5 Bayesian last-layer MLP is a valid probabilistic neural prototype, but it is **not yet the best model**. Its overall Brier score is 0.0871, its 10-bin calibration error is 0.0727, and its Q4-scaled 80%/90%/95% intervals cover only 62.6%/78.2%/89.2% in 2025. These results do not justify a claim that Bayesian deep learning currently improves the system.

## Critical threshold finding

The configured primary cutoff is 147 CNA minutes per resident-day. It is derived from the 2.45 nurse-aide HPRD value in the 2024 CMS final rule, but it is used here only as a **research policy-benchmark proxy**.

Two qualifications are mandatory:

1. Public Law 119-21, section 71111, bars implementation, administration, or enforcement of the relevant 2024 rule provisions through September 30, 2034. The project must not call 147 minutes a currently enforceable federal minimum.
2. The source policy refers to the broader nurse-aide category, whereas the Week 9/10 outcome uses only `Hrs_CNA`. The current event is therefore not an exact regulatory-compliance measure.

At 147 minutes, the event is also very common:

| Evaluation period | Facility-days below benchmark | Facilities with at least one event |
| --- | ---: | ---: |
| Q4 2024, 673 facilities | 76.0% | 93.8% |
| Apr-May 2025, 667 facilities | 76.0% | 93.6% |

For an origin-level any-event-in-next-seven-days target, 88.2% of 2025 origins contain an event. This is closer to persistent risk monitoring than rare-event detection. The advisor should confirm the intended staffing category and event definition before the project freezes a paper-level primary endpoint.

## Design and chronology

Week 9.5 preserves temporal separation:

| Stage | Dates | Use |
| --- | --- | --- |
| Model fitting | Jan 1-Jun 30, 2024 | Fit all regressors, classifier baselines, and neural encoder |
| Peer construction | Jul 1-Sep 30, 2024 | Reuse the Week 9 statewide similarity matrix and kNN-10 peers |
| Development | Oct 1-Dec 31, 2024 | Fit Platt calibrators, interval scale factors, and alert cutoffs |
| Frozen retrospective evaluation | Apr 1-May 31, 2025 | Evaluate without using 2025 outcomes for model or cutoff selection |

Every rolling origin predicts horizons 1 through 7. Primary reporting retains H1, H3, H7, and an overall H1-H7 summary.

The evaluated methods are:

- facility-only Bayesian Ridge;
- all-facility Bayesian Ridge;
- kNN-10 Bayesian Ridge;
- pooled logistic event classifier;
- pooled random-forest event classifier;
- Bayesian last-layer MLP.

The neural model uses a deterministic 32-16 MLP encoder and a Bayesian output layer. It captures posterior uncertainty in the output layer, not in every hidden-layer weight. It must be described as a **Bayesian last-layer MLP**, not a full variational Bayesian neural network.

## Frozen 2025 probability results

| Method | Brier | Log loss | AUROC | AUPRC | 10-bin calibration error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled logistic event classifier | **0.0732** | **0.2441** | 0.9453 | 0.9802 | 0.0255 |
| All-facility Bayesian Ridge | 0.0742 | 0.2473 | **0.9458** | **0.9803** | 0.0339 |
| Pooled RF event classifier | 0.0756 | 0.2554 | 0.9378 | 0.9773 | **0.0145** |
| kNN-10 Bayesian Ridge | 0.0769 | 0.2548 | 0.9389 | 0.9777 | 0.0171 |
| Bayesian last-layer MLP | 0.0871 | 0.2854 | 0.9361 | 0.9767 | 0.0727 |
| Facility-only Bayesian Ridge | 0.1041 | 0.3344 | 0.8919 | 0.9597 | 0.0294 |

At H1, all-facility Bayesian Ridge is best by Brier score, 0.0663. At H3 and H7, logistic classification is best, 0.0727 and 0.0756. This indicates that a direct classifier becomes relatively more competitive as the forecast horizon grows.

## Early-warning results

For any deficiency in the next seven days, all-facility Bayesian Ridge ranks first by Brier score:

| Method | Brier | AUROC | Onsets alerted in prior 7 days | Mean lead time among detected onsets |
| --- | ---: | ---: | ---: | ---: |
| All-facility Bayesian Ridge | **0.0297** | 0.9829 | **87.7%** | **5.43 days** |
| Pooled logistic classifier | 0.0308 | **0.9834** | 87.3% | 5.41 days |
| Pooled RF classifier | 0.0327 | 0.9745 | 75.4% | 5.25 days |
| kNN-10 Bayesian Ridge | 0.0342 | 0.9778 | 77.4% | 5.29 days |
| Bayesian last-layer MLP | 0.0360 | 0.9816 | 71.5% | 5.17 days |
| Facility-only Bayesian Ridge | 0.0522 | 0.9390 | 67.4% | 5.23 days |

The any-next-seven-days probability begins with a conditional-independence combination of the seven horizon risks, then is recalibrated on Q4. It is useful as a prototype, but a future joint trajectory model would be more principled.

## Predictive intervals

Q4 standardized-residual calibration transfers well for the pooled Bayesian Ridge methods, but not for the neural prototype:

| Method | 80% coverage | 90% coverage | 95% coverage |
| --- | ---: | ---: | ---: |
| All-facility Bayesian Ridge | 82.2% | 92.5% | 96.9% |
| kNN-10 Bayesian Ridge | 80.2% | 90.6% | 96.0% |
| Facility-only Bayesian Ridge | 73.7% | 85.9% | 93.0% |
| Bayesian last-layer MLP | 62.6% | 78.2% | 89.2% |

The last-layer Bayesian MLP uncertainty is therefore not calibrated well enough for a primary uncertainty claim.

## Information sharing and model interpretation

Information sharing remains useful, but hard clustering is no longer central:

- kNN-10 Bayesian Ridge improves facility-level Brier score over facility-only Bayesian Ridge at **74.1%** of the 667 facilities, with a mean Brier reduction of 0.0273.
- All-facility Bayesian Ridge is the most frequent facility-level winner, but only at 138 of 667 facilities. RF wins 134, kNN-10 wins 124, and the Bayesian MLP wins 119. Heterogeneity remains substantial.
- The pooled logistic model has the best aggregate Brier score but beats all-facility Bayesian Ridge at only 47.4% of facilities. Its aggregate advantage is driven by the magnitude of gains at a subset of facilities rather than broad dominance.
- The Bayesian MLP beats all-facility Bayesian Ridge at only 28.0% of facilities and is worse by 0.0129 Brier points on average.

## What Week 9.5 has accomplished

The project now has:

- a single, source-labeled threshold configuration supporting CNA and RN;
- H1-H7 below-threshold labels and any-event-in-next-seven-days labels;
- posterior mean, standard deviation, risk probability, and expected shortfall outputs;
- Bayesian Ridge, logistic, RF-classifier, and Bayesian neural baselines;
- Q4-only Platt calibration and alert cutoff selection;
- frozen 2025 Brier, log loss, AUROC, AUPRC, calibration, alert, and lead-time evaluation;
- 80%/90%/95% predictive interval calibration;
- a 64-facility Q4 development stage and 667-facility frozen retrospective stage;
- reproducibility metadata, hashes, seed, validation checks, and daily predictions;
- seven Week 9.5 figures covering prevalence, model comparison, calibration, horizon performance, a facility timeline, lead time, and interval coverage.

## What is not complete

Week 9.5 is a strong prototype, not a final confirmatory paper result. The following remain:

1. Obtain advisor confirmation of the staffing category and primary threshold.
2. Decide whether to rebuild the outcome as total nurse-aide minutes, including nurse aides in training, to align with the 2.45-HPRD policy category.
3. Build a full variational Bayesian MLP with hidden-layer posteriors and compare it against the current last-layer Bayesian MLP without tuning on 2025.
4. Add paired uncertainty intervals or bootstrap inference for Brier and calibration differences.
5. Run the RN robustness analysis only after the CNA event definition is frozen.
6. Clean and commit the worktree, freeze configuration and code hashes, and run a genuinely untouched later quarter once available.

## Recommended direction for the next meeting

Present all-facility Bayesian Ridge as the current best complete early-warning baseline and pooled logistic regression as the strongest direct classification comparator. Present the Bayesian MLP result as a diagnostic finding: deep nonlinear representation has not yet improved probability accuracy or interval calibration.

The highest-priority advisor question is now precise: **Should the paper predict CNA-only staffing below a research threshold, or the broader nurse-aide measure corresponding to the policy benchmark?** That decision should be made before further model optimization.

## Primary artifacts

- [Week 9.5 results directory](../../visualizations/archive_147_historical)
- [Daily risk predictions](../../visualizations/archive_147_historical/daily_risk_predictions.csv.gz)
- [Probabilistic model metrics](../../visualizations/archive_147_historical/probabilistic_model_metrics.csv)
- [Origin-level early-warning metrics](../../visualizations/archive_147_historical/origin_early_warning_metrics.csv)
- [Predictive interval metrics](../../visualizations/archive_147_historical/predictive_interval_metrics.csv)
- [Validation checks](../../visualizations/archive_147_historical/validation_checks.csv)
- [Run configuration](../../visualizations/archive_147_historical/run_config.json)

## Policy sources

- [CMS 2024 minimum staffing final-rule fact sheet](https://www.cms.gov/newsroom/fact-sheets/medicare-and-medicaid-programs-minimum-staffing-standards-for-long-term-care-facilities-and-medicaid-0)
- [Public Law 119-21, section 71111](https://www.govinfo.gov/content/pkg/PLAW-119publ21/pdf/PLAW-119publ21.pdf)
