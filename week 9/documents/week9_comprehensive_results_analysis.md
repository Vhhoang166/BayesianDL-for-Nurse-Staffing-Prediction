# Week 9 Comprehensive Results, Outputs, and Figure Analysis

## Purpose and evidence hierarchy

This document audits and interprets all saved Week 9 outputs. The experiments should not be treated as equally strong evidence:

1. **Primary evidence:** Q4 2024 rolling-origin H1–H7 development validation.
2. **Secondary stress test:** Q4 2024 92-day fixed-origin recursive validation.
3. **Retrospective supporting evidence:** April–May 2025 61-day fixed-origin benchmark.

The 2025 experiment was inspected during development, so it cannot be a confirmation set. The rolling-origin Q4 2024 experiment is the most operationally realistic evaluation, but it was also used for selection and is therefore development validation, not final confirmation.

## Output inventory and integrity review

### Preflight and cohort outputs

| Output | Rows | What it contains | Assessment |
| --- | ---: | --- | --- |
| `week9_data_inventory.csv` | 6 | One record per PBJ quarter, Q1 2024–Q2 2025 | Confirms all six expected inputs |
| `week9_facility_period_coverage.csv` | 4,182 | Facility-by-quarter coverage and quality | Supports deterministic eligibility checks |
| `week9_cohort_manifest.csv` | 697 | One statewide facility manifest | 667 CNA-eligible; 674 RN-eligible |
| `week9_split_summary.csv` | 6 | Dates and facility counts by period | Confirms intended chronology |
| `week9_preflight_checks.csv` | 6 | Machine-readable preflight checks | All checks pass |
| `week9_experiment_config.json` | — | Dates, thresholds, seed, and design | Preserves the planned Week 9 setup |

Assessment: cohort construction is reproducible and substantially stronger than the Week 8 hand-selected scope. The 697-row manifest prevents silent facility loss, while period-level coverage makes eligibility auditable.

### April–May 2025 retrospective outputs

| Output | Rows | Purpose and main interpretation |
| --- | ---: | --- |
| `week9_expanded_portfolio.csv` | 64 | Preforecast-stratified target facilities |
| `week9_expanded_q1_cluster_assignments.csv` | 667 | Q1 2025 cluster assignment for every eligible facility |
| `week9_similarity_matrices/*.npy` | 4 matrices | 667×667 DTW, correlation, level, and composite distances |
| `week9_similarity_matrices/facility_order.csv` | 667 | Exact matrix index-to-facility mapping |
| `week9_expanded_peer_memberships.csv` | 67,920 | Exact target/peer membership records |
| `week9_expanded_daily_predictions.csv` | 144,448 | Daily forecast-level outputs for every method |
| `week9_expanded_facility_metrics_with_random_repeats.csv` | 2,368 | Facility-method metrics including 30 random draws |
| `week9_expanded_facility_method_comparison.csv` | 512 | Comparable facility-by-method summaries |
| `week9_expanded_model_summary.csv` | 8 | Aggregate ranking, error, bias, and intervals |
| `week9_expanded_paired_comparisons.csv` | 12 | Bootstrap and Wilcoxon paired tests |
| `week9_expanded_random_peer_facility_means.csv` | 64 | Per-target random-control expectation |
| `week9_expanded_run_config.json` | — | Dates, weights, normalization, seed, and controls |

Assessment: this stage provides broad retrospective evidence with exact peer logging and repeated controls. Its main limitation is not data leakage inside the runner; it is that the evaluation period had already influenced earlier project development and thus cannot serve as untouched evidence. Its random k=10 control also differs from the later, stricter exact cluster-size-matched control.

### Q4 2024 fixed-origin validation outputs

| Output | Rows | Purpose and main interpretation |
| --- | ---: | --- |
| `development_cohort.csv` | 696 | 2024 cohort audit; 673 pass CNA eligibility |
| `development_portfolio.csv` | 64 | Prevalidation-stratified targets |
| `daily_candidate_predictions.csv` | 52,992 | 92-day recursive predictions across candidates |
| `facility_candidate_metrics.csv` | 576 | Facility-level candidate errors |
| `candidate_summary.csv` | 9 | Model-candidate ranking |
| `mlp_chronological_early_stopping.csv` | 192 | Facility-specific training-only stopping records |
| `selected_local_model_summary.csv` | 7 | Final local-baseline ranking |
| `validation_checks.csv` | 6 | Chronology and completeness checks; all pass |
| `run_config.json` | — | Full split, model grid, hashes, and environment |

Assessment: Random Forest is the strongest local method, and the MLP's recursive degradation demonstrates why long fixed-origin recursion should remain a stress test. The early-stopping records show that stopping epochs were selected with the final 28 days of training data, while Q4 outcomes selected only among the prespecified small candidate set.

### Primary rolling-origin outputs

| Output | Rows | Purpose and main interpretation |
| --- | ---: | --- |
| `development_cohort.csv` | 696 | Development eligibility audit |
| `target_portfolio.csv` | 64 | Target IDs and preforecast characteristics |
| `similarity_matrices/*.npy` | 4 matrices | 673×673 Jul–Sep 2024 distance matrices |
| `similarity_matrices/facility_order.csv` | 673 | Exact matrix ordering |
| `cluster_assignments_candidates.csv` | 2,019 | 673 facilities × 3 cluster-count candidates |
| `peer_memberships.csv` | 215,786 | Exact same-cluster, kNN, and random peer memberships |
| `daily_predictions.csv` | 1,733,760 | Forecast-level predictions; about 174 MB |
| `facility_metrics_with_random_repeats.csv` | 11,520 | Per-target/method/repeat metrics |
| `facility_method_comparison.csv` | 4,096 | Facility-level method and horizon comparisons |
| `aggregate_metrics.csv` | 64 | Aggregate metrics by method and horizon group |
| `local_candidate_aggregate_metrics.csv` | 36 | Candidate selection summaries for local models |
| `local_mlp_early_stopping.csv` | 192 | Per-facility MLP stopping settings |
| `peer_mlp_training_settings.csv` | 64 | Per-target peer-informed MLP training records |
| `paired_comparisons.csv` | 8 | Prespecified paired inference |
| `sharing_heterogeneity.csv` | 64 | Facility gains and preforecast covariates |
| `heterogeneity_associations.csv` | 10 | Exploratory Spearman associations |
| `validation_checks.csv` | 10 | Ten design/audit checks; all pass |
| `frozen_selection.json` | — | Q4-selected settings to lock before later use |
| `run_config.json` | — | Full environment, hashes, dates, models, and seed |

Assessment: this is the strongest Week 9 artifact set. It is sufficiently granular to reproduce every aggregate value and inspect individual negative-transfer cases. The very large daily-prediction and peer-membership files are justified by the requirement to preserve every origin, horizon, target, method, repeat, and peer identity.

The outcome label is standardized across the Week 9 narrative and run configurations as “CNA minutes per resident-day.” Internal variable names retained for compatibility do not change the unit definition.

### Statewide frozen CNA outputs

| Output | Rows | Purpose and assessment |
| --- | ---: | --- |
| `statewide_2025/target_cohort.csv` | 667 | Every eligible CNA facility is a target; no sampling remains |
| `cluster_assignments_c20.csv` | 667 | Frozen 20-cluster solution on Q1 2025 history |
| `peer_memberships.csv.gz` | 62,380 | Exact kNN-10 and same-cluster peers with distances |
| `daily_predictions_with_intervals.csv.gz` | 2,567,950 | Every target, method, origin, horizon, prediction, and 80/90/95% interval |
| `facility_point_metrics.csv` | 26,680 | 667 facilities × 10 methods × 4 horizon groups |
| `aggregate_point_metrics.csv` | 40 | Statewide method ranking for overall, H1, H3, and H7 |
| `calibration_quantiles_from_q4_2024.csv` | 210 | 10 methods × 7 horizons × 3 interval levels |
| `facility_interval_metrics.csv` | 80,040 | Facility-level coverage, width, and interval score |
| `aggregate_interval_metrics.csv` | 120 | Statewide interval summaries |
| `paired_comparisons.csv` | 6 | Frozen model comparisons with bootstrap and Wilcoxon inference |
| `local_mlp_training_settings.csv` | 667 | Frozen standard-MLP stopping record per facility |
| `peer_mlp_training_settings.csv` | 667 | Unchanged peer-MLP fit record per facility |
| `sharing_heterogeneity.csv` | 667 | Statewide facility gains for three sharing rules |
| `heterogeneity_associations.csv` | 24 | Three sharing rules × eight preforecast factors |
| `heterogeneity_summary.csv` | 3 | Statewide positive/negative-transfer summary |
| `validation_checks.csv` | 10 | All scaling, chronology, peer, horizon, and metric checks pass |
| `run_config.json` | — | Frozen source, dates, hashes, versions, seed, and dirty-worktree state |
| `untouched_confirmation_protocol.json` | — | Q3 2025 confirmation gate; data currently unavailable |
| `confirmation_config_q3_2025.json` | — | Frozen hypothesis, methods, dates, seed, inference, and prohibited changes |
| `confirmation_preflight_status.json` | — | Executed gate: config hash passes; Q3 data and clean-worktree checks fail |

Assessment: this stage completes the most important outstanding code task. It evaluates every eligible CNA facility under the frozen methods and saves enough detail to reproduce all point, interval, and heterogeneity results. The size-matched random control remains in the 64-target Q4 selection study because it is a control rather than an operational method; repeating 30 random fits for every statewide target would add large cost without changing the frozen deployment comparison.

### Q4-only peer-MLP diagnostic outputs

| Output | Rows | Purpose and assessment |
| --- | ---: | --- |
| `peer_mlp_diagnosis_2024/facility_diagnosis.csv` | 64 | Neural errors, variability, bias, stopping, and facility characteristics |
| `diagnostic_associations.csv` | 12 | Correlates of peer-MLP degradation |
| `horizon_diagnosis.csv` | 4 | H1, H3, H7, and overall peer-versus-standard differences |
| `diagnosis_summary.json` | — | Concise Q4-only diagnostic result |
| `validation_checks.csv` | 4 | Confirms Q4-only inputs, 64 targets, and finite metrics |

Assessment: this analysis never loads 2025 outcomes. It diagnoses the frozen model without creating an outcome-driven redesign path.

### Secondary statewide RN outputs

| Output | Rows | Purpose and assessment |
| --- | ---: | --- |
| `rn_robustness_2025/target_cohort.csv` | 674 | Every RN-eligible facility |
| `cluster_assignments_c20.csv` | 674 | Transferred 20-cluster setting |
| `peer_memberships.csv.gz` | 48,016 | Exact RN kNN and cluster peer IDs |
| `daily_predictions.csv.gz` | 1,556,940 | Six methods across all origins and horizons |
| `facility_point_metrics.csv` | 16,176 | 674 facilities × 6 methods × 4 horizon groups |
| `aggregate_point_metrics.csv` | 24 | Overall and H1/H3/H7 RN results |
| `paired_comparisons.csv` | 4 | Sharing and Random Forest comparisons versus local Bayesian Ridge |
| `validation_checks.csv` | 5 | CNA gate, full cohort, chronology, horizons, and finite metrics all pass |
| `run_config.json` | — | RN unit, transferred settings, weights, hashes, and versions |

Assessment: the RN analysis ran only after all statewide CNA checks passed. It transfers CNA-selected settings without RN outcome tuning, so it is a valid secondary robustness analysis rather than a second optimization exercise.

## Analysis of the April–May 2025 figures

### Overview dashboard

![April–May 2025 expanded benchmark dashboard](../visualizations/figures/week9_results_dashboard.png)

The dashboard accurately summarizes the retrospective story:

- Panel A shows a narrow aggregate lead for same-cluster pooling: 9.46 RMSE versus 9.59–9.69 for other pooled methods and 10.10 for facility-only Bayesian Ridge.
- Panel B shows strong heterogeneity. Forty facilities improve, but 24 do not. A few large gains drive the positive mean, while at least one facility shows a loss larger than 10 RMSE.
- Panel C shows that most facilities lie below the equality line, favoring same-cluster over random k=10. However, the Holm-adjusted p-value of 0.103 prevents a multiplicity-adjusted significance claim.
- Panel D shows observed 90% coverage of only about 81.7%–86.0%. Increasing interval width alone has not achieved calibration.

Visual assessment: the dashboard is readable, labels the direction of improvement, and includes the inferential caveat. Its title should always retain “retrospective fixed-origin” in paper use so it is not mistaken for the primary evaluation.

### Model ranking

![April–May 2025 model RMSE ranking](../visualizations/figures/week9_model_rmse_ranking.png)

This plot makes the mean ranking clear, but the small separation among pooled methods should not be overinterpreted. Same-cluster, kNN-20, all-facility, and random k=10 are separated by only 0.20 RMSE. The facility-only dashed reference is useful, yet the figure does not display uncertainty or median performance; the text must state that facility-only has the slightly better median RMSE.

### Facility-level sharing gains

![Facility-level retrospective RMSE gains](../visualizations/figures/week9_facility_level_rmse_improvement.png)

The waterfall is the strongest evidence of heterogeneous transfer. The positive tail is much larger than the typical gain, so the mean improvement of 0.64 is not representative of every facility. This supports reporting the proportion improved and median paired difference alongside the mean. It also motivates robust subgroup and negative-transfer analyses.

### Same-cluster versus random k=10

![Same-cluster versus random peer retrospective RMSE](../visualizations/figures/week9_same_cluster_vs_random_peers.png)

Most points favor same-cluster peers, but many sit close to the equality line. The result is sensitive to a small number of high-error facilities, and the control is fixed at k=10 rather than exactly matched to cluster size. The later rolling-origin matched-size experiment is therefore the more decisive test of a cluster-specific effect.

### Interval calibration

![Retrospective interval calibration](../visualizations/figures/week9_interval_calibration.png)

Every point is below the 90% target line. Same-cluster and all-facility pooling have the best observed coverage at about 86%, while facility-only is lowest at about 81.7%. Widths are already large—roughly 27 to 31 CNA minutes per resident-day—so simply widening Gaussian-style intervals is not a complete solution. This finding motivated the later horizon-aware validation-residual conformal calibration.

### Typical facility forecast

![Typical improving facility forecast](../visualizations/figures/week9_typical_facility_forecast.png)

The selected example, Darcy Hall of Life Care, has a median positive same-cluster gain of 0.77 RMSE. The same-cluster line tracks the facility's overall level better than the facility-only line, especially later in the period, but both forecasts smooth away sharp daily spikes and troughs. The broad interval contains most outcomes while visually confirming the calibration-efficiency problem. This figure is illustrative, not evidence by itself; it was selected from improving facilities and should be labeled as such.

## Analysis of the primary rolling-origin figure

![Q4 2024 primary rolling-origin dashboard](../visualizations/rolling_origin_2024/figures/week9_rolling_origin_results_dashboard.png)

The four panels jointly provide the clearest Week 9 result:

- **Overall ranking:** all-facility Bayesian Ridge and size-matched random peers are essentially tied at 11.92–11.93 RMSE. kNN-10 and same-cluster follow. Both MLPs are clearly inferior.
- **Horizon behavior:** every method degrades from H1 to H7. The pooled Bayesian models degrade relatively gently, while the peer-informed MLP grows from 17.39 at H1 to 20.53 at H7. Random Forest is comparatively stable but starts at a higher H1 error than pooled Bayesian Ridge.
- **Heterogeneous kNN gain:** kNN-10 helps 48 of 64 facilities, but the gain distribution is skewed. Most improvements are modest; a few are very large, and 16 facilities experience negative or negligible transfer.
- **Matched control:** most points favor exact size-matched random peers over same-cluster peers. The mean same-cluster disadvantage is 0.291 RMSE with a bootstrap interval entirely above zero.

Visual assessment: this should be the main result figure for a conference paper. It contains the operational ranking, horizon degradation, facility heterogeneity, and the decisive matched control without requiring multiple pages.

## Analysis of the statewide CNA figure

![Statewide frozen CNA rolling-origin dashboard](../visualizations/statewide_2025/figures/week9_statewide_cna_dashboard.png)

The statewide dashboard changes the apparent magnitude of the sharing result:

- **Ranking:** kNN-10 is first at RMSE 8.822, but all-facility, same-cluster, and facility-only Bayesian Ridge occupy a narrow 8.895–8.918 range.
- **Horizon behavior:** kNN-10 remains first at H1, H3, and H7. The peer-informed MLP has the steepest deterioration and reaches 11.951 at H7.
- **Intervals:** Q4-derived conformal intervals exceed nominal coverage in 2025. The curves above the diagonal show conservative transfer rather than under-coverage.
- **Heterogeneity:** kNN-10 helps 332 of 667 facilities, just under half. A small number of large gains lower the mean even though the median paired difference slightly favors facility-only Bayesian Ridge.

Visual assessment: this should accompany the Q4 selection dashboard. The Q4 figure explains why kNN-10 was frozen; the statewide figure shows whether that frozen decision generalizes. The answer is “only weakly for CNA.”

## Analysis of the peer-MLP diagnostic figure

![Q4-only peer-informed MLP diagnosis](../visualizations/peer_mlp_diagnosis_2024/figures/week9_peer_mlp_diagnosis.png)

The diagnostic panels show:

- most facilities lie above the peer-versus-standard equality line;
- only 19 of 64 facilities receive an RMSE improvement from peer fusion;
- training-only stopping loss has little monotonic relationship with Q4 degradation;
- the peer model usually produces more variable predictions than the standard MLP, and excessive variability is strongly associated with worse relative RMSE (rho 0.521, p approximately 0.000010).

The last pattern is the most actionable training/Q4-only diagnosis. It suggests that the fusion branch increases unstable output variation for some targets. It does not authorize redesign after observing 2025 performance.

## Analysis of the RN robustness figure

![Secondary statewide RN robustness dashboard](../visualizations/rn_robustness_2025/figures/week9_statewide_rn_dashboard.png)

kNN-10 has the lowest RN RMSE at 6.809 and improves 371 of 674 facilities. The gain over local Bayesian Ridge is small but more consistent than the CNA gain: mean difference -0.051, bootstrap interval [-0.096, -0.005], and Holm-adjusted p=0.029. Same-cluster and all-facility pooling are slightly worse than local Bayesian Ridge. The figure supports nearest-neighbor robustness, not a generic sharing or hard-clustering claim.

## Cross-experiment interpretation

### Why the 64-target and statewide stories differ

The fixed-origin 2025 benchmark suggests that same-cluster sharing is best. Rolling-origin Q4 2024 favors all-facility and matched-random pooling. The all-667 rolling-origin 2025 run places kNN-10 first but finds little separation among the Bayesian Ridge methods. These findings differ because of time period, forecast design, available history, control definition, and target composition. The 64-target portfolio intentionally spans preforecast strata and can magnify difficult-facility gains; the statewide result shows that those gains do not represent most facilities.

The proper synthesis is:

- sharing can help relative to a local linear model, especially in selected difficult facilities;
- the benefit varies substantially by facility and time period;
- current evidence does not show that hard-cluster similarity is the cause of the benefit;
- the statewide CNA average gain is too small and heterogeneous for a general superiority claim;
- kNN-10 has a small, more consistent secondary RN advantage.

### Does deep learning help?

No clear advantage is established. In Q4, the standard MLP is 1.881 RMSE worse than Random Forest; under the long recursive stress test, it is 5.536 worse. Statewide in 2025, its mean RMSE is 0.087 lower than Random Forest, but the bootstrap interval crosses zero, the median paired difference favors Random Forest, and only 42.0% of facilities improve. A few large gains lower the MLP mean, so neither model dominates across facilities.

### Does sharing help?

Yes in the 64-target Q4 development portfolio, but not as a broad statewide CNA effect. Q4 shows clear gains for all pooled Bayesian Ridge variants. In the all-667 2025 run, kNN-10 improves mean RMSE by only 0.096, its bootstrap interval touches zero, and fewer than half of facilities improve. The RN result is more consistent but still small. Sharing is therefore facility- and outcome-dependent.

### Does similarity-guided sharing add value?

Only weakly. kNN-10 is the best similarity-guided rule. It does not beat the Q4 matched-random or all-facility controls, and its statewide CNA improvement is not conclusive. It does show a small supported RN improvement. Same-cluster pooling never establishes an advantage over the stricter controls. The evidence supports retaining kNN-10 as the candidate peer rule, not claiming that similarity selection is generally superior.

### Does deep learning plus sharing add value?

No. The peer-informed MLP is 4.085 RMSE worse than the standard MLP in Q4 and 1.468 worse statewide in 2025. The Q4-only diagnosis points to excess prediction variability, not simply poor training-only stopping loss. This remains a negative method result.

## Heterogeneity and negative-transfer analysis

The Q4 kNN-10 result improves 48 of 64 facilities, but no measured preforecast factor identifies beneficiaries reliably in that portfolio:

| Factor | Spearman rho | Exploratory p-value | Interpretation |
| --- | ---: | ---: | --- |
| Historical CNA level | 0.001 | 0.995 | No association |
| Historical CNA volatility | 0.200 | 0.113 | Weak, uncertain tendency toward larger gains in volatile facilities |
| CMS overall rating | 0.098 | 0.450 | No useful evidence |
| Cluster size | 0.100 | 0.430 | No useful evidence |
| Cluster compactness | 0.017 | 0.892 | No association |
| Distance to cluster medoid | -0.086 | 0.502 | No useful evidence |
| Mean same-cluster peer distance | -0.114 | 0.371 | No useful evidence |
| Mean selected kNN distance | -0.200 | 0.113 | Weak, uncertain tendency for closer neighbors to help more |

The statewide analysis adds power but finds only small effects. kNN-10 helps 332/667 CNA facilities, all-facility pooling helps 322, and same-cluster pooling helps 311. Lower Q1 CNA staffing level is associated with more kNN and same-cluster benefit at rho approximately -0.15. Same-cluster gains are also weakly lower for more volatile facilities. These associations survive within-rule Holm correction but are too small for a reliable individualized sharing policy.

## Prediction-interval assessment

The original model-based 90% intervals under-covered at about 82%–86%. After the point setup was frozen, symmetric validation-residual conformal half-widths were estimated from Q4 2024 absolute residuals by method and horizon and applied to 2025.

For the three leading pooled Bayesian models, observed coverage is about 84.9%–86.3% at the 80% target, 93.1%–94.1% at 90%, and 96.7%–97.2% at 95%. The under-coverage problem is removed, but the intervals are conservative. All-facility Bayesian Ridge has the best mean interval score across all three nominal levels, with widths 25.07, 36.10, and 47.87. The peer-informed MLP has the widest and worst-scoring intervals.

This is a successful retrospective residual-calibration exercise, not proof of future marginal coverage. Q4 also served as development validation, and temporal distribution shift plus repeated within-facility observations preclude a strict independent split-conformal guarantee.

## Reproducibility and audit assessment

The saved rolling-origin and statewide configurations include the git commit, dirty-worktree state, package versions, input hashes, cohort rules, dates, feature names, model settings, peer-rule candidates, and seed. All ten statewide CNA machine-readable checks pass:

- all 667 eligible CNA facilities are evaluated;
- Q4 frozen selections are loaded rather than reselected;
- no April–May 2025 outcome is used for method selection;
- Q1 peer construction precedes evaluation;
- targets are never their own peers;
- kNN groups contain exactly ten peers;
- all required horizons are present;
- all three interval levels are present;
- point and interval metrics are finite.

The RN gate and all five RN checks also pass. The remaining reproducibility weakness is the recorded dirty worktree with existing Week 8 changes plus new Week 9 work. Those unrelated changes were preserved. Before untouched confirmation, decide how to retain them, create a clean commit containing the frozen code and configuration, record the commit and data hash, and do not modify the method after results are opened.

Q3 2025 is predefined as the untouched confirmation quarter, but its PBJ file is absent. The confirmation configuration is already frozen with SHA-256 `b1e7d096b22c1507f8ff2fdda8a7dc3c430be7b3cb43d39bd966b40f77f96fc6`. The automated preflight verifies that hash and refuses to proceed because the data-present and clean-worktree checks fail. Q2 2025 has already been inspected and is explicitly prohibited from being relabeled as confirmation.

## Recommended scientific decisions

1. Present Q4 2024 as method selection and the all-667 2025 run as frozen statewide retrospective evaluation.
2. Keep kNN-10 as the prespecified similarity-guided candidate, while explicitly reporting that its CNA gain is small and inconclusive.
3. Retain same-cluster and matched-random Q4 comparisons because they show that hard clustering does not add value beyond stronger controls.
4. Report the RN kNN-10 result as secondary evidence: statistically supported but small.
5. Retain both MLP results transparently; do not market the peer-informed model as superior.
6. Report Q4-derived intervals as conservative retrospective calibration, not guaranteed future coverage.
7. Wait for Q3 2025 data and a clean frozen commit before the one-time confirmatory run.

## Bottom line

Week 9 now delivers the full requested development pipeline: rolling-origin H1/H3/H7 forecasting, historical similarity, exact size-matched controls, frozen statewide CNA scaling, 80/90/95% conformal calibration, Q4-only peer-MLP diagnosis, statewide negative-transfer analysis, gated RN robustness, and detailed reproducibility artifacts.

Its scientific result is not that clustering or deep learning wins. Sharing gains are large in the stratified Q4 portfolio but small and heterogeneous across all 667 CNA facilities. kNN-10 provides a small secondary RN gain. Hard clustering and the peer-informed MLP remain unsupported. The only major stage left is a clean, one-time Q3 2025 confirmation after the missing data arrive.
