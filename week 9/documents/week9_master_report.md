# Week 9 Master Report: Peer-Informed Nursing-Home Staffing Forecasting

## Executive summary

Week 9 changed the project from a clustering-centered exploration into a controlled forecasting study. The central question is:

> Can information from historically similar nursing homes improve facility-level CNA staffing forecasts compared with using only the target facility's history?

CNA minutes per resident-day is the primary outcome. RN remains a secondary robustness outcome. The primary evaluation is now a leakage-safe rolling-origin forecast with horizons 1, 3, and 7 days; the old 61-day and 92-day recursive forecasts are retained only as stress tests.

The final Week 9 result is nuanced. Normalized information sharing substantially improves over facility-only Bayesian Ridge in the 64-target Q4 2024 development portfolio, but all-facility pooling and exact size-matched random peers outperform the current similarity-guided rules there. When the frozen methods are scaled to all 667 CNA facilities in retrospective April–May 2025 rolling-origin evaluation, kNN-10 ranks first, but its 0.096 RMSE advantage over facility-only Bayesian Ridge is not statistically conclusive and only 332 facilities improve. The proposed peer-informed MLP remains clearly worse than both the standard MLP and Random Forest. The secondary 674-facility RN analysis finds a small but statistically supported kNN-10 advantage.

Q4 2024 is development-validation evidence and April–May 2025 is retrospective evidence. Neither is untouched confirmation.

## What Week 9 corrected from Week 8

Week 8 established the forecasting scaffold, but its eight-facility portfolio and one peer-count choice were partly informed by the April–May 2025 evaluation period. Pooled models also mixed facilities on their original scales, and the result depended heavily on one stable facility.

Week 9 corrected those weaknesses by:

- repairing and reproducing the Week 8 runner;
- constructing cohorts and target portfolios without using forecast-period outcomes;
- building statewide similarity matrices from historical data only;
- normalizing each facility with statistics fitted only on its permitted history;
- expanding development evaluation from 8 to 64 preforecast-stratified targets;
- comparing facility-only, all-facility, same-cluster, k-nearest-neighbor, and random-peer sharing;
- matching random controls exactly to same-cluster peer counts with 30 draws per target;
- adding all required classical baselines, a standard MLP, and a target-aware peer-informed MLP;
- implementing rolling-origin H1/H3/H7 evaluation without future leakage;
- saving configurations, hashes, cohorts, peers, predictions, metrics, and validation checks.

## Data, cohorts, and chronology

The preflight covers six Florida PBJ quarterly files from Q1 2024 through Q2 2025.

| Item | Result |
| --- | ---: |
| Distinct observed facilities | 697 |
| Eligible CNA facilities for the 2025 benchmark | 667 |
| Eligible RN facilities for secondary analysis | 674 |
| Development-eligible CNA facilities in 2024 | 673 |
| Development target portfolio | 64 |
| Random-control repetitions per target | 30 |
| Reproducibility seed | 42 |

The development chronology is fixed as follows:

| Role | Dates | Permitted use |
| --- | --- | --- |
| Model training | 2024-01-01 to 2024-06-30 | Fit preprocessing and model candidates |
| Peer construction | 2024-07-01 to 2024-09-30 | Build similarity, clusters, and neighbors |
| Development validation | 2024-10-01 to 2024-12-31 | Select and freeze limited settings |
| Later refit | 2024-01-01 to 2025-03-31 | Refit a frozen specification |
| Retrospective evaluation | 2025-04-01 to 2025-05-31 | Historical evidence only; never untouched confirmation |

The target portfolios are deterministic and stratified using only preforecast rating, staffing level, and volatility. The saved audit checks confirm chronological separation, matrix validity, exact random-peer counts, exclusion of each target from its own peer set, complete horizons, and finite core metrics.

## Forecasting framework

At each rolling origin, the pipeline uses only observations that would have been available on that date. Each origin produces forecasts for the next seven days. Results are reported for all horizons 1–7 and separately for H1, H3, and H7.

The local baselines are:

1. previous-day persistence;
2. seven-day seasonal persistence;
3. rolling seven-day mean;
4. Ridge;
5. Bayesian Ridge;
6. Random Forest;
7. a standard facility-only MLP.

Classical sharing comparisons include facility-only, all-facility pooling, same-cluster peers, kNN at k=5/10/20, and exact size-matched random peers. Facility-specific normalization uses the mean and standard deviation estimated from Jan–Jun 2024.

The similarity matrix uses Jul–Sep 2024 only and combines standardized DTW, correlation distance, and staffing-level distance with prespecified weights 0.25, 0.10, and 0.65. Complete-linkage cluster candidates are 20, 25, and 30 clusters.

## Stage 1: April–May 2025 retrospective benchmark

This benchmark uses a Q1 2025 statewide 667-by-667 similarity matrix, 25 clusters, and a 64-facility portfolio. It is a fixed-origin retrospective experiment, not the primary paper evaluation.

| Method | Mean RMSE | Median RMSE | Mean MAE | Beats local RMSE |
| --- | ---: | ---: | ---: | ---: |
| Same-cluster normalized Bayesian Ridge | **9.458** | 8.436 | **7.611** | 62.5% |
| Nearest neighbors, k=20 | 9.595 | 8.573 | 7.747 | 57.8% |
| All-facility normalized Bayesian Ridge | 9.634 | 8.711 | 7.776 | 54.7% |
| Random peers, k=10, 30-draw mean | 9.655 | 8.862 | 7.785 | 48.4% |
| Nearest neighbors, k=10 | 9.676 | 8.501 | 7.804 | 53.1% |
| Nearest neighbors, k=5 | 9.690 | 8.602 | 7.794 | 54.7% |
| Facility-only Bayesian Ridge | 10.100 | **8.328** | 8.186 | reference |
| Rolling seven-day mean | 10.151 | 9.190 | 8.204 | 45.3% |

Same-cluster pooling lowers mean RMSE by 0.642 versus facility-only, but its bootstrap interval includes zero. Against random k=10 peers, same-cluster pooling has a mean advantage of 0.197 RMSE, benefits 68.8% of facilities, and has a bootstrap interval of [-0.364, -0.056]. The unadjusted Wilcoxon p-value is 0.0086, but the Holm-adjusted p-value is 0.103. Facility-only also has a slightly lower median RMSE.

Nominal 90% intervals under-cover for every method. Same-cluster coverage is about 86.0%, and facility-only coverage is about 81.7%; these cannot be called calibrated uncertainty intervals.

Interpretation: the experiment provides an encouraging but heterogeneous retrospective similarity signal. It does not prove that clustering improves forecasts.

## Stage 2: Q4 2024 fixed-origin stress test

The 92-day recursive experiment was used to validate chronology, complete the local baselines, and expose long-horizon instability. It is not the primary operational design.

| Local method | Mean RMSE | Median RMSE | Mean MAE |
| --- | ---: | ---: | ---: |
| Random Forest | **13.707** | **10.674** | **10.185** |
| Rolling seven-day mean | 14.806 | 11.291 | 11.484 |
| Previous-day persistence | 15.850 | 11.655 | 12.449 |
| Seven-day seasonal persistence | 17.256 | 14.058 | 13.111 |
| Bayesian Ridge | 17.562 | 12.271 | 14.078 |
| Ridge | 18.745 | 13.974 | 15.347 |
| Facility-only MLP | 19.243 | 13.429 | 15.387 |

The selected stress-test MLP had hidden layers (32, 16), learning rate 0.001, and L2 penalty 0.001. It beat Random Forest at only 15 of 64 facilities. One smaller candidate displayed severe recursive drift. This supports retaining long fixed-origin forecasts only as robustness stress tests.

## Stage 3: primary Q4 2024 rolling-origin evaluation

The primary Week 9 evaluation uses 86 daily origins and seven forecasts per origin. The table reports mean facility-level RMSE across the 64 targets.

| Method | Overall RMSE | H1 | H3 | H7 | Overall MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| All-facility normalized Bayesian Ridge | **11.919** | **10.669** | **11.886** | **12.452** | **8.663** |
| Exact size-matched random peers | 11.931 | 10.684 | 11.899 | 12.464 | 8.686 |
| kNN Bayesian Ridge, k=10 | 12.053 | 10.716 | 11.998 | 12.647 | 8.853 |
| kNN Bayesian Ridge, k=20 | 12.154 | 10.751 | 12.085 | 12.795 | 8.914 |
| kNN Bayesian Ridge, k=5 | 12.183 | 10.781 | 12.114 | 12.822 | 8.989 |
| Same-cluster Bayesian Ridge, 20 clusters | 12.222 | 10.796 | 12.154 | 12.874 | 9.003 |
| Same-cluster Bayesian Ridge, 25 clusters | 12.226 | 10.807 | 12.167 | 12.865 | 9.015 |
| Same-cluster Bayesian Ridge, 30 clusters | 12.234 | 10.815 | 12.171 | 12.874 | 9.006 |
| Rolling seven-day mean | 12.459 | 11.494 | 12.391 | 12.960 | 8.841 |
| Facility-only Random Forest | 13.160 | 12.476 | 13.154 | 13.423 | 9.645 |
| Facility-only Bayesian Ridge | 13.901 | 12.020 | 13.667 | 14.907 | 10.440 |
| Facility-only MLP | 15.041 | 14.435 | 14.850 | 15.415 | 11.368 |
| Peer-informed MLP | 19.126 | 17.387 | 18.448 | 20.530 | 14.921 |

### Statistical comparisons

| Comparison | Mean RMSE difference | Bootstrap 95% interval | Facilities improved | Adjusted p-value |
| --- | ---: | --- | ---: | ---: |
| All-facility BR − facility-only BR | -1.981 | [-2.771, -1.289] | 71.9% | 0.0000075 |
| Matched random − facility-only BR | -1.970 | [-2.772, -1.260] | 73.4% | 0.0000065 |
| kNN-10 − facility-only BR | -1.847 | [-2.730, -1.051] | 75.0% | 0.0000197 |
| Same-cluster c=20 − facility-only BR | -1.679 | [-2.478, -0.914] | 73.4% | 0.0000391 |
| Same-cluster c=20 − matched random | **+0.291** | [0.076, 0.567] | 40.6% | 0.0264 |
| Facility-only MLP − Random Forest | +1.881 | [0.993, 2.811] | 21.9% | 0.0000030 |
| Peer-informed MLP − standard MLP | +4.085 | [2.194, 6.292] | 29.7% | 0.000374 |
| Peer-informed MLP − Random Forest | +5.966 | [4.037, 8.190] | 17.2% | 0.000000015 |

Negative differences favor the first method. These comparisons show that normalized pooling reliably improves the corresponding local Bayesian Ridge, but the current hard-cluster rule is worse than a random group with exactly the same peer count. The amount and normalization of added data explain more of the gain than the present clustering logic.

## Stage 4: statewide frozen CNA evaluation

After the Q4 settings were frozen, the complete operational comparison was refit through March 2025 and evaluated with rolling-origin seven-day forecasts for April–May 2025 across all 667 eligible CNA facilities. The peer window is Q1 2025, and no April–May outcome changes the model, cluster count, k, architecture, weights, or seed.

| Method | Overall RMSE | H1 | H3 | H7 | Overall MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| kNN Bayesian Ridge, k=10 | **8.822** | **8.171** | **8.790** | **9.151** | **6.908** |
| All-facility normalized Bayesian Ridge | 8.895 | 8.255 | 8.873 | 9.204 | 6.982 |
| Same-cluster Bayesian Ridge, 20 clusters | 8.913 | 8.239 | 8.876 | 9.258 | 6.991 |
| Facility-only Bayesian Ridge | 8.918 | 8.186 | 8.861 | 9.314 | 7.002 |
| Rolling seven-day mean | 9.528 | 9.081 | 9.587 | 9.756 | 7.466 |
| Facility-only MLP | 9.643 | 8.878 | 9.570 | 10.080 | 7.634 |
| Facility-only Random Forest | 9.730 | 8.966 | 9.690 | 10.091 | 7.770 |
| Peer-informed MLP | 11.111 | 10.081 | 10.789 | 11.951 | 8.760 |
| Seven-day seasonal persistence | 11.128 | 11.170 | 11.151 | 11.056 | 8.662 |
| Previous-day persistence | 11.894 | 10.402 | 12.503 | 11.056 | 9.296 |

kNN-10 improves mean RMSE by 0.096 relative to facility-only Bayesian Ridge, but the bootstrap interval is [-0.192, 0.002], the Holm-adjusted Wilcoxon p-value is 0.580, the median difference slightly favors facility-only, and only 332 of 667 facilities improve. All-facility and same-cluster sharing are even closer to the local model and are not statistically conclusive. The large Q4 portfolio gains therefore do not generalize as a broad statewide effect.

The standard MLP has a slightly lower mean RMSE than Random Forest by 0.087, but its bootstrap interval [-0.455, 0.220] includes zero, its median difference favors Random Forest, and it improves only 42.0% of facilities. This does not establish MLP superiority. The peer-informed MLP is worse than the standard MLP by 1.468 RMSE, bootstrap interval [1.078, 1.969], and improves only 28.0% of facilities.

## Calibrated prediction intervals

After point-model settings were frozen, symmetric validation-residual conformal intervals were calibrated from Q4 2024 absolute residuals separately by method and horizon. They were then evaluated retrospectively across the 667-facility April–May 2025 forecasts.

| Method | 80% coverage / width | 90% coverage / width | 95% coverage / width |
| --- | ---: | ---: | ---: |
| All-facility Bayesian Ridge | 84.9% / 25.07 | 93.1% / 36.10 | 96.7% / 47.87 |
| kNN-10 Bayesian Ridge | 86.2% / 25.96 | 93.9% / 37.61 | 97.1% / 49.11 |
| Same-cluster Bayesian Ridge | 86.3% / 26.41 | 94.1% / 38.50 | 97.2% / 50.56 |
| Facility-only Bayesian Ridge | 90.0% / 30.99 | 96.2% / 45.61 | 98.3% / 60.30 |
| Facility-only Random Forest | 86.9% / 28.89 | 94.1% / 42.14 | 96.9% / 56.02 |
| Facility-only MLP | 90.6% / 34.33 | 96.6% / 51.62 | 98.5% / 68.09 |
| Peer-informed MLP | 92.9% / 44.69 | 97.3% / 66.01 | 98.9% / 90.81 |

The former under-coverage problem is corrected in the sense that all reported levels now meet or exceed their nominal target on average, but the intervals are conservative under the temporal shift to 2025. All-facility Bayesian Ridge has the best mean interval score at 80%, 90%, and 95%. The peer-informed MLP intervals are widest and least efficient. These should be described as Q4-calibrated retrospective intervals, not a distribution-free guarantee for a future quarter.

## Stage 5: secondary statewide RN robustness

The RN runner is hard-gated on successful completion of all CNA checks. It transfers the frozen CNA cluster count and neighbor count without RN outcome tuning, uses the prespecified RN similarity weights, and evaluates all 674 RN-eligible facilities.

| Method | Overall RMSE | H1 | H3 | H7 | Overall MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| kNN Bayesian Ridge, k=10 | **6.809** | **6.533** | **6.812** | **6.915** | **5.428** |
| Facility-only Bayesian Ridge | 6.861 | 6.564 | 6.853 | 7.002 | 5.474 |
| Same-cluster Bayesian Ridge, 20 clusters | 6.896 | 6.611 | 6.900 | 7.005 | 5.510 |
| All-facility normalized Bayesian Ridge | 6.915 | 6.639 | 6.921 | 7.017 | 5.521 |
| Facility-only Random Forest | 7.078 | 6.802 | 7.076 | 7.187 | 5.652 |
| Rolling seven-day mean | 8.134 | 7.993 | 8.245 | 8.144 | 6.542 |

kNN-10 lowers mean RMSE by 0.051 relative to facility-only Bayesian Ridge, improves 371 of 674 facilities, and has bootstrap interval [-0.096, -0.005] with Holm-adjusted p=0.029. The gain is statistically detectable but small. Same-cluster and all-facility pooling do not improve RN overall. This secondary result supports a limited nearest-neighbor signal, not a general pooling or cluster advantage.

## Neural models and Q4-only diagnosis

The standard MLP uses the same lag, rolling, calendar, and trend features as the classical models so the model-class comparison remains controlled. Q4 selected `mlp_32_16_l2_1e-4`, with hidden layers (32, 16), learning rate 0.001, and L2 penalty 0.0001.

The peer-informed architecture is:

```text
target features -> target encoder -------------------\
                                                       -> fusion -> target prediction
peer features   -> shared peer encoder -> weighted sum /
```

The peer encoder is shared, aggregation weights depend only on Jul–Sep similarity, and the model predicts the target facility only. This is information sharing/data fusion, not federated learning.

The implementation is technically complete and leakage-safe, but it is not an accuracy improvement. In Q4, its RMSE is 19.126, versus 15.041 for the standard MLP and 13.160 for Random Forest. In the 667-facility 2025 run, it remains worse at 11.111 versus 9.643 and 9.730.

The diagnosis uses Q4 2024 evidence only. The peer model beats the standard MLP at 19 of 64 targets and Random Forest at 11. Its mean disadvantage relative to the standard MLP grows from 2.953 RMSE at H1 to 5.115 at H7. Training-only stopping loss does not predict the degradation. The clearest diagnostic is excessive forecast variability: the correlation between the peer model's prediction-to-actual variability ratio and its RMSE degradation is rho 0.521 (exploratory p approximately 0.000010). This suggests unstable fusion output, but no architecture redesign was performed after viewing 2025 outcomes.

## Positive and negative transfer

kNN-10 improves 48 of 64 Q4 targets relative to facility-only Bayesian Ridge, with mean gain 1.847 and median gain 0.692 RMSE. However, the statewide retrospective run is much less favorable: only 332 of 667 targets improve, mean gain is 0.096, and median gain is -0.004.

No tested preforecast characteristic has an exploratory association with kNN benefit at p<0.05. The strongest weak patterns are historical volatility (Spearman rho 0.200, p=0.113) and mean selected-peer distance (rho -0.200, p=0.113). Rating, cluster compactness, distance to the cluster medoid, and mean same-cluster distance do not show useful evidence in this 64-target sample. Training and peer-window missingness are constant after cohort filtering, so their correlations are undefined.

At statewide scale, lower Q1 CNA staffing level has a small association with larger kNN and same-cluster gains (rho about -0.15, within-rule Holm-adjusted p<0.001). Same-cluster benefit also decreases weakly with volatility (rho -0.119, adjusted p=0.014). These effect sizes are small and do not justify a deterministic selection rule.

## Frozen development selections

Q4 2024 freezes:

- standard MLP: `mlp_32_16_l2_1e-4`;
- cluster count: 20;
- best similarity-guided rule: kNN-10;
- best classical method overall: all-facility normalized Bayesian Ridge;
- composite weights: DTW 0.25, correlation 0.10, level 0.65;
- facility normalization: Jan–Jun 2024 mean and standard deviation;
- seed: 42;
- random peers: control only, never an operational selection.

These choices must not change after viewing 2025 results.

## Scientific conclusion and paper framing

The defensible conclusion is:

> In a 64-target Q4 2024 development portfolio, facility-normalized pooling improves over facility-only Bayesian Ridge, but similarity-guided peers do not beat all-facility or exact size-matched random controls. In statewide retrospective 2025 evaluation, kNN-10 ranks first for CNA and RN, but the CNA advantage is not statistically conclusive and the RN advantage is small. The peer-informed MLP consistently underperforms.

The paper should be framed as a rigorous study of information sharing and negative transfer, not as proof that clustering or deep learning improves nursing-home staffing forecasts. A credible contribution can still be a carefully controlled result showing when generic pooling helps, when similarity selection fails, and which facilities benefit or suffer.

## Remaining work

Completed: all-667 CNA scaling, Q4-derived 80/90/95% interval calibration, Q4-only peer-MLP diagnosis, statewide heterogeneity analysis, and gated all-674 RN robustness.

The sole major scientific stage still blocked is untouched confirmation. Q3 2025 is predefined, and its full primary hypothesis, methods, dates, seed, interval rule, inference, and prohibited changes are frozen in `confirmation_config_q3_2025.json` with SHA-256 `b1e7d096b22c1507f8ff2fdda8a7dc3c430be7b3cb43d39bd966b40f77f96fc6`. The automated preflight confirms that the configuration hash matches, but the required `pbj_data_florida_with_rating_q3_2025.csv` is absent and the worktree is not clean. The preflight refuses confirmation until both conditions are fixed.

## Reproducibility status

The statewide CNA run records Python and package versions, commit `7698b9706a0278d0292951957bc0f42d7759af0a`, a dirty-worktree flag, six input SHA-256 hashes, frozen settings, seed, all 667 targets, peer memberships, compressed daily predictions with intervals, point and interval metrics, paired tests, and ten passing audit checks. The RN run records the corresponding 674-facility artifacts and five passing checks. The outcome label is standardized as “CNA minutes per resident-day.”

The worktree remains dirty because it contains existing Week 8 changes and the new Week 9 work. Those unrelated Week 8 changes were not staged, discarded, or committed. A clean confirmation commit cannot be honestly created until the user decides how those changes should be preserved. This is not currently blocking retrospective analysis, but it is a hard gate before confirmation.

The complete output-by-output review is in [week9_comprehensive_results_analysis.md](week9_comprehensive_results_analysis.md).
