# Week 8 Report: Single-Facility CNA Forecasting Pilot and Cluster-Pooled Bayesian Baseline

## Executive Summary

Week 8 moves from clustering to forecasting. The analysis uses one nursing home facility as a prediction pilot, trains on its Q1 2025 CNA staffing trajectory, and predicts CNA minutes per resident for April-May 2025. This report builds the forecasting scaffold requested after the clustering stage. It now includes simple baselines, regression/tree comparisons, Bayesian ridge models, same-cluster and control pooling comparisons, and a lightweight MC Dropout neural-network uncertainty model. It is still a pilot, not the final Bayesian deep-learning or transfer-learning model.

The selected facility is **LIFE CARE CENTER OF PALM BAY** (`PROVNUM=106060`), a 5-star facility in Brevard County. It belongs to retrospective Week 7 CNA composite cluster **22**, which contains **55** facilities. The primary prediction window contains **61** daily observations.

The best point-accuracy model is **All-facility pooled Bayesian ridge** with MSE **12.84**, RMSE **3.58**, MAE **2.81**, and MIS **32.44**. The best interval-score model is **Random forest ensemble** with MIS **17.61**.

The leakage-aware information-sharing result is nuanced. The **Q1-only peer Bayesian ridge** model is not the best point-accuracy model, but it gives the best interval score among the Bayesian pooling models without using April-May outcomes to define the peer group. Compared with facility-only Bayesian ridge, Q1-only peer pooling **increases MSE by 52.2%**, **reduces MIS by 9.7%**, and does not change 90% interval coverage. Because random-peer and all-facility pooling are also strong, this one-facility result does **not** prove that cluster-specific pooling is superior yet.

A new no-leakage **Q1 local composite-cluster Bayesian ridge** model directly tests the Week 7 idea using only Q1 trajectories. It uses DTW, correlation, and level difference inside a local candidate pool and has MSE **19.48** and MIS **18.36**. This model is methodologically important, but it is not yet performance-superior.

In the 8-facility extension, **facility-only Bayesian ridge** performs best on mean MSE, which reinforces that cluster/peer pooling is not yet proven to improve prediction broadly.

The MC Dropout neural network adds a Bayesian-deep-learning-style result to the Week 8 benchmark. It has MSE **20.27**, coverage **0.77**, and MIS **19.25**. This model is intentionally lightweight and self-contained, but it establishes the neural uncertainty workflow needed for the next version.

Across **30** random-peer repetitions, random pooling has mean MSE **18.11** (SD **5.12**) and mean MIS **31.45** (SD **2.92**). The Q1-only peer model beats **27%** of random-peer repeats on MSE and **100%** on MIS.

Overall, this pilot establishes the forecasting and uncertainty-evaluation framework, but the current evidence does not yet support a strong claim that composite-cluster pooling improves prediction across facilities.

## 1. Purpose

The purpose of this week is to build a prediction pipeline after the clustering stage. Previous work identified groups of facilities with similar CNA and RN staffing trajectories. This report asks whether those clusters can begin to support prediction for a single facility. The immediate task is narrow: use recent historical staffing output from one facility to forecast future CNA minutes per resident and evaluate both point prediction and uncertainty intervals.

The broader research logic is:

1. Cluster facilities using trajectory similarity.
2. Select one facility and establish a baseline forecasting task.
3. Compare simple baselines, regression-style methods, and Bayesian uncertainty-aware methods.
4. Test whether information from facilities in the same cluster improves individual-facility prediction.
5. Use this framework later for Bayesian deep learning or transfer-learning models.

The table below maps the current report to the requested next step.

| Requested item | Current status |
| --- | --- |
| One nursing home facility | Completed. |
| Use 3-4 months of historical performance | Completed using Q1 2025 daily CNA history. |
| Predict next 1-2 months | Completed using April-May 2025. |
| Report MSE | Completed for all models. |
| Report interval accuracy / MIS | Completed for 90% intervals. |
| Regression/tree comparison | Completed with ridge regression, a lightweight regression tree, and a random-forest-style tree ensemble; XGBoost/LightGBM remain future work. |
| Bayesian deep learning | Not completed as a full Bayesian deep learning model; an initial Bayesian-deep-learning-style scaffold is completed with a lightweight MC Dropout neural network, while full PyTorch/Pyro Bayesian neural models remain future work. |
| Share information within cluster | Partially completed as a pilot comparison through Q1 summary peers, Q1 local composite-cluster peers, and retrospective Week 7 cluster pooling; final full pre-forecast composite-cluster sharing remains future work. |
| Compare all-facility and random pooling controls | Completed for Bayesian ridge. |
| Multiple facilities | Extended with a small 8-facility benchmark portfolio; larger all-eligible evaluation remains future work. |

## 2. Selected Facility

The selected facility is **LIFE CARE CENTER OF PALM BAY** (`PROVNUM=106060`), located in PALM BAY, Brevard County. It belongs to Week 7 CNA composite cluster **22**, which contains **55** facilities.

Selection rule: Facility with complete Q1/Q2 coverage, no Q1 zero-day signal, and Q1 mean CNA minutes per resident closest to the Q1 statewide median among eligible facilities. Week 7 Q2 cluster membership is reported only as retrospective context.

| Field | Value |
|---|---:|
| Overall CMS rating | 5.0 |
| Q1 2025 history days | 90 |
| Q2 2025 available days | 91 |
| Primary prediction window | 2025-04-01 to 2025-05-31 |
| Primary prediction days | 61 |
| Facility-only training rows | 76 |
| Q1-only peer training facilities | 55 |
| Q1-only peer training rows | 4180 |
| Q1 local composite-cluster training facilities | 46 |
| Q1 local composite-cluster training rows | 3496 |
| Retrospective Week 7 cluster training facilities | 55 |
| Retrospective Week 7 cluster training rows | 4180 |
| All-facility pooled training facilities | 686 |
| Random-peer pooled training facilities | 55 |
| Q1-only peer group rule | 55 nearest eligible facilities in Q1 summary-feature space, matched to the retrospective Week 7 cluster size for a same-size no-leakage comparison. |
| Q1 local composite-cluster rule | Local no-leakage Q1 composite clustering inside the 140 nearest Q1 historical candidates using 25% DTW, 10% correlation, and 65% level difference. |
| Q1 mean CNA minutes per resident | 132.15 |
| April-May mean CNA minutes per resident | 134.10 |
| Mean change from Q1 to April-May | 1.95 |
| Full Q2 mean CNA minutes per resident | 134.60 |
| Full Q2 standard deviation | 5.24 |
| Full Q2 range | 31.09 |
| Q2 zero-day fraction | 0.000 |

This facility is useful as an initial demonstration case because it has complete Q1 and Q2 coverage and no Q1 zero-day reporting signal. It is also a relatively stable 5-star facility, so it should not be treated as representative of difficult forecasting cases. The model inputs and peer definitions use pre-forecast Q1 information; Q2 completeness is used only to ensure that the holdout window can be evaluated, not to select a facility with favorable April-May outcomes.

## 3. Prediction Design

The training window is Q1 2025 and the primary prediction window is April-May 2025, which matches the requested one-to-two-month future horizon. Forecasts are recursive: after the first future day, lagged features use previous predictions rather than future observed values. This avoids test-period leakage.

A key correction in this version is the treatment of cluster membership. The Week 7 composite clusters were created from Q2 2025 trajectories, so using those clusters directly for April-May prediction would be retrospective and could leak future outcome information. Therefore, the primary leakage-aware pooling comparisons use Q1-only information: one historical peer group from Q1 summary features and one local composite-cluster peer group from Q1 DTW, correlation, and level distance. The Week 7 cluster-pooled model is retained but explicitly labeled as retrospective/oracle context rather than a strict forecasting design.

The Q1 local composite-cluster model uses a 140-candidate pool for the selected facility as a computational compromise: it makes constrained DTW feasible without a fast DTW backend while still giving the local clustering enough candidate facilities. The selected facility's local Q1 composite cluster contains **46** facilities after complete-linkage clustering and cut selection. In the 8-facility extension, Q1 summary-peer and random-peer controls use **55** facilities for comparability, while the local composite model uses a smaller 70-candidate pool for feasible DTW clustering.

The outcome is CNA minutes per resident, computed as:

`CNA minutes per resident = 60 * Hrs_CNA / MDScensus`

The evaluation uses mean squared error (MSE) for point prediction and mean interval score (MIS) for 90% prediction intervals. Lower values are better for both metrics. Coverage reports the fraction of April-May days where the actual value falls inside the 90% prediction interval.

The main evaluation formulas are:

`MSE = mean((actual_t - prediction_t)^2)`

`MIS_alpha = mean((upper_t - lower_t) + (2/alpha)(lower_t - actual_t)I(actual_t < lower_t) + (2/alpha)(actual_t - upper_t)I(actual_t > upper_t))`

For this report, `alpha = 0.10`, corresponding to a 90% prediction interval.

## 4. Models Compared

The pilot compares fourteen models. The first four are simple baselines: historical mean, last-value naive, seasonal naive using the value seven days earlier, and rolling 7-day mean. These baselines are important because staffing trajectories can be locally persistent; a future complex model must outperform them to be worthwhile.

The next three models are regression/tree comparisons: ridge regression with lag and calendar features, a lightweight regression tree, and a random-forest-style ensemble with 40 bootstrap trees. The neural model is a lightweight MC Dropout multilayer perceptron with one hidden layer of 24 units, dropout rate 0.15, 200 Monte Carlo samples at prediction time, 900 full-batch training epochs, and learning rate 0.015. Inputs are standardized using training data only. During recursive prediction, the mean MC Dropout forecast is appended to the history for the next day, and the 90% interval is computed from a normal approximation using MC predictive variance plus training residual variance.

The Bayesian ridge comparisons test information sharing. Facility-only Bayesian ridge trains only on the selected facility. Q1-only peer Bayesian ridge trains on facilities selected from pre-forecast Q1 similarity features. Q1 local composite-cluster Bayesian ridge trains on a local no-leakage composite cluster built from Q1 DTW, correlation, and level difference. All-facility pooled Bayesian ridge tests whether simply adding more data helps. Random-peer pooled Bayesian ridge tests whether any same-size peer group helps. Retrospective Week 7 cluster Bayesian ridge uses the Week 7 Q2 composite cluster only as an oracle/context comparison.

Prediction intervals are constructed consistently from model-specific predictive variance. Historical, seasonal, rolling, ridge, tree, and forest models use residual- or ensemble-based normal intervals fit only from Q1 training data. Bayesian ridge uses posterior predictive variance. MC Dropout uses Monte Carlo predictive variance plus training residual variance. These intervals are preliminary and are not yet conformally calibrated.

The feature set includes lag 1, lag 2, lag 7, lag 14, rolling 7-day mean, rolling 14-day mean, rolling 7-day standard deviation, weekend indicator, day-of-week sine and cosine terms, and a forecast-step trend term.

## 5. Results

| model | mse | rmse | mae | coverage_90 | mean_interval_width_90 | mis_90 |
| --- | --- | --- | --- | --- | --- | --- |
| All-facility pooled Bayesian ridge | 12.845 | 3.584 | 2.807 | 1.000 | 32.436 | 32.436 |
| Random-peer pooled Bayesian ridge | 13.347 | 3.653 | 2.838 | 1.000 | 33.482 | 33.482 |
| Ridge regression | 13.755 | 3.709 | 2.887 | 1.000 | 18.380 | 18.380 |
| Bayesian ridge | 13.755 | 3.709 | 2.887 | 1.000 | 19.651 | 19.651 |
| Retrospective Week 7 cluster Bayesian ridge | 15.434 | 3.929 | 3.113 | 1.000 | 25.278 | 25.278 |
| Random forest ensemble | 15.505 | 3.938 | 3.165 | 1.000 | 17.610 | 17.610 |
| Q1 local composite-cluster Bayesian ridge | 19.476 | 4.413 | 3.627 | 1.000 | 18.360 | 18.360 |
| MC Dropout neural net | 20.274 | 4.503 | 3.633 | 0.770 | 11.893 | 19.247 |
| Rolling 7-day mean | 20.566 | 4.535 | 3.635 | 0.967 | 21.397 | 22.514 |
| Q1-only peer Bayesian ridge | 20.940 | 4.576 | 3.860 | 1.000 | 17.741 | 17.741 |
| Last value naive | 21.834 | 4.673 | 3.806 | 0.984 | 22.560 | 22.837 |
| Seasonal naive 7-day | 22.714 | 4.766 | 3.659 | 0.984 | 27.211 | 27.592 |
| Historical mean | 24.691 | 4.969 | 4.053 | 0.967 | 19.594 | 20.168 |
| Regression tree | 25.298 | 5.030 | 4.164 | 0.852 | 15.284 | 20.124 |

The best point-prediction model is **All-facility pooled Bayesian ridge** with MSE **12.84**, RMSE **3.58**, MAE **2.81**, 90% coverage **1.00**, and MIS **32.44**.

The facility-only Bayesian ridge model has MSE **13.76**, 90% coverage **1.00**, and MIS **19.65**. Its point predictions are competitive for this stable facility, which is a useful reminder that a clean single facility can sometimes be forecast well without borrowing much information.

The Q1-only peer Bayesian ridge model has MSE **20.94**, 90% coverage **1.00**, and MIS **17.74**. This is the primary no-leakage peer-pooling result because the peer group is built only from Q1 data. It improves interval score relative to several alternatives, but it does not improve point MSE for this facility. The retrospective Week 7 cluster Bayesian ridge model has MSE **15.43**, 90% coverage **1.00**, and MIS **25.28**, but it should not be interpreted as a strict forecasting result because the Week 7 cluster was built from Q2 trajectories.

The Q1 local composite-cluster Bayesian ridge model has MSE **19.48**, 90% coverage **1.00**, and MIS **18.36**. This model is the closest Week 8 bridge to the Week 7 composite-clustering idea while avoiding April-May leakage. The current local composite-cluster result is methodologically important but not yet performance-superior; it needs full-state Q1 recomputation and multi-facility testing before it can support a stronger prediction claim.

The random forest ensemble has the best MIS in the selected-facility pilot, with MIS **17.61**. This suggests stronger tree-based baselines may be competitive for interval prediction and should remain in the next benchmark.

Ridge regression and Bayesian ridge have the same point predictions in this implementation because the Bayesian ridge posterior mean is the ridge solution under the same Gaussian prior/penalty. Their difference is uncertainty: Bayesian ridge additionally estimates posterior predictive variance and therefore produces different interval metrics.

The MSE-versus-MIS tradeoff is important. Random-peer and all-facility pooled Bayesian ridge have the best point accuracy, but their 100% coverage comes with very wide intervals, so their MIS is relatively high. Q1-only peer pooling has worse point accuracy, but it has the best MIS among Bayesian pooling models because it keeps full coverage with a much narrower interval. This means the current one-facility result supports the value of evaluating both point accuracy and interval quality, but it does not yet prove that the chosen peer/cluster definition is better than broader or random pooling.

The repeated random-peer control is important because one random peer group can be lucky. The current repeated-control result is:

Across **30** random-peer repetitions, random pooling has mean MSE **18.11** (SD **5.12**) and mean MIS **31.45** (SD **2.92**). The Q1-only peer model beats **27%** of random-peer repeats on MSE and **100%** on MIS.

The model groups can be summarized as follows:

| Model group | Best role | Current finding |
| --- | --- | --- |
| Simple local-history baselines | Persistence benchmark | Rolling/last-value baselines remain competitive and set a useful minimum bar. |
| Facility-only ridge/Bayesian ridge | Clean single-facility baseline | Facility-only Bayesian ridge has MSE 13.76 and MIS 19.65; it is strong for this stable facility. |
| Q1-only peer pooling | No-leakage peer-sharing test | Worse MSE than facility-only, but better Bayesian interval score with MIS 17.74; not yet evidence of better point forecasting. |
| Q1 local composite clustering | No-leakage bridge to Week 7 method | Uses Q1 DTW/correlation/level clustering; MSE 19.48, MIS 18.36. |
| Random forest ensemble | Stronger tree-based baseline | Best interval-score model in the selected facility with MIS 17.61. |
| Random/all-facility pooling | Generic pooling controls | Best point accuracy in the single-facility pilot, but intervals are wide and cluster-specific value is not proven. |
| MC Dropout neural net | Neural uncertainty scaffold | Bayesian-deep-learning-style baseline; under-covers with coverage 0.77. |

Coverage alone is not enough. Some models reach very high coverage by producing wide intervals, while other models produce sharper intervals but miss too often. Therefore, MSE, coverage, interval width, and MIS should be read together.

| Model type | Point accuracy | Coverage | Interval width | Interpretation |
| --- | --- | --- | --- | --- |
| All-facility pooled Bayesian ridge | Strong in selected facility | High | Wide | Good MSE, but less sharp uncertainty intervals. |
| Random forest ensemble | Moderate | High | Narrower | Best selected-facility MIS; tree baselines deserve stronger follow-up. |
| Q1-only peer Bayesian ridge | Weaker | High | Narrow | Good Bayesian interval score, but not evidence of better point forecasting. |
| MC Dropout neural net | Moderate | Low | Narrow | Useful neural scaffold, but under-calibrated. |

## 6. Multi-Facility Extension

To reduce dependence on one stable facility, the pipeline now also evaluates a small portfolio of **8** facilities selected to cover different roles such as stable high-rating, low-rating, high-volatility, large-shift, low-level, high-level, and test-period volatile cases. This is still not a full generalization study, but it is a stronger diagnostic than one facility alone.

| model | facilities | mean_mse | median_mse | mean_nrmse | median_nrmse | mean_mis | median_mis | mean_coverage_90 | median_coverage_90 | mse_win_count | mis_win_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bayesian ridge | 8 | 1226.946 | 583.640 | 0.167 | 0.126 | 162.654 | 113.391 | 0.695 | 0.730 | 4 | 3 |
| Q1-only peer Bayesian ridge | 8 | 2513.439 | 1088.995 | 0.249 | 0.149 | 401.724 | 185.536 | 0.598 | 0.705 | 0 | 1 |
| Q1 local composite-cluster Bayesian ridge | 8 | 2654.613 | 1069.869 | 0.254 | 0.149 | 434.147 | 188.279 | 0.594 | 0.689 | 2 | 1 |
| Random-peer pooled Bayesian ridge | 8 | 3132.832 | 1272.968 | 0.272 | 0.167 | 527.015 | 278.297 | 0.535 | 0.492 | 0 | 0 |
| All-facility pooled Bayesian ridge | 8 | 3165.303 | 1230.966 | 0.277 | 0.158 | 555.308 | 267.481 | 0.527 | 0.459 | 1 | 0 |
| Rolling 7-day mean | 8 | 3971.372 | 1393.297 | 0.305 | 0.171 | 347.150 | 188.685 | 0.744 | 0.820 | 1 | 3 |

The multi-facility table should be read as a pilot diagnostic, not as a final model ranking. It helps reveal whether single-facility conclusions are stable across several facility types. The portfolio includes difficult high-volatility and large-shift facilities, so average MSE is much larger than the selected stable facility. Because MSE is scale-dependent, the table also reports normalized RMSE (`mean_nrmse` and `median_nrmse`), computed as RMSE divided by each facility's actual mean CNA minutes per resident in the evaluation window. Median metrics and per-facility results should be interpreted alongside mean metrics because mean MSE is sensitive to difficult cases. Per-facility results are saved in `multi_facility_model_results.csv`.

In this small portfolio, Q1 local composite-cluster pooling is close to Q1 summary-peer pooling but does not outperform it on mean MSE or mean MIS in the standardized 55-peer comparison. Both remain worse than facility-only Bayesian ridge. Facility-only Bayesian ridge has the lowest mean MSE and the most MSE wins. That finding strengthens the caution in this report: the current evidence supports the forecasting scaffold and pooling controls, but it does not yet show that Q1 peers or retrospective clusters improve prediction broadly.

## 7. Key Interpretation

There are four main findings from Week 8:

1. **The prediction task is now operational.** The pipeline creates a training window, a future test window, recursive forecasts, MSE, coverage, MIS, daily predictions, and figures.
2. **Pooling can help in the selected facility, but the 8-facility extension does not yet show broad pooling benefit.** Facility-only Bayesian ridge performs best on mean MSE across the small portfolio, so cluster-specific value remains unproven.
3. **Leakage-aware controls are now included.** Q1-only summary peer pooling, Q1 local composite-cluster pooling, all-facility pooling, random-peer pooling, and retrospective Week 7 cluster pooling are reported separately. This prevents the report from overclaiming based on a Q2-derived cluster.
4. **The neural uncertainty model is now present but preliminary.** MC Dropout provides a Bayesian-deep-learning-style baseline, but it is still a small MLP rather than the final PyTorch/Pyro Bayesian model.

This result should be presented carefully. The strongest conclusion is not that the Bayesian, neural, or cluster method is already best. The strongest conclusion is that the evaluation scaffold is now leakage-aware, uncertainty-aware, and able to test whether cluster-based information sharing is truly better than generic pooling.

The main contribution of Week 8 is not a final superior model, but a leakage-aware forecasting benchmark that can now test whether pre-forecast cluster-based information sharing improves individual-facility prediction.

## 8. Generated Output Files

The Week 8 pipeline writes the following reproducible outputs:

| Output | Purpose |
| --- | --- |
| `selected_facility_metadata.csv` | Facility identity, cluster membership, data coverage, and staffing summary. |
| `selected_facility_q1_history.csv` | Q1 2025 daily CNA history used for facility-only training. |
| `selected_facility_q2_actual.csv` | April-May 2025 actual CNA values used for evaluation. |
| `selected_facility_training_features.csv` | Facility-only supervised lag/calendar feature table. |
| `q1_only_peer_group.csv` | No-leakage Q1-only historical peer group used for the primary peer-pooling comparison. |
| `q1_only_peer_training_features.csv` | Q1-only peer pooled training rows. |
| `q1_local_composite_cluster_group.csv` | Local no-leakage Q1 composite cluster built from DTW, correlation, and level distance. |
| `q1_local_composite_cluster_training_features.csv` | Q1 local composite-cluster pooled training rows. |
| `retrospective_week7_cluster_training_features.csv` | Week 7 Q2 cluster pooled rows, retained only as retrospective/oracle context. |
| `all_facility_training_features.csv` | All eligible Q1 facilities used as a broad pooling control. |
| `random_peer_training_features.csv` | Random same-size peer group used as a pooling control. |
| `random_peer_repeat_results.csv` | Thirty random-peer repetitions used to assess whether one random group was lucky. |
| `multi_facility_portfolio.csv` | Small portfolio of facilities selected for broader diagnostic evaluation. |
| `multi_facility_model_results.csv` | Per-facility model metrics for the portfolio benchmark. |
| `multi_facility_model_summary.csv` | Average and median performance across the portfolio benchmark. |
| `multi_facility_q1_local_composite_cluster_groups.csv` | Local Q1 composite-cluster membership details for each facility in the 8-facility benchmark. |
| `daily_predictions.csv` | Daily predictions, 90% intervals, errors, and coverage flags for every model. |
| `model_metrics.csv` | Model-level MSE, RMSE, MAE, coverage, interval width, and MIS. |

These files make the pilot auditable: the report summarizes the findings, while the CSV outputs preserve the day-level predictions and model inputs needed for follow-up checks.

## 9. Figures

![](week8_figures/week8_selected_facility_prediction.png)

*Figure 1. Selected-facility prediction. Q1 history is used to forecast April-May CNA minutes per resident; the best model tracks the central level but cannot fully capture every daily spike.*

![](week8_figures/week8_model_forecast_comparison.png)

*Figure 2. Model comparison over the prediction window. Simple local-history models remain strong, while Q1-only peer, Q1 local composite-cluster, and MC Dropout models show uncertainty-aware extensions.*

![](week8_figures/week8_model_metrics.png)

*Figure 3. MSE and MIS comparison. Pooling controls perform strongly, so future work must show that cluster-based pooling beats all-facility and random-peer pooling across multiple facilities.*

![](week8_figures/week8_cluster_context.png)

*Figure 4. Retrospective Week 7 cluster context. The selected facility is compared against the Q2-derived Week 7 cluster band; this figure is descriptive context, not a no-leakage forecasting input.*

![](week8_figures/week8_multi_facility_summary.png)

*Figure 5. Multi-facility benchmark summary. Facility-only Bayesian ridge has the strongest mean MSE in this small portfolio, while Q1 local composite clustering remains close to Q1 summary peers but is not yet superior overall.*

## 10. Limitations

The analysis now includes a small multi-facility extension, but it is still not a full generalization study. The portfolio is intentionally diverse, yet the final manuscript should evaluate all eligible facilities or a much larger prespecified sample.

The MC Dropout neural network is a lightweight self-contained neural uncertainty model, not the final Bayesian deep learning implementation. A stronger version should use PyTorch or Pyro, test MLP and recurrent architectures, and tune dropout/architecture on a validation period.

The interval results should be interpreted as preliminary. Coverage is not yet well calibrated: several Bayesian ridge pooling models achieve 100% coverage because their intervals are wide, while MC Dropout and the regression tree under-cover. Future models should improve calibration rather than simply maximize coverage, using split-conformal or residual calibration and reporting coverage at 80%, 90%, and 95%.

The Week 7 cluster-pooled result is retrospective because the Week 7 cluster was built from Q2 trajectories. The no-leakage Q1 local composite-cluster result is the closest current bridge to the Week 7 method, but it is built inside a local candidate pool rather than by recomputing the full statewide Q1 composite distance matrix. A stronger next version should rebuild full composite clusters using only data available before each prediction window.

## 11. Next Step

The immediate next step is to keep this benchmark and scale it in priority order: first rebuild full statewide composite clusters using only pre-forecast data, then keep the Q1 composite-cluster model in the multi-facility benchmark, expand from the current 8-facility portfolio to a larger prespecified sample or all eligible facilities, calibrate prediction intervals, and finally strengthen the Bayesian deep learning models. The next model should still report MSE, coverage, and MIS, but it should compare facility-only, pre-forecast same-cluster, all-facility, random-peer, and nearest-neighbor pooling settings.

The selected facility remains useful as a clean demonstration case, but the next report should focus more on the expanded facility portfolio rather than depending on one example.
