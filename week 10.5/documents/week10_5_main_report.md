# Week 10.5 main report

## 1. The question and the main findings

**Question:** Why do some single-facility CNA forecasts work better than others? What can training and validation tell us before we look at Q4?

We kept Week 10's 15 facilities, 11 models and saved Q4 forecasts. Week 10.5 adds the original Jan-Jun training fits, genuine Jul-Sep validation predictions and facility-level checks. We did not retune models or replace predictions.

- AR(p) has the lowest pooled Q4 H1 MAE: **8.59 CNA minutes per resident-day**. It also has the lowest H1-H10 aggregate MAE, 9.31.
- Model rankings change across facilities and periods. Some changes matter; others are nearly ties.
- The exact validation winner matches the Q4 winner in **1 of 15 facilities**. That does not mean validation is useless. Section 5 shows how much extra Q4 error each validation choice actually had.

**Next step:** Review these diagnostics, compare models with the same candidate inputs, then plan prediction intervals. After that, decide whether to add more facilities or test information sharing.

## 2. Inputs and the timeline

We forecast **CNA minutes per resident-day**: 60 times reported CNA hours divided by resident census. The data are daily Florida PBJ records from 2024. Each facility is modeled on its own. The sample includes five small, five medium and five large facilities. Their names and full settings are at the end, so the results can come first.

### What each of the 11 models receives

| Model | Exact inputs | Input count |
| --- | --- | --- |
| Persistence | Most recent actual y(t) | 1 |
| Seasonal naive | At H1, y(t-6); longer paths repeat last seven days | 1 at H1; 7-day pattern for path |
| AR(p) | p consecutive CNA lags, most recent first | Selected p = 1, 7 or 14 |
| SARIMA | Univariate CNA history; native AR/MA/seasonal state | No fixed tabular feature count |
| Ridge | 14 lags + mean7 + mean14 + std7 | 17 |
| Lasso | Same 17 inputs | 17 |
| Decision Tree | Same 17 inputs | 17 |
| Random Forest | Same 17 inputs | 17 |
| Gradient Boosting | Same 17 inputs (histogram boosting) | 17 |
| SVR | Same 17 inputs; RBF kernel, not a linear model | 17 |
| MLP | Same 17 inputs | 17 |

For a forecast made after observing day t, the shared supervised input is:

`X_{i,t} = [y_{i,t}, ..., y_{i,t-13}, mean7_{i,t}, mean14_{i,t}, std7_{i,t}]`

That is **14 lags + 3 summaries = 17 inputs**. The newest lag comes first. mean7 and mean14 average the last 7 and 14 days; std7 is the population standard deviation of the last 7 days (ddof=0). AR uses only its selected p lags. SARIMA uses its own time-series formulation. Using the same facility data therefore does not mean every model uses the same features.

### How fitting, validation and Q4 differ

| Period | Model fit | H1 targets used for error | What it tells us |
| --- | --- | --- | --- |
| Training | Jan-Jun | Jan 15-Jun 30: 168 days | How the model fits data it trained on |
| Validation | Same Jan-Jun fit | Jul 1-Sep 30: 92 days | How it predicts new days; used to choose settings |
| Q4 | Final refit on Jan-Sep | Oct 10-Dec 22: 74 days | Saved forecasts on the original common target dates |

Settings were chosen separately for each facility and model using **validation H1 MAE**. Parameters then stayed fixed during Q4, while observed history updated between origins. Q4 uses more fitting data than validation, so an error change can reflect both the new period and the refit.

Training fit is an **in-sample check**, not evidence of forecasting accuracy. Validation uses only the Jan-Jun fit, never the Jan-Sep refit. The naive baselines have no fitted parameters. All supervised models use the same 14-day warm-up.

The plots show every saved Q4 H1 prediction, Oct 1-Dec 22. Error tables use Oct 10-Dec 22 to match Week 10's H1-H10 comparison. H1 targets after Dec 22 were not saved because each origin needed a complete ten-day path.

## 3. What the H1 heatmaps show

All three heatmaps use the same model order, facility order and color scale. Every cell is **absolute MAE in CNA minutes per resident-day**, not a gap from a winner. Lower is better. Find a facility's row in each period, then check its curves in the cases or appendix.

![1a: Training H1 error](../visualizations/figures/01_training_h1_absolute_mae.png)

*Figure 1a: Training H1 error. Jan-Jun fitted values. These show training fit, not performance on unseen days.*


![1b: Validation H1 error](../visualizations/figures/01_validation_h1_absolute_mae.png)

*Figure 1b: Validation H1 error. Jul-Sep predictions from the Jan-Jun fit. This period was used to choose settings, so it is not an independent test.*


![1c: Q4 H1 error](../visualizations/figures/01_q4_h1_absolute_mae.png)

*Figure 1c: Q4 H1 error. Unchanged Q4 predictions from the final Jan-Sep refit. Both the period and the amount of fitting data differ from validation.*


## 4. Five facility cases

These examples were chosen after reviewing the saved results. They help explain the benchmark; they are not a rule for choosing a deployed model. Each plot uses the same vertical scale across its three periods. The [appendix](week10_5_appendix.html#choose-a-facility) covers all 15 facilities and all 11 models.

### Case 1. AR has the lowest saved Q4 H1 error here: 105634 (medium)

**Pattern:** Mean staffing is 126.3 in training, 130.6 in validation and 129.3 in the scored Q4 window. The daily standard deviations are 7.7, 9.3 and 10.3. The curves show whether these changes come from spikes or a more sustained shift.

[See every model for facility 105634](week10_5_appendix.html#facility-105634).

![Case 1: 105634, medium, H1](../visualizations/figures/04_ar_winner_105634.png)

*Figure Case 1: 105634, medium, H1. Top: training fit. Middle: genuine validation predictions. Bottom: saved Q4 H1 forecasts. All periods share a vertical scale; Q4 uses the final Jan-Sep refit.*


**Where it misses:** The largest scored Q4 H1 miss for AR(p) is on Oct 23: actual 159.8, predicted 135.3, error 24.6. Its Q4 prediction standard deviation is 5.3, compared with 10.3 for actual staffing.

**How errors change:** H1 MAE, in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| AR(p) | 5.60 | 6.99 | 6.52 |
| Gradient Boosting | 3.17 | 7.79 | 7.03 |
| Random Forest | 2.81 | 7.26 | 7.36 |
| MLP | 5.02 | 7.32 | 7.44 |
| Persistence | 6.94 | 8.39 | 8.17 |

**What we learned:** AR had the lowest Q4 H1 MAE here: **6.52**, compared with **7.03 for Gradient Boosting**. Its validation MAE was 6.99, also below Gradient Boosting's 7.79. AR is a useful simple reference for this facility. The supervised models had more inputs, but that did not give them lower Q4 error here.

### Case 2. A regularized linear model improves on AR here: 105149 (small)

**Pattern:** Mean staffing is 138.9 in training, 126.6 in validation and 121.7 in the scored Q4 window. The daily standard deviations are 37.2, 7.8 and 12.0. The curves show whether these changes come from spikes or a more sustained shift.

[See every model for facility 105149](week10_5_appendix.html#facility-105149).

![Case 2: 105149, small, H1](../visualizations/figures/05_regularized_linear_105149.png)

*Figure Case 2: 105149, small, H1. Top: training fit. Middle: genuine validation predictions. Bottom: saved Q4 H1 forecasts. All periods share a vertical scale; Q4 uses the final Jan-Sep refit.*


**Where it misses:** The largest scored Q4 H1 miss for Ridge is on Oct 10: actual 89.9, predicted 127.3, error 37.4. Its Q4 prediction standard deviation is 6.5, compared with 12.0 for actual staffing.

**How errors change:** H1 MAE, in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| AR(p) | 11.99 | 7.91 | 10.30 |
| Ridge | 12.95 | 7.53 | 9.13 |
| Lasso | 12.09 | 7.45 | 9.65 |
| SVR | 8.96 | 6.23 | 11.10 |

**What we learned:** Training was much more variable: its daily standard deviation was **37.2**, compared with 7.8 in validation and 12.0 in Q4. Ridge improved on AR in Q4, **9.13 versus 10.30 MAE**. The large training spike and quieter later periods matter when reading the curves. We cannot yet separate the benefit of the extra summary features from the benefit of regularization.

### Case 3. A nonlinear model improves on AR here: 105631 (large)

**Pattern:** Mean staffing is 147.1 in training, 128.2 in validation and 126.0 in the scored Q4 window. The daily standard deviations are 12.1, 29.6 and 10.0. The curves show whether these changes come from spikes or a more sustained shift.

[See every model for facility 105631](week10_5_appendix.html#facility-105631).

![Case 3: 105631, large, H1](../visualizations/figures/06_nonlinear_105631.png)

*Figure Case 3: 105631, large, H1. Top: training fit. Middle: genuine validation predictions. Bottom: saved Q4 H1 forecasts. All periods share a vertical scale; Q4 uses the final Jan-Sep refit.*


**Where it misses:** The largest scored Q4 H1 miss for SVR is on Dec 14: actual 160.0, predicted 125.1, error 34.8. Its Q4 prediction standard deviation is 4.8, compared with 10.0 for actual staffing.

**How errors change:** H1 MAE, in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| AR(p) | 6.81 | 14.80 | 9.33 |
| SVR | 4.43 | 22.89 | 7.16 |
| SARIMA | 7.18 | 15.48 | 7.91 |
| Random Forest | 3.67 | 22.86 | 9.58 |
| MLP | 6.71 | 15.27 | 11.10 |

**What we learned:** The ranking reversed. SVR was worse than AR in validation, **22.89 versus 14.80 MAE**, but better in Q4, **7.16 versus 9.33**. Read this reversal alongside the staffing-pattern change and the Jan-Sep refit. It is a reason to check stability across periods, not a reason to choose SVR from Q4 after the fact.

### Case 4. The two lowest Q4 H1 errors are almost tied: 105937 (medium)

**Pattern:** Mean staffing is 139.5 in training, 124.1 in validation and 124.4 in the scored Q4 window. The daily standard deviations are 16.0, 11.8 and 10.4. The curves show whether these changes come from spikes or a more sustained shift.

[See every model for facility 105937](week10_5_appendix.html#facility-105937).

![Case 4: 105937, medium, H1](../visualizations/figures/07_near_tie_105937.png)

*Figure Case 4: 105937, medium, H1. Top: training fit. Middle: genuine validation predictions. Bottom: saved Q4 H1 forecasts. All periods share a vertical scale; Q4 uses the final Jan-Sep refit.*


**Where it misses:** The largest scored Q4 H1 miss for Ridge is on Nov 23: actual 93.6, predicted 123.7, error 30.1. Its Q4 prediction standard deviation is 5.9, compared with 10.4 for actual staffing.

**How errors change:** H1 MAE, in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| AR(p) | 9.87 | 9.36 | 8.82 |
| Ridge | 9.70 | 9.71 | 8.41 |
| Lasso | 9.69 | 9.72 | 8.42 |
| SVR | 1.55 | 11.21 | 13.28 |

**What we learned:** Ridge and Lasso differ by only **0.003 MAE** in Q4. Their predictions and errors are very close, so the winner label carries little practical weight here. This is why an error gap is more informative than counting exact winners. We have not tested whether the small difference is statistically reliable.

### Case 5. A good training fit does not guarantee future accuracy: 105666 (large)

**Pattern:** Mean staffing is 132.4 in training, 136.0 in validation and 130.2 in the scored Q4 window. The daily standard deviations are 7.7, 9.8 and 8.4. The curves show whether these changes come from spikes or a more sustained shift.

[See every model for facility 105666](week10_5_appendix.html#facility-105666).

![Case 5: 105666, large, H1](../visualizations/figures/08_training_gap_105666.png)

*Figure Case 5: 105666, large, H1. Top: training fit. Middle: genuine validation predictions. Bottom: saved Q4 H1 forecasts. All periods share a vertical scale; Q4 uses the final Jan-Sep refit.*


**Where it misses:** The largest scored Q4 H1 miss for Gradient Boosting is on Nov 27: actual 115.6, predicted 133.4, error 17.8. Its Q4 prediction standard deviation is 4.5, compared with 8.4 for actual staffing.

**How errors change:** H1 MAE, in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| AR(p) | 5.71 | 7.05 | 6.36 |
| Gradient Boosting | 1.88 | 7.07 | 6.74 |
| Ridge | 5.62 | 7.09 | 6.17 |
| Random Forest | 2.76 | 6.90 | 6.32 |
| MLP | 4.08 | 7.14 | 6.96 |

**What we learned:** Boosting's MAE rises from **1.88 in training to 7.07 in validation**, then remains higher at **6.74 in Q4**. The gap was already visible before Q4. Its close training fit did not carry over to new days. Overfitting and a changed staffing pattern are possible explanations; these diagnostics do not separate them.

## 5. What does a changed winner actually cost?

The lowest-error validation model matches the exact Q4 winner in 1 of 15 facilities. **This does not show that validation selection is useless.** Two models can be close enough that their order changes without a large change in error.

For each facility, we took the model with the lowest saved validation H1 MAE and looked up its already-saved Q4 H1 MAE. We did not fit it again. The last column is its Q4 MAE minus that of the observed Q4 winner. All values use the same Q4 target dates and CNA minutes per resident-day.

| Facility | Validation choice | Q4 winner | Q4 MAE: choice | Q4 MAE: winner | Extra Q4 MAE |
| --- | --- | --- | --- | --- | --- |
| 105149 | SVR | Ridge | 11.097 | 9.128 | 1.968 |
| 105875 | SVR | Random Forest | 14.662 | 13.709 | 0.953 |
| 105886 | SARIMA | Lasso | 15.013 | 14.773 | 0.240 |
| 106055 | Lasso | SVR | 19.396 | 18.111 | 1.284 |
| 106113 | SARIMA | SARIMA | 12.416 | 12.416 | 0.000 |
| 105250 | SARIMA | SVR | 7.891 | 6.723 | 1.169 |
| 105379 | Lasso | SARIMA | 4.111 | 3.629 | 0.482 |
| 105578 | Ridge | SARIMA | 5.919 | 5.491 | 0.428 |
| 105634 | SARIMA | AR(p) | 7.123 | 6.525 | 0.599 |
| 105937 | Persistence | Ridge | 11.216 | 8.415 | 2.802 |
| 105454 | AR(p) | Persistence | 2.536 | 2.373 | 0.163 |
| 105631 | AR(p) | SVR | 9.327 | 7.162 | 2.165 |
| 105666 | Random Forest | Ridge | 6.319 | 6.172 | 0.148 |
| 105855 | SARIMA | Ridge | 2.327 | 2.315 | 0.012 |
| 106093 | SARIMA | SVR | 6.953 | 5.514 | 1.439 |

The median extra error is **0.599**, with a range of 0.000 to 2.802. In 7 of 15 facilities, the gap is no more than half a CNA minute per resident-day. Some gaps are much smaller, while others are larger. Half a minute is only a reading aid here, not an established threshold for operational importance.

The Q4 winner is a **retrospective comparison**, not a deployable selection rule. We must not choose a baseline from Q4 outcomes and then present its score on the same Q4 data as an independent result. The table helps judge the size of the ranking changes; it does not prove a selection rule will work in another quarter.

## 6. Predicting tomorrow is different from predicting ten days ahead

A daily H1 forecast predicts tomorrow from actual staffing through today. Tomorrow's new actual then enters the next daily forecast. In a fixed-origin ten-day path, the origin stays fixed. Lag-based models use their earlier predictions for the later inputs and update the rolling summaries from that mixed history.

For a Nov 1 origin, H1 targets Nov 2 using actuals through Nov 1. H2 targets Nov 3 using the Nov 2 prediction as its newest lag, followed by the Nov 1 actual and older values. It does not use the actual Nov 2 staffing. SARIMA instead uses its native multi-step forecast. Neither approach sees future actuals within a path.

![2: Same dates, different information](../visualizations/figures/09_daily_h1_vs_fixed_origin.png)

*Figure 2: Same dates, different information. AR(p) for one facility and the same Nov 2-11 targets. Daily H1 receives new actuals; the fixed Nov 1 path does not. This example explains the task, not the overall model ranking.*


`ŷ_{i,t+1} = f_m(X_{i,t})`

`ŷ_{i,t+h} = f_m(updated X_{i,t+h-1}), h > 1`

`ŷ_{i,t+2} = f_m(ŷ_{i,t+1}, y_{i,t}, y_{i,t-1}, ...; updated rolling summaries)`

All settings were selected using **H1 validation**, then evaluated at H1-H10. We are testing how H1-selected configurations behave farther ahead, not finding a separately optimal H7 or H10 configuration.

![3a: Q4 H2 error](../visualizations/figures/02_q4_h2_absolute_mae.png)

*Figure 3a: Q4 H2 error. Absolute MAE on the same target dates as H1. Settings were selected for H1, not H2.*


![3b: Q4 H3 error](../visualizations/figures/02_q4_h3_absolute_mae.png)

*Figure 3b: Q4 H3 error. The same target dates and model settings. This is a separate horizon, not an H3-tuned experiment.*


<details>
<summary>H1-H10 results and how to read the old Figure 6</summary>

![4a: H1-H10 aggregate error](../visualizations/figures/03_aggregate_absolute.png)

*Figure 4a: H1-H10 aggregate error. Each cell averages MAE across H1-H10 on common target dates. It is not an H1-only comparison.*


![4b: Zero gap does not mean zero error](../visualizations/figures/03_aggregate_gap.png)

*Figure 4b: Zero gap does not mean zero error. Each cell subtracts its row winner from the H1-H10 aggregate. Zero means no extra error relative to that observed winner, not a perfect forecast.*


</details>

## 7. What to do next

1. **Review the diagnostics.** Check the staffing spikes, changes between periods and cases with low training error but larger validation error.
2. **Compare the same candidate inputs.** Start with a controlled feature comparison before deciding whether a gain comes from the model or its representation. Keep the current benchmark unchanged as the reference.
3. **Plan prediction intervals.** Set aside suitable calibration data, then report 80%, 90% and 95% coverage, width and interval score. This report does not yet claim calibrated intervals.
4. **Then consider expanding the study.** More facilities or information sharing may be useful, but they should follow the feature and uncertainty checks, not come first.

Three limits stay important: training fit is in-sample; validation was used for tuning; and Q4 has already been inspected, so it is not untouched confirmation. The sample is not a statewide representative estimate. Its size groups use Q2 2025 certified beds as a later proxy, not verified 2024 capacity.

The patterns suggest questions about overfitting, staffing changes and feature redundancy. They do not establish those causes. Week 10's checks of zero and extreme values remain separate from the primary results.

This is a retrospective study that assumes daily staffing is available at each forecast origin. A real-time system would need timely access to that information.

**Questions for the meeting:** Which facility cases should guide the next comparison? Should we compare lags alone with lags plus summaries first? Which separate period should we reserve for interval calibration and later evaluation?

## 8. Supporting details

The main findings are above. The [facility appendix](week10_5_appendix.html#choose-a-facility) has an ID-based contents list and all 60 plots. The [technical report](week10_5_technical_report.md) contains the replay checks, hashes and reproduction steps.

<details>
<summary>Facility list, candidate settings and full tables</summary>

### The 15 facilities

The cohort was selected from Jan-Sep availability, not Q4 performance. Small means fewer than 50 beds, medium 50-100 and large more than 100, using the later Q2 2025 bed metadata.

| Facility | Size group | Beds (later proxy) | Facility name |
| --- | --- | --- | --- |
| 105149 | small | 45 | NORTH HEALTHCARE AND REHABILITATION CENTER |
| 105875 | small | 30 | COLONIAL SKILLED NURSING FACILITY LLC |
| 105886 | small | 39 | SAVANNAH COVE |
| 106055 | small | 34 | NORTHWEST FLORIDA COMMUNITY HOSPITAL (SNU) |
| 106113 | small | 18 | LEE MEMORIAL HOSPITAL SKILLED NURSING UNIT |
| 105250 | medium | 100 | SUNRISE POINT HEALTH AND REHABILITATION CENTER |
| 105379 | medium | 59 | KISSIMMEE HEALTH AND REHABILITATION CENTER |
| 105578 | medium | 59 | ASPIRE AT THE SEA - HARBOR BEACH |
| 105634 | medium | 76 | GULFSIDE HEALTH AND REHABILITATION CENTER |
| 105937 | medium | 60 | BLUE PALMS HEALTH AND REHABILITATION CENTER OF DEL |
| 105454 | large | 178 | CREEKSIDE HEALTH AND REHABILITATION CENTER |
| 105631 | large | 120 | ASPIRE AT BIG BEND |
| 105666 | large | 120 | LANIER REHABILITATION CENTER |
| 105855 | large | 138 | RULEME CENTER |
| 106093 | large | 120 | LUXE AT LUTZ REHABILITATION CENTER (THE) |

### Candidate settings

| Model | Exact inputs | Input count | Programmed candidates |
| --- | --- | --- | --- |
| Persistence | Most recent actual y(t) | 1 | No tuning |
| Seasonal naive | At H1, y(t-6); longer paths repeat last seven days | 1 at H1; 7-day pattern for path | No tuning |
| AR(p) | p consecutive CNA lags, most recent first | Selected p = 1, 7 or 14 | p = 1, 7, 14; near-zero Ridge alpha = 1e-8 |
| SARIMA | Univariate CNA history; native AR/MA/seasonal state | No fixed tabular feature count | Five order/seasonal candidates listed below |
| Ridge | 14 lags + mean7 + mean14 + std7 | 17 | alpha = 0.1, 1, 10, 100 |
| Lasso | Same 17 inputs | 17 | alpha = 0.001, 0.01, 0.1, 1; max_iter = 50000 |
| Decision Tree | Same 17 inputs | 17 | depth = 3, 5, None; min_leaf = 3 |
| Random Forest | Same 17 inputs | 17 | 150 trees/depth 4 or 200 trees/no depth limit; min_leaf = 3 |
| Gradient Boosting | Same 17 inputs (histogram boosting) | 17 | depth = 2 or 3; 150 iterations; L2 = 1 |
| SVR | Same 17 inputs; RBF kernel, not a linear model | 17 | C = 1, 10, 100; epsilon = 0.1; gamma = scale |
| MLP | Same 17 inputs | 17 | Hidden (32,16)/alpha 0.0001 or (32)/alpha 0.001; learning rate 0.001 |

Seven days represents a weekly pattern; fourteen days gives two weeks of history. These were designed candidate windows, not evidence that they are optimal. PACF could guide a future lag check. It did not replace validation here.

The SARIMA candidates were (1,0,0), (2,0,0), (1,0,0) with seasonal (1,0,0,7), (1,0,1), and (1,0,1) with seasonal (1,0,1,7). Nonseasonal candidates used seasonal order (0,0,0,0). All included a constant. Failed candidates were skipped; the saved records do not establish that every candidate converged.

Settings were chosen separately by facility and model using Jul-Sep rolling H1 MAE. Input scaling used the fitting period only. Lasso, SVR and MLP also scaled the outcome. MLP used batches of 32, no shuffling, at most 300 epochs and patience 25, with a minimum validation improvement of 0.0001. Week 10.5 replayed the saved epoch count; it did not choose it again.

The original selection code used raw predictions for supervised models and nonnegative predictions for SARIMA. Displayed diagnostics use nonnegative predictions to match Q4. There were 0 negative raw development predictions. The raw selection-score replay was checked separately.

### Selected settings for every facility

Persistence and seasonal naive are untuned. These tables cover the other nine models. Seeds and per-model validation scores are in the facility appendix.

| Facility | Size | AR(p) | SARIMA |
| --- | --- | --- | --- |
| 105149 | small | lags=1 | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) |
| 105875 | small | lags=14 | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) |
| 105886 | small | lags=1 | order=(1, 0, 0);seasonal_order=(1, 0, 0, 7) |
| 106055 | small | lags=14 | order=(1, 0, 0);seasonal_order=(1, 0, 0, 7) |
| 106113 | small | lags=1 | order=(1, 0, 0);seasonal_order=(0, 0, 0, 0) |
| 105250 | medium | lags=14 | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) |
| 105379 | medium | lags=1 | order=(1, 0, 0);seasonal_order=(0, 0, 0, 0) |
| 105578 | medium | lags=7 | order=(1, 0, 0);seasonal_order=(1, 0, 0, 7) |
| 105634 | medium | lags=1 | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) |
| 105937 | medium | lags=7 | order=(1, 0, 1);seasonal_order=(0, 0, 0, 0) |
| 105454 | large | lags=7 | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) |
| 105631 | large | lags=14 | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) |
| 105666 | large | lags=7 | order=(1, 0, 1);seasonal_order=(0, 0, 0, 0) |
| 105855 | large | lags=1 | order=(2, 0, 0);seasonal_order=(0, 0, 0, 0) |
| 106093 | large | lags=7 | order=(1, 0, 0);seasonal_order=(1, 0, 0, 7) |

| Facility | Size | Ridge | Lasso | Decision Tree | Random Forest |
| --- | --- | --- | --- | --- | --- |
| 105149 | small | alpha=100.0 | alpha=0.1 | depth=3 | trees=150,depth=4 |
| 105875 | small | alpha=10.0 | alpha=0.001 | depth=3 | trees=150,depth=4 |
| 105886 | small | alpha=0.1 | alpha=0.1 | depth=3 | trees=150,depth=4 |
| 106055 | small | alpha=100.0 | alpha=0.1 | depth=3 | trees=200,depth=None |
| 106113 | small | alpha=0.1 | alpha=0.01 | depth=3 | trees=200,depth=None |
| 105250 | medium | alpha=0.1 | alpha=0.001 | depth=5 | trees=150,depth=4 |
| 105379 | medium | alpha=100.0 | alpha=1.0 | depth=3 | trees=150,depth=4 |
| 105578 | medium | alpha=0.1 | alpha=0.001 | depth=3 | trees=150,depth=4 |
| 105634 | medium | alpha=100.0 | alpha=0.1 | depth=3 | trees=200,depth=None |
| 105937 | medium | alpha=0.1 | alpha=0.001 | depth=5 | trees=150,depth=4 |
| 105454 | large | alpha=100.0 | alpha=0.01 | depth=3 | trees=150,depth=4 |
| 105631 | large | alpha=10.0 | alpha=0.001 | depth=3 | trees=200,depth=None |
| 105666 | large | alpha=100.0 | alpha=0.1 | depth=3 | trees=200,depth=None |
| 105855 | large | alpha=10.0 | alpha=0.01 | depth=3 | trees=150,depth=4 |
| 106093 | large | alpha=100.0 | alpha=0.1 | depth=3 | trees=200,depth=None |

| Facility | Size | Gradient Boosting | SVR | MLP |
| --- | --- | --- | --- | --- |
| 105149 | small | depth=3,l2=1 | C=1.0,epsilon=0.1 | hidden=(32,),alpha=0.001,lr=0.001; epochs=64 |
| 105875 | small | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32, 16),alpha=0.0001,lr=0.001; epochs=27 |
| 105886 | small | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32, 16),alpha=0.0001,lr=0.001; epochs=15 |
| 106055 | small | depth=3,l2=1 | C=1.0,epsilon=0.1 | hidden=(32, 16),alpha=0.0001,lr=0.001; epochs=34 |
| 106113 | small | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32,),alpha=0.001,lr=0.001; epochs=17 |
| 105250 | medium | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32,),alpha=0.001,lr=0.001; epochs=50 |
| 105379 | medium | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32, 16),alpha=0.0001,lr=0.001; epochs=10 |
| 105578 | medium | depth=3,l2=1 | C=1.0,epsilon=0.1 | hidden=(32,),alpha=0.001,lr=0.001; epochs=40 |
| 105634 | medium | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32, 16),alpha=0.0001,lr=0.001; epochs=18 |
| 105937 | medium | depth=2,l2=1 | C=100.0,epsilon=0.1 | hidden=(32, 16),alpha=0.0001,lr=0.001; epochs=1 |
| 105454 | large | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32,),alpha=0.001,lr=0.001; epochs=16 |
| 105631 | large | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32,),alpha=0.001,lr=0.001; epochs=24 |
| 105666 | large | depth=3,l2=1 | C=1.0,epsilon=0.1 | hidden=(32, 16),alpha=0.0001,lr=0.001; epochs=38 |
| 105855 | large | depth=2,l2=1 | C=1.0,epsilon=0.1 | hidden=(32,),alpha=0.001,lr=0.001; epochs=4 |
| 106093 | large | depth=3,l2=1 | C=1.0,epsilon=0.1 | hidden=(32,),alpha=0.001,lr=0.001; epochs=16 |

### Full pooled H1 errors

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 10.70 | 11.15 | 10.48 |
| Seasonal naive | 12.26 | 13.24 | 13.04 |
| AR(p) | 8.03 | 9.18 | 8.59 |
| SARIMA | 8.63 | 9.41 | 8.85 |
| Ridge | 8.03 | 9.26 | 8.74 |
| Lasso | 8.03 | 9.25 | 8.83 |
| Decision Tree | 6.92 | 11.35 | 9.63 |
| Random Forest | 5.13 | 10.56 | 8.89 |
| Gradient Boosting | 4.06 | 10.78 | 9.29 |
| SVR | 4.69 | 11.00 | 9.19 |
| MLP | 7.79 | 9.62 | 9.58 |

These are average facility MAEs. Equal numbers of scored days within a period mean they also equal pooled daily MAEs. They are not percentages. The fitting periods differ, as shown in the timeline.

</details>

