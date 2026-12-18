# Week 10: what we learned about forecasting one facility at a time

## 1. Progress and three findings

**Changes since our meeting:** I focused Week 10 on a simpler question: can we forecast a nursing home's certified nursing assistant (CNA) staffing using only its own past staffing? I used 15 facilities and forecasts from one to ten days ahead (H1-H10).

**Completed:** I compared 11 models, added plots of how they fit the training data, and plotted ten-day forecast paths so we can see how errors carry forward.

### Three findings

1. **AR(p), a simple model based on past staffing, had the lowest overall error.** Its average absolute error (MAE) was 9.31 CNA minutes per resident-day across the 15 facilities and H1-H10. This is the best observed result on Q4, not proof that it will always be the best model.
2. **Error usually grew as we looked farther ahead.** For AR(p), MAE rose from 8.59 at H1 to 9.64 at H10. The increase was not smooth at every step.
3. **Different facilities had different winners.** The model with the lowest average error was not the best observed model for every facility.

**Next step:** choose each facility's local baseline—a model using only its own data—from validation results, then compare it with models that share information across facilities.

> Three points to keep in mind: training fit is an **in-sample diagnostic**; model settings were chosen using **H1 validation**; and Q4 winners are **retrospective observations**, not deployment choices.

## 2. What we forecast and how we set up the study

The question is: **how well can a facility forecast its own future CNA staffing, without using information from other facilities?**

The outcome is **CNA minutes per resident-day**: reported CNA hours multiplied by 60, then divided by the number of residents. We used Florida's daily Payroll-Based Journal (PBJ) staffing data for 2024.

There were **15 facilities: five small, five medium, and five large**. Small means fewer than 50 certified beds, medium means 50-100, and large means more than 100. We selected the facilities using Jan-Sep data, before checking whether their Q4 data were complete. All 15 selected facilities could be evaluated; none needed replacing.

For the supervised machine-learning models and the MLP (a small neural network), the input is the latest **14 days of staffing**, plus the 7-day average, 14-day average, and 7-day variability. AR(p) uses its selected number of past days; SARIMA uses its usual time-series formulation. No model uses peer facilities, ratings, or early-warning thresholds in Week 10.

| Period | What we used it for |
| --- | --- |
| Jan-Jun | First model fit. |
| Jul-Sep | Choose settings using next-day (H1) forecast error. |
| Jan-Sep | Refit the chosen model on all nine months. |
| Oct-Dec (Q4) | Check future forecasts using the fixed Q4 comparison. |

![The order of fitting, validation, refitting, and Q4 evaluation](../visualizations/figures/01_experimental_design.png)

*Figure 1. We choose settings on Jul-Sep, then refit on Jan-Sep before forecasting Q4. Q4 did not enter fitting or tuning in this run, but we had already looked at Q4 in earlier project work, so this is not a new blind test.*

To compare horizons fairly, the main error summaries use the same target dates, **October 10-December 22**, for H1 through H10.

## 3. How the models fit past data, and how they forecast new days

The next three examples are the middle-bed-count facility in each size group. I did not choose them because their forecasts looked good.

On the **left**, the model has learned from all Jan-Sep data, and we look back at its one-step fitted values. On the **right**, we compare actual Q4 staffing with the saved next-day forecasts. Both sides use the same staffing scale within each facility. Click a figure to see it at a larger size.

![Training fit and Q4 forecasts: small facility 106055](../visualizations/figures/appendix_training_fit/106055_training_fit.png)

*Figure 8 — Small example (106055). The left side shows fitted values on Jan-Sep data; the right side shows saved next-day Q4 forecasts. Earlier staffing falls from higher levels into a lower range; the Q4 forecasts still miss several daily dips. Training fit is an in-sample diagnostic, not evidence of forecast accuracy.*
![Training fit and Q4 forecasts: medium facility 105937](../visualizations/figures/appendix_training_fit/105937_training_fit.png)

*Figure 8 — Medium example (105937). The left side shows fitted values on Jan-Sep data; the right side shows saved next-day Q4 forecasts. Several fitted curves follow the broad changes, while the MLP misses some earlier higher staffing levels. Training fit is an in-sample diagnostic, not evidence of forecast accuracy.*
![Training fit and Q4 forecasts: large facility 106093](../visualizations/figures/appendix_training_fit/106093_training_fit.png)

*Figure 8 — Large example (106093). The left side shows fitted values on Jan-Sep data; the right side shows saved next-day Q4 forecasts. The fitted curves follow much of the training pattern, but Q4 forecasts smooth over several daily swings. Training fit is an in-sample diagnostic, not evidence of forecast accuracy.*

The first 14 training days are left out so each model has enough history. The left-hand plots use the final Jan-Sep fit, not a model trained only on data available at each earlier date. That is why they are useful for checking fit, but not for measuring future forecast accuracy.

<details>
<summary>A longer view around the October boundary</summary>

![Actual staffing before Q4 and saved next-day forecasts in Q4](../visualizations/figures/02_representative_facility_forecasts.png)

*Figure 2. The black line shows actual staffing from August onward; forecast lines begin in Q4. This helps us see whether the earlier staffing pattern continues. These are daily H1 forecasts, not one long forecast made at the start of October.*

</details>

## 4. A next-day forecast is different from a ten-day path

**Daily H1:** after we observe today's actual staffing, we forecast tomorrow. The next day, we receive another actual observation and make a new next-day forecast.

**Fixed-origin H1-H10:** from one starting day, we forecast all ten future days. For lag-based models, the H1 prediction becomes an input for H2, earlier predictions become inputs for later steps, and the rolling averages are updated from that mixed history. No new actual observations enter that path.

In both cases, model parameters stay fixed after the Jan-Sep refit. Getting a new actual observation is not the same as refitting the model.

![The same ten days with daily H1 updates and one fixed-origin AR(p) path](../visualizations/figures/09_daily_h1_vs_fixed_origin_h10.png)

*Figure 9. The same AR(p) model forecasts November 2-11 for the same medium-size facility. The first prediction is the same in both panels; later predictions differ because only daily H1 gets new actual data. This one example explains the two tasks; it does not establish which task is more accurate overall.*

SARIMA is the exception to the recursive input mechanism: it uses its native multi-step forecast. It also does not receive future actual values inside a fixed-origin path.

<details>
<summary>Ten-day paths for the small, medium, and large examples</summary>

![Ten-day forecasts made from November 1 for three facilities](../visualizations/figures/03_fixed_origin_multistep_paths.png)

*Figure 3. Each line starts from November 1 and predicts H1-H10 without new actual observations. The paths show where model predictions move away from actual staffing. These are three examples, not a summary of accuracy across all origins.*

</details>

## 5. How the models compare as we look farther ahead

MAE is the average size of the forecast error, ignoring whether the forecast was too high or too low. Lower is better.

Across H1-H10, **AR(p) had MAE 9.31**, compared with **9.76 for Random Forest** and **10.48 for MLP**. A more complex model did not automatically give a better forecast in this study.

![Average forecast error from one to ten days ahead](../visualizations/figures/04_forecast_horizon_degradation.png)

*Figure 4. The colored lines highlight AR(p), Random Forest, MLP, and the persistence baseline; the other seven models are light gray. Error usually increases with the number of days ahead. All settings were chosen for H1, so this does not tell us the best possible setup tuned separately for H7 or H10.*

The persistence baseline simply repeats the latest observed staffing value. It gives us a simple reference for asking whether a fitted model adds value.

## 6. Facility differences, limits, and the next step

The overall ranking hides differences between facilities. To make those differences easier to see, the next figure shows **extra error above each facility's own best observed model**, rather than only absolute error.

![Extra forecast error compared with each facility's best observed Q4 model](../visualizations/figures/06_facility_model_heterogeneity.png)

*Figure 6. Each row is one facility, grouped by size. Zero is that row's lowest observed Q4 MAE; larger numbers show how much worse another model was for the same facility. The color scale makes small gaps easier to see; the printed values show their actual size. Different rows have different winners. The stars are retrospective Q4 observations, not models selected for deployment.*

### What we should not claim yet

- Fifteen facilities are enough to explore patterns, but not to show that a model works across all Florida nursing homes.
- The bed counts came from the available Q2 2025 file. They are a later size proxy, not verified 2024 capacity.
- Q4 was already reviewed in earlier weeks. We still need an independent period to test choices informed by these results.
- Training fit can look good even when future forecasts miss changes. It stays an in-sample diagnostic.
- Settings were chosen using H1 validation error. We have not searched for the best separate H7 or H10 settings.
- The observed error differences do not establish statistical superiority. Valid zero and very high staffing values remain in the main data; the separate sensitivity check does not replace the main analysis.

### What I would do next

First, choose a local model for each facility using validation results, not the Q4 stars. Then compare those local baselines with information-sharing models under the same forecasting rules.

If we use Q4 findings to change the model family, peer rule, or baseline, we should freeze that choice and evaluate it in a separate later period. Choosing a winner on Q4 and testing that choice again on Q4 would give an overly favorable impression.

## 7. Full results and supporting details

The main story ends above. Open the sections below if you want the full numbers, exact inputs, or extra plots.

<details>
<summary>Full results — all 11 models</summary>

| Model | Overall MAE | Overall RMSE | Normalized MAE | H1 MAE | H3 MAE | H7 MAE | H10 MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Linear AR(p) | 9.313 | 15.705 | 0.071 | 8.588 | 9.187 | 9.399 | 9.644 |
| Ridge | 9.653 | 16.118 | 0.073 | 8.741 | 9.542 | 9.763 | 10.019 |
| SVR | 9.744 | 16.630 | 0.074 | 9.194 | 9.480 | 9.921 | 10.247 |
| Lasso | 9.744 | 16.110 | 0.074 | 8.830 | 9.552 | 9.878 | 10.209 |
| Random Forest | 9.763 | 16.291 | 0.074 | 8.891 | 9.727 | 9.881 | 10.056 |
| SARIMA | 9.909 | 16.352 | 0.075 | 8.847 | 9.706 | 10.193 | 10.401 |
| Gradient Boosting | 10.060 | 16.801 | 0.076 | 9.290 | 10.097 | 10.145 | 10.276 |
| Decision Tree | 10.125 | 16.906 | 0.077 | 9.631 | 10.178 | 10.158 | 10.248 |
| MLP | 10.476 | 18.268 | 0.079 | 9.583 | 10.457 | 10.483 | 10.928 |
| Seasonal naive (7-day) | 12.785 | 24.991 | 0.095 | 13.039 | 13.039 | 13.039 | 12.192 |
| Persistence | 13.020 | 24.512 | 0.098 | 10.477 | 13.099 | 13.039 | 13.924 |

MAE and RMSE are in CNA minutes per resident-day. RMSE gives more weight to large errors. Normalized MAE divides errors by each facility's mean Q4 staffing and is a secondary measure. The main table uses the same target dates for every horizon.

</details>

<details>
<summary>Equations and the exact model inputs</summary>

For facility `i` at starting day `t`, staffing is:

`y_{i,t} = 60 × Hrs_CNA_{i,t} / MDScensus_{i,t}`.

The supervised machine-learning and neural models use these 17 values, with the most recent day first:

`X_{i,t} = [y_{i,t}, y_{i,t-1}, ..., y_{i,t-13}, ȳ⁽⁷⁾_{i,t}, ȳ⁽¹⁴⁾_{i,t}, s⁽⁷⁾_{i,t}]`.

The first 14 entries are daily staffing values. The final three are the latest 7-day mean, 14-day mean, and 7-day population standard deviation (the variability measure; `ddof=0`). All windows include day `t`. Scaling is learned during fitting.

`ŷ_{i,t+1} = f_m(X_{i,t})`.

`ŷ_{i,t+h} = f_m(X̃_{i,t+h-1}), h > 1`.

`ŷ_{i,t+2} = f_m(ŷ_{i,t+1}, y_{i,t}, y_{i,t-1}, ...; updated rolling summaries)`.

Here `X̃` combines actual observations through `t` with the model's earlier forecasts after `t`. Each new step recomputes the rolling summaries. The function `f_m` includes fitted scaling and the code's rule that predictions cannot be negative.

AR(p) uses only its selected `p` past values. It is a linear autoregressive model fitted with very small Ridge regularization, not the `statsmodels.AutoReg` implementation. SARIMA uses its native lag/state-space form and its own multi-step forecast.

The 11 models are: persistence, 7-day seasonal naive, linear AR(p), SARIMA, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, SVR, and MLP. All supervised machine-learning/neural models share the 17-value input above. AR(p) and SARIMA are the statistical exceptions.

</details>

<details>
<summary>Supporting figures — model spread, size groups, and absolute error</summary>

![Facility errors at four selected horizons](../visualizations/figures/05_model_comparison_key_horizons.png)

*Figure 5. Each dot is one facility; the short line marks the median. Facility errors overlap across models, so the average ranking does not describe every facility. This is a descriptive view, not a statistical significance test.*

![Average errors by facility size group](../visualizations/figures/07_size_group_comparison.png)

*Figure 7. Errors differ across small, medium, and large facilities. The groups help describe where forecasting was harder. There are only five facilities per group, and size alone is not an explanation for those differences.*

![Absolute MAE for each facility and model](../visualizations/figures/06b_facility_absolute_mae.png)

*Figure 6, absolute-error view. This shows the actual MAE behind the row-relative comparison in the main report. Some facilities have much larger errors overall. The stars still describe retrospective Q4 winners, not deployment choices.*

</details>

<details>
<summary>The 15 selected facilities</summary>

| Facility ID | Facility | Size group | Later bed-count proxy |
| --- | --- | --- | --- |
| 105454 | CREEKSIDE HEALTH AND REHABILITATION CENTER | large | 178 |
| 105631 | ASPIRE AT BIG BEND | large | 120 |
| 105666 | LANIER REHABILITATION CENTER | large | 120 |
| 105855 | RULEME CENTER | large | 138 |
| 106093 | LUXE AT LUTZ REHABILITATION CENTER (THE) | large | 120 |
| 105250 | SUNRISE POINT HEALTH AND REHABILITATION CENTER | medium | 100 |
| 105379 | KISSIMMEE HEALTH AND REHABILITATION CENTER | medium | 59 |
| 105578 | ASPIRE AT THE SEA - HARBOR BEACH | medium | 59 |
| 105634 | GULFSIDE HEALTH AND REHABILITATION CENTER | medium | 76 |
| 105937 | BLUE PALMS HEALTH AND REHABILITATION CENTER OF DEL | medium | 60 |
| 105149 | NORTH HEALTHCARE AND REHABILITATION CENTER | small | 45 |
| 105875 | COLONIAL SKILLED NURSING FACILITY LLC | small | 30 |
| 105886 | SAVANNAH COVE | small | 39 |
| 106055 | NORTHWEST FLORIDA COMMUNITY HOSPITAL (SNU) | small | 34 |
| 106113 | LEE MEMORIAL HOSPITAL SKILLED NURSING UNIT | small | 18 |

The examples above use the middle-bed-count facility in each size group, not the facility with the lowest error.

</details>

For seeds, file hashes, model settings, and audit checks, see the [technical report](week10_technical_report.md). The [Results index](../visualizations/index.html) groups the saved files by purpose. These support this main report; they are not alternative starting points.
