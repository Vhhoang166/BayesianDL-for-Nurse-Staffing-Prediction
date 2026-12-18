# Week 11: Do additional histories improve CNA forecasts?

## 1. What I tested and what I found

In Week 10, AR did well overall when forecasting CNA staffing, but other models did better at some facilities. This week, I asked whether that changes when the models can also use past resident counts and other staffing records.

I compared ARX, SARIMAX, Random Forest (RF) and a small neural network (MLP) at the same 15 facilities. Each approach had two versions: **CNA-only**, which could use only past CNA staffing, and **Expanded**, which could also choose from resident and other staffing histories. Inputs and settings were chosen using July-September validation, before calculating the new Q4 forecasts.

**CNA-only ARX had the lowest average next-day error: 9.11 CNA minutes per resident-day.** Among the expanded versions, RF had the lowest error at 9.39. Extra histories helped some facilities, but did not give a consistent improvement across the group.

Here, H1 means one day ahead, H2 means two days ahead and H3 means three days ahead. MAE is the average size of the prediction error; lower is better.

The table compares each expanded version with its CNA-only version. A positive improvement means that allowing extra histories reduced Q4 H1 error.

| Approach | Mean H1 MAE improvement | Facilities better | Same | Worse |
| --- | --- | --- | --- | --- |
| ARX | -0.633 | 5 | 8 | 2 |
| MLP | -0.262 | 4 | 6 | 5 |
| RF | 0.046 | 3 | 11 | 1 |
| SARIMAX | -0.793 | 2 | 11 | 2 |

Across the 60 comparisons, expanded versions did better in **14**, stayed essentially the same in **36**, and did worse in **10**. The facility cases below show both the useful gains and the failures.

## 2. How Week 11 builds on the earlier work

| Version | What it adds |
| --- | --- |
| Week 10 | Compared forecasts based on CNA history. AR had the lowest overall error, with different winners at individual facilities. |
| Week 10.5 | Examined those results more closely: model inputs, training and validation errors, and plots for each facility. |
| Week 11 | Gave four approaches the same set of candidate histories, selected inputs and settings again, then produced new H1-H3 forecasts and prediction intervals. |

Week 11 keeps the same facilities and overall study design. Tuning was already part of Week 10; the new step is letting every approach start with the same candidate predictors and choose a suitable subset. All Week 11 models were selected and fitted again for this experiment.

| Step | Week 11 design |
| --- | --- |
| Initial fit | Jan-Jun 2024; 168 training days after leaving 14 days to build the first inputs |
| Select inputs and settings | Jul-Sep H1 MAE; a separate selection for each facility and approach |
| Fit the final models | Jan-Sep, keeping the selected inputs, settings and MLP training duration |
| Lock the setup | Save all 120 fitted models and their settings before generating Q4 forecasts |
| Evaluate point forecasts | H1-H3 on the same Oct 3-Dec 29 dates: 88 days per facility and horizon |
| Set interval widths | Use forecast errors from Oct 3-31, after fixing the point models |
| Evaluate intervals | Nov 3-Dec 29: 57 days per facility and horizon |

There are five small, five medium and five large facilities. The size groups use the available Q2 2025 bed records, not verified 2024 capacity. They are descriptive groups, not model inputs. Every model is fitted to one facility; there is no information sharing between facilities in this experiment.

**Q4 is a retrospective evaluation.** I had already examined this quarter in earlier weeks. Although Week 11 choices were fixed before its new Q4 forecasts were calculated, Q4 is not an untouched confirmation period.

Week 10.5 used Oct 10-Dec 22 for its main summary; this report uses Oct 3-Dec 29. The models and dates both differ, so a lower headline MAE here would not, by itself, show progress over the earlier benchmark.

## 3. The shared candidate inputs

The outcome is **CNA minutes per resident-day**, calculated as 60 x CNA hours / resident count. The nine source histories are listed below. Other staffing fields use reported hours, without adding employee and contractor subtotals again.

| Source | Column | Unit | Purpose |
| --- | --- | --- | --- |
| cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | Recent CNA staffing per resident |
| residents | MDScensus | residents | Number of residents |
| rn | Hrs_RN | reported hours | Recent RN hours |
| lpn | Hrs_LPN | reported hours | Recent LPN hours |
| rn_don | Hrs_RNDON | reported hours | RN director-of-nursing hours |
| rn_admin | Hrs_RNadmin | reported hours | RN administration hours |
| lpn_admin | Hrs_LPNadmin | reported hours | LPN administration hours |
| na_training | Hrs_NAtrn | reported hours | Nurse-aide-in-training hours |
| med_aide | Hrs_MedAide | reported hours | Medication-aide hours |

Resident counts describe how many people the facility was caring for. Other staffing histories describe its recent staffing mix. I included them to test whether that context helps forecast CNA staffing.

From these histories, I built **90 candidate features**:

- CNA: the latest 14 daily values, plus 7-day mean, 14-day mean, 7-day standard deviation and 7-day range: 18 features.
- Each of the other eight histories: values at lags 1, 2, 3, 7 and 14, plus the same four summaries: 9 features each.
- Total: 18 + 8 x 9 = 90. Lag 1 is the most recent observation available when making the forecast.

These are possible inputs, not 90 inputs forced into every model. **Only 24 of the 60 expanded models selected any non-CNA history.** The remaining selections used CNA history only.

The 7- and 14-day windows give a one- and two-week view. Means describe the recent level; standard deviation and range describe how much it varies. Range is the maximum minus the minimum, and standard deviation uses ddof=0. These windows were design choices to test, not established optimal windows.

Some features never change during a facility's training period. After identifying these, the number of nonconstant candidates ranges from 45 to 81. Missing history values are carried forward from earlier days only. Remaining missing inputs use medians calculated from the fitting period.

### How inputs are selected

Each approach tries 1, 7 or 14 consecutive CNA lags. The CNA-only version can also add the four CNA summaries. The expanded version tries those same choices, plus options that add the top 4 or 12 other features. It can therefore settle on a CNA-only setup if that works best in validation.

Feature ranking uses January-June data only. ARX and SARIMAX use Spearman correlation, RF uses a small screening forest, and MLP uses mutual information. July-September H1 MAE then selects the feature subset and settings for each facility. Q4 is not used for either step.

There are up to 18 CNA-only configurations and 36 expanded configurations per approach and facility, with three model settings for each input recipe. The expanded search has more chances to find a good validation score. That is one reason to check whether a small validation gain survives into Q4.

ARX is linear regression with Ridge regularization on the selected inputs. SARIMAX adds moving-average and optional weekly seasonal error patterns. Both use explicit CNA lags; SARIMAX does not duplicate them in its native AR order. RF uses an ensemble of trees, while MLP uses a small neural network. All four can start from the same candidate features, but their final selected inputs may differ.

The search rejected 116 candidate entries that failed to fit or converge. They were excluded from selection. SARIMAX also removes exact input redundancy during fitting, such as a rolling mean already represented by its individual daily lags.

## 4. How the forecasts are made

At the forecast origin, t, the model has actual observations through that day. It predicts tomorrow first. To predict the following day, it adds its own first prediction to the CNA history and recalculates the rolling summaries. H3 uses both earlier predictions in the same way.

Future resident counts and other staffing values are unknown. For H2 and H3, **each non-CNA history is held at its last observed value**. No future actual resident, RN or LPN value enters the forecast.

The next day, the model gets the newly observed histories and starts another path. Its fitted parameters stay fixed throughout Q4. SARIMAX updates its internal state as observations arrive, without refitting. Negative predictions are set to zero; actual observations are left unchanged.

| Forecast | CNA inputs inside the path | Resident and other staffing inputs |
| --- | --- | --- |
| H1 | Actual CNA through t | Actual histories through t |
| H2 | Actual through t, then the H1 prediction | Last observed values carried forward |
| H3 | Actual through t, then the H1 and H2 predictions | Last observed values carried forward |

This study uses PBJ records retrospectively and assumes daily histories are available when the forecast is made. Operational use would require access to sufficiently timely staffing records.

## 5. H1, H2 and H3 point results

Errors generally rise from H1 to H3. The expanded ARX and SARIMAX versions lose more accuracy over these steps than their CNA-only versions. The table includes three simple baselines: repeating the latest value, repeating last week's value, and using the last seven-day mean.

![Shared histories and horizon comparison](../visualizations/figures/01_point_forecast_comparison.png)

*Solid lines are expanded versions; dashed lines are CNA-only. All use the same Oct 3-Dec 29 target dates. Inputs and settings were selected for H1, not separately for H2 or H3.*


| Approach | Inputs | MAE H1 | MAE H2 | MAE H3 | MAPE H1 | MAPE H2 | MAPE H3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 9.11 | 9.87 | 9.91 | 7.16 | 7.66 | 7.68 |
| ARX | Expanded | 9.74 | 10.90 | 11.39 | 7.68 | 8.53 | 8.91 |
| MLP | CNA-only | 9.30 | 9.97 | 10.06 | 7.26 | 7.67 | 7.71 |
| MLP | Expanded | 9.56 | 10.33 | 10.48 | 7.44 | 7.92 | 8.01 |
| Persistence | Baseline | 10.86 | 13.38 | 13.68 | 8.55 | 10.39 | 10.48 |
| RF | CNA-only | 9.44 | 10.23 | 10.39 | 7.35 | 7.91 | 8.01 |
| RF | Expanded | 9.39 | 10.19 | 10.35 | 7.31 | 7.87 | 7.97 |
| Rolling mean 7 | Baseline | 10.41 | 10.93 | 11.11 | 7.96 | 8.31 | 8.41 |
| SARIMAX | CNA-only | 9.19 | 9.96 | 10.03 | 7.19 | 7.69 | 7.75 |
| SARIMAX | Expanded | 9.99 | 11.18 | 11.71 | 7.85 | 8.71 | 9.14 |
| Seasonal naive | Baseline | 13.79 | 13.79 | 13.79 | 10.57 | 10.57 | 10.57 |

MAE includes all finite actual observations, including zero. **MAPE excludes actual values at or below 1 CNA minute per resident-day**, where percentage errors would be undefined or unstable. This excludes 0 of 1,320 H1 facility-days. The same rule applies to every model and horizon; it is a numerical safeguard, not a clinical cutoff.

These results show how H1-selected models behave farther ahead. They do not identify the best settings specifically for H2 or H3.

## 6. What changes from training to Q4?

The next three heatmaps follow the Week 11 models from training through validation to Q4. They use the same facility order, eight model columns and color scale, from 0 to 20.41. Each cell is **absolute H1 MAE** in CNA minutes per resident-day. Lower is better. Unlike the improvement map in Section 7, zero here would mean no prediction error.

![Training H1 MAE for the Week 11 models](../visualizations/figures/05_h1_training_absolute_mae.png)

*Jan 15-Jun 30: 168 fitted days per cell. This is in-sample training fit, not forecasting accuracy. CNA-only versions are on the left and expanded versions on the right.*


![Validation H1 MAE for the Week 11 models](../visualizations/figures/05_h1_validation_absolute_mae.png)

*Jul 1-Sep 30: 92 next-day predictions per cell from the Jan-Jun fit. Histories update before each prediction. This period was used to choose inputs and settings, so it is not an independent test.*


![Q4 H1 MAE for the Week 11 models](../visualizations/figures/05_h1_q4_absolute_mae.png)

*Oct 3-Dec 29: 88 next-day forecasts per cell. The final models were refit on Jan-Sep, then kept fixed. They therefore had more fitting data than the models used for the first two maps.*


Reading across these periods helps identify where a good fit carries forward and where it does not. However, the data pattern and fitting sample both change. A larger Q4 error alone cannot tell us whether a model overfit.

## 7. Which facilities benefit from the extra histories?

![H1 improvement differs by facility](../visualizations/figures/02_h1_information_gain.png)

*Positive values mean lower MAE with the expanded version; negative values mean higher MAE. Zero is no difference between versions, not a perfect forecast. Many expanded selections chose the same setup as CNA-only.*


The following cases explain the largest SARIMAX gain, the largest SARIMAX loss, and the largest RF gain. I chose these cases after reviewing Q4, along with the two ARX-MLP comparisons in Section 8. They are examples to help interpret the results; no model was changed in response to them.

When an expanded version chooses different inputs, it may also choose different lag lengths and settings. Its gain or loss therefore belongs to the whole fitted model, not to one staffing variable on its own.

### Example 1. Facility 105886, SARIMAX

The expanded SARIMAX model selected resident counts. Its Q4 H1 MAE is 15.58, compared with 16.41 for CNA-only.

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| SARIMAX | CNA-only | 12.46 | 13.68 | 16.41 |
| SARIMAX | Expanded | 12.04 | 13.45 | 15.58 |

![Example 1: 105886, SARIMAX](../visualizations/figures/03_largest_improvement_105886_SARIMAX.png)

*Top: Jan-Jun fitted values. Middle: Q3 next-day predictions. Bottom: Q4 next-day forecasts after the Jan-Sep refit. All three panels use the same vertical scale.*


The small validation improvement (13.68 to 13.45) carries into Q4. Both versions still have higher error in Q4, when staffing varies more: its standard deviation rises from 20.93 to 25.69. Adding resident history was useful here, but neither version follows all of the late-year swings.

### Example 2. Facility 105937, SARIMAX

The expanded SARIMAX model selected LPN administration hours and resident counts. Its Q4 H1 MAE is 20.31, compared with 8.78 for CNA-only.

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| SARIMAX | CNA-only | 9.78 | 9.05 | 8.78 |
| SARIMAX | Expanded | 9.43 | 8.96 | 20.31 |

![Example 2: 105937, SARIMAX](../visualizations/figures/03_largest_deterioration_105937_SARIMAX.png)

*Top: Jan-Jun fitted values. Middle: Q3 next-day predictions. Bottom: Q4 next-day forecasts after the Jan-Sep refit. All three panels use the same vertical scale.*


Validation barely separates the versions: 9.05 versus 8.96. In Q4, the expanded forecast stays too high for much of the period. On average it overpredicts by 19.30 minutes, compared with 1.56 for CNA-only. That persistent bias helps explain the jump in MAE. The small validation advantage was not reliable here. Overfitting, changed input relationships and the Jan-Sep refit remain possible explanations; these results do not separate them.

### Example 3. Facility 106055, RF

The expanded RF model selected LPN administration hours, RN hours, and RN director-of-nursing hours. Its Q4 H1 MAE is 17.84, compared with 18.23 for CNA-only.

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| RF | CNA-only | 13.44 | 16.40 | 18.23 |
| RF | Expanded | 12.81 | 15.88 | 17.84 |

![Example 3: 106055, RF](../visualizations/figures/03_rf_example_106055_RF.png)

*Top: Jan-Jun fitted values. Middle: Q3 next-day predictions. Bottom: Q4 next-day forecasts after the Jan-Sep refit. All three panels use the same vertical scale.*


Both RF versions fit training better than they predict validation. With extra histories, validation MAE falls from 16.40 to 15.88, and Q4 MAE falls from 18.23 to 17.84. The gain is small. The Q4 curves still miss sharp daily rises and falls, which remain the main difficulty at this facility.

## 8. ARX and MLP do not rank the same at every facility

The next two facilities compare the expanded ARX and MLP versions directly. They had the same candidate pool, but selected different inputs and settings. The comparison is therefore between their final fitted models, not just a linear and a nonlinear formula with identical inputs. A winning model alone cannot tell us that a facility's staffing pattern is inherently linear or nonlinear.

### Example 4. Facility 105250, expanded ARX and MLP

ARX chose the latest 14 CNA values. MLP chose five inputs: the latest CNA value, two CNA means, the 14-day resident mean and the 7-day mean of RN administration hours.

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | Expanded | 6.70 | 9.32 | 7.39 |
| MLP | Expanded | 9.43 | 9.45 | 10.51 |

![Example 4: 105250, expanded ARX and MLP](../visualizations/figures/06_expanded_ARX_MLP_105250.png)

*Expanded ARX and MLP against actual staffing. Top: training fit. Middle: Q3 validation. Bottom: Q4 after refitting on Jan-Sep. The vertical scale is the same across periods.*


ARX has slightly lower validation error (9.32 versus 9.45) and a clearer Q4 advantage (7.39 versus 10.51). The MLP predictions sit too high in Q4, overpredicting by 9.10 minutes on average. MLP also has higher training error, so this is not the usual pattern of an almost perfect training fit followed by poor forecasts. The selected ARX model tracks the Q4 staffing level more closely.

### Example 5. Facility 105631, expanded ARX and MLP

Neither expanded model chose anything beyond CNA history. ARX used 14 lags; MLP used the latest CNA value and the four CNA summaries. Extra histories were available, but validation did not select them.

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | Expanded | 6.81 | 14.80 | 11.02 |
| MLP | Expanded | 6.86 | 15.47 | 9.83 |

![Example 5: 105631, expanded ARX and MLP](../visualizations/figures/06_expanded_ARX_MLP_105631.png)

*Expanded ARX and MLP against actual staffing. Top: training fit. Middle: Q3 validation. Bottom: Q4 after refitting on Jan-Sep. The vertical scale is the same across periods.*


Here the ranking reverses between periods. ARX has lower validation MAE (14.80 versus 15.47), while MLP has lower Q4 MAE (9.83 versus 11.02). Staffing also varies less in Q4 than in validation: standard deviation falls from 29.57 to 17.17. MLP still underpredicts by 3.71 minutes on average. Its lower Q4 error is worth noting, but Q3 would not have told us to choose it over ARX.

## 9. How much uncertainty do the intervals capture?

A point forecast gives one predicted staffing value. A prediction interval gives a range around it. After fixing the point models, I used their 29 daily forecast errors from Oct 3-31 to set separate 80%, 90% and 95% interval widths for each facility, model and horizon.

I evaluated the intervals on **Nov 3-Dec 29**. Starting on Nov 3 ensures that all October calibration observations are already known, even when making an H3 forecast. The Q3 errors used for model selection were not reused as the interval calibration sample.

![Check coverage and width together](../visualizations/figures/04_interval_coverage_and_width.png)

*Expanded models, Nov 3-Dec 29, combining H1-H3 and all 15 facilities. Left: measured coverage against the intended level. Right: average interval width. October errors set the widths before this assessment period.*


For the 90% intervals:

| Approach | 90% interval coverage (%) | Mean width | MIS |
| --- | --- | --- | --- |
| ARX | 92.44 | 57.39 | 71.84 |
| MLP | 92.44 | 60.69 | 74.73 |
| RF | 92.94 | 57.63 | 69.96 |
| SARIMAX | 92.20 | 58.16 | 73.22 |

Coverage is the percentage of observations inside the band. Width is the distance between its lower and upper bounds. Mean interval score (MIS) penalizes wide bands and observations falling outside them; lower is better when comparing the same intended coverage. Width and MIS use CNA minutes per resident-day.

Across the four expanded approaches and three interval levels, 12 of 12 pooled results meet or exceed the intended coverage. The full 80/90/95% table is at the end of this report.

However, the combined result hides large local differences. **59 of 180 expanded facility-model-horizon combinations have coverage below 90%.** Individual coverage ranges from 61.4% to 100.0%. A pooled figure near 92% therefore does not mean the intervals work equally well at every facility.

### What a 90% prediction band looks like at one facility

![A 90 percent interval can miss much more often at one facility](../visualizations/figures/07_facility_90_percent_interval.png)

*Facility 106055, expanded MLP, H1. The shaded area is the intended 90% prediction interval. Red dots mark actual staffing outside it. All dates are from the later interval-assessment period.*


At this facility, the band contains **39 of 57 daily observations (68.4%)**, well below the intended 90%. Its mean width is 41.92 and MIS is 171.76. I chose this example because it has the lowest H1 coverage among the 30 expanded RF/MLP facility results. It shows a failure that the pooled average hides, rather than a typical facility.

These are residual-based, conformal-style intervals. Staffing patterns can change, and errors on nearby days can be related, so the usual conformal coverage guarantee cannot be assumed here. The 29-day calibration period is also short, especially for a 95% interval. The observed coverage needs further checking before these bands could support staffing alerts or other operational decisions.

## 10. What we learned, and what comes next

CNA-only ARX remains a strong baseline for these 15 facilities. Allowing resident and other staffing histories helps in some cases, but the average benefit is small for RF and negative for the other approaches. The large loss at 105937 shows why a slightly better validation score is not enough to trust an expanded model.

The ARX-MLP comparisons also show that the best overall approach will not necessarily win at each facility. Those differences are worth understanding, but choosing a model from its Q4 result and reporting that same Q4 score would overstate how well the choice works.

Before expanding to more facilities or returning to information sharing, I would review the changes in forecast level and the facilities with poor interval coverage. A later experiment could separate resident history from other staffing history to see which contributes useful information. Any new choices would need validation and a separate evaluation period; I would not use these Q4 cases to retune the current results.

## 11. Additional method details and full interval results

The main results above use the following candidate settings. Each facility's validation results determined which setting was retained.

<details>
<summary>Full model grid and interval results</summary>

| Approach | Three settings tried for each input recipe |
| --- | --- |
| ARX | Ridge alpha 0.1, 10 or 100 |
| SARIMAX | Regression errors: (0,0,0); (0,0,1); or (0,0,1) with seasonal (1,0,0,7); constant, stationary/invertible error parameters |
| RF | 120 trees: depth3/leaf4; depth6/leaf4; or unlimited depth/leaf8 with max_features0.7 |
| MLP | ReLU16/alpha0.01; tanh16/alpha0.1; ReLU32-16/alpha1.0; learning rate0.001 |

MLP training uses batches of 32 without shuffling, with at most 120 epochs. Validation is checked every 5 epochs. Training stops after four checks without an improvement of 0.0001. The selected training duration is then used for the Jan-Sep refit. This is a limited search over small networks, without dropout.

For interval calibration, the radius is the ceil((n+1) x level) order statistic of the absolute errors, with n = 29. This gives ranks 24, 27 and 29 for 80%, 90% and 95%. The interval is the point forecast plus or minus this radius, with its lower bound clipped at zero. Point-model parameters remain fixed during calibration and assessment.

The table below combines all facilities and H1-H3. Each row has 2,565 forecasts: 15 facilities x 3 horizons x 57 days. Coverage is shown as a fraction, so 0.924 means 92.4%.

| Approach | Inputs | Nominal level | Forecasts | Coverage | Mean width | MIS |
| --- | --- | --- | --- | --- | --- | --- |
| ARX | Expanded | 0.800 | 2565 | 0.836 | 34.761 | 47.854 |
| ARX | Expanded | 0.900 | 2565 | 0.924 | 57.392 | 71.838 |
| ARX | Expanded | 0.950 | 2565 | 0.975 | 99.880 | 108.665 |
| MLP | Expanded | 0.800 | 2565 | 0.843 | 35.641 | 48.571 |
| MLP | Expanded | 0.900 | 2565 | 0.924 | 60.690 | 74.730 |
| MLP | Expanded | 0.950 | 2565 | 0.979 | 102.848 | 110.460 |
| RF | Expanded | 0.800 | 2565 | 0.830 | 34.818 | 46.695 |
| RF | Expanded | 0.900 | 2565 | 0.929 | 57.629 | 69.964 |
| RF | Expanded | 0.950 | 2565 | 0.977 | 98.975 | 108.501 |
| SARIMAX | Expanded | 0.800 | 2565 | 0.830 | 35.432 | 49.973 |
| SARIMAX | Expanded | 0.900 | 2565 | 0.922 | 58.161 | 73.224 |
| SARIMAX | Expanded | 0.950 | 2565 | 0.970 | 99.798 | 112.703 |

</details>
