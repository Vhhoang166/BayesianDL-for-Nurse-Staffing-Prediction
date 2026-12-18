# Week 15: Model comparison, locked test and prediction intervals

## Main findings

We fixed every model, setting and rule using 2025 data, then ran a single test on Apr 7 – Jun 30, 2026 (675 Florida homes). Errors are MAE in CNA minutes per resident-day (all terms are defined in the next section).

Two terms used throughout:
- A **local** model is trained on one home's history only.
- A **pooled** model is a single model trained on all 676 homes. It still forecasts each home from that home's own last 14 days.

1. **Pooled models beat local models.** Pooling lowered the 1-day MAE by 0.33 for MLP and 0.88 for LSTM. These two comparisons keep the network, inputs and forecasting strategy the same, although the pooled versions also use a statewide scaling and a larger batch size. Ridge and random forest improved too (0.19 and 0.80). Their pooled versions also used a different strategy and extra inputs, though, so that improvement is not from pooling alone.
2. **The best pooled models were practically tied.** Pooled random forest, Ridge, MLP and LSTM were all within about 0.1 minute of each other. The best MAE was 6.22, 6.76 and 7.05 at 1, 3 and 7 days ahead. Persistence had 7.76, 9.69 and 8.47.
3. **Picking a different model for each home did not pay off.** Choosing each home's best model on validation gave a test MAE 0.12–0.28 higher than using one model for the whole state. Choosing by bed size changed MAE by 0.02 or less. We did not test choosing by ownership or star rating.

**Forecast errors differed across bed-size groups, but choosing a model by bed size made little difference on this test.** For the same pooled random forest, the 1-day MAE was 8.80 in homes with up to 100 beds (165 homes) and 5.28 in homes with more than 120 beds (187 homes). Choosing the model by bed-size group improved MAE by at most 0.02.

**Prediction intervals** were close to nominal. 89.4% of actual values fell inside the 90% interval 1 day ahead.

**Not covered yet:** early warning of low-staffing periods, and forecasts for homes without a staffing history (see "What is still open").


## Definitions

**What we forecast.** For home *i* on day *d*:

![equation 1](../visualizations/figures/eq_01.png)

**Forecast day and horizon.** A forecast for day *d* that is *h* days ahead is made on day *d − h*, using only data up to and including that day. In the tables, "1 day ahead" means *h* = 1, and so on.

**The two simple baselines.**
- **Persistence:** every future day is forecast with the value on the forecast day. A forecast made on Nov 10 uses the Nov 10 value for Nov 11, Nov 13 and Nov 17.

![equation 2](../visualizations/figures/eq_02.png)

- **Seasonal naive:** each day is forecast with the value on the same weekday one week earlier. The forecast for Nov 17 (7 days ahead) uses Nov 10; the forecast for Nov 13 (3 days ahead) uses Nov 6. Because *h* ≤ 7, that value is always already known.

![equation 3](../visualizations/figures/eq_03.png)

**MAE and RMSE.** For each horizon *h*, we average over all scored (home, day) pairs. *N* is the number of pairs at that horizon. Every model is scored on exactly the same pairs, so each home-day counts once and homes with more scored days weigh a little more.

![equation 4](../visualizations/figures/eq_04.png)

![equation 5](../visualizations/figures/eq_05.png)

**Local and pooled.** A local model is fitted separately to each home. A pooled model is one model fitted to the 14-day windows of all 676 homes stacked together. Both forecast home *i* from home *i*'s own recent values.

**Scaling.** Before fitting, values are standardized as below; forecasts are converted back to minutes before scoring.

![equation 7](../visualizations/figures/eq_07.png)

- **Local** models use each home's own mean *m* and SD *s* from its training days.
- **Pooled, shared scaling** uses one statewide *m* and *s*, so the model still sees that some homes usually staff higher than others.
- **Pooled, per-home scaling** uses each home's own *m* and *s*, so the model sees only each home's ups and downs.

**Local MAE − pooled MAE** for home *i* at horizon *h*. A positive value means pooling lowered that home's error:

![equation 6](../visualizations/figures/eq_06.png)

**Recursive and direct.** Recursive uses a single 1-day model *f* and feeds its own forecasts back in for later days. Direct fits a separate model for each horizon *h*. Both use the last 14 days as inputs:

![equation 8](../visualizations/figures/eq_08.png)

**Prediction interval** (split conformal). For each home, horizon and model, take the *n* ≈ 84 absolute forecast errors from Jan–Mar 2026. *q* is the *k*-th smallest of them, and ℓ is the nominal level (0.80, 0.90 or 0.95). The interval and its coverage on the test are:

![equation 9](../visualizations/figures/eq_09.png)

![equation 10](../visualizations/figures/eq_10.png)



## Test results

**How the test was run.** All choices were saved beforehand, with checksums, in a "lock" file. Before opening the test data, the script checked the lock. It then retrained every model and confirmed that it reproduced the saved Jan–Mar 2026 forecasts exactly. Only then did it download Apr–Jun 2026. Forecasts were made every day from Mar 31 to Jun 29, for target dates Apr 7 – Jun 30. 675 of 676 homes were scored (57,323 home-days at 1 day ahead). Nothing was changed after the test data were opened.

### Accuracy

Test MAE, with validation MAE in brackets. Bold marks the lowest value in each column.

| Method | 1 day ahead | 3 days ahead | 7 days ahead |
| --- | --- | --- | --- |
| Persistence | 7.76 (7.77) | 9.69 (9.43) | 8.47 (8.40) |
| Seasonal naive | 8.48 (8.40) | 8.48 (8.40) | 8.47 (8.40) |
| Ridge, local | 6.43 (6.39) | 7.04 (6.92) | 7.36 (7.16) |
| Ridge, pooled | 6.24 (6.24) | **6.76** (6.69) | **7.05** (6.96) |
| Ridge, pooled, per-home scaling | 6.36 (6.33) | 6.96 (6.86) | 7.30 (7.18) |
| Random forest, local | 7.11 (6.84) | 7.53 (7.23) | 7.71 (7.43) |
| Random forest, pooled | 6.31 (6.19) | 6.83 (6.66) | 7.08 (6.91) |
| Random forest, pooled, per-home scaling | 6.53 (6.29) | 7.04 (6.79) | 7.30 (7.03) |
| MLP, local | 6.54 (6.48) | 7.13 (6.98) | 7.42 (7.24) |
| MLP, pooled | **6.22** (6.23) | 6.79 (6.75) | 7.09 (7.04) |
| MLP, pooled, per-home scaling | 6.40 (6.28) | 7.02 (6.79) | 7.37 (7.07) |
| LSTM, local | 7.15 (6.96) | 7.79 (7.56) | 7.93 (7.72) |
| LSTM, pooled | 6.27 (6.20) | 6.82 (6.69) | 7.09 (6.96) |
| LSTM, pooled, per-home scaling | 6.44 (6.26) | 7.03 (6.79) | 7.30 (7.07) |

- The best single model was MLP, pooled at 1 day ahead and Ridge, pooled at 3 and 7 days. Pooled random forest, the best model on validation, was 0.09, 0.08 and 0.03 behind.
- The ranking of models was fairly stable from validation to test (Spearman correlation 0.90, 0.93 and 0.97).
- Test errors were mostly a little higher than on validation, by up to about 0.3. Apr–Jun is a different season, and the models were not retrained after December.

### Pooled versus local

For each home we take its local MAE minus its pooled MAE, so a positive value means pooling lowered that home's error. The third column averages this over homes. The last three columns count homes by that difference; the ±0.5-minute cut-off is a display threshold we fixed before the analysis. Pooled means shared scaling here.

| Model | Horizon | Local MAE − pooled MAE (average over homes) | Homes: error lower by > 0.5 with pooling | Homes: within ±0.5 | Homes: error higher by > 0.5 with pooling |
| --- | --- | --- | --- | --- | --- |
| Ridge | 1 day | +0.19 | 97 | 541 | 37 |
|  | 3 days | +0.28 | 126 | 494 | 55 |
|  | 7 days | +0.31 | 119 | 495 | 61 |
| Random forest | 1 day | +0.80 | 182 | 481 | 12 |
|  | 3 days | +0.69 | 182 | 458 | 35 |
|  | 7 days | +0.63 | 190 | 434 | 51 |
| MLP | 1 day | +0.33 | 116 | 537 | 22 |
|  | 3 days | +0.34 | 147 | 480 | 48 |
|  | 7 days | +0.33 | 147 | 453 | 75 |
| LSTM | 1 day | +0.88 | 228 | 428 | 19 |
|  | 3 days | +0.96 | 268 | 366 | 41 |
|  | 7 days | +0.84 | 244 | 376 | 55 |

- Pooling helped every model at every horizon: most for LSTM and random forest, least for Ridge.
- **MLP and LSTM:** besides the training data, the two versions differ only in scaling (each home's own vs statewide) and batch size (64 vs 256).
- **Ridge and random forest:** we compared the versions chosen on validation. The pooled ones use direct forecasts and resident, RN and LPN history, while the local ones use recursive forecasts and CNA history only. For these two, the difference mixes pooling with those other choices.
- A paired Wilcoxon test across homes gives p < 0.001 everywhere, except Ridge at 7 days (p = 0.11). Homes share the same days, so these p-values are supporting evidence only.

### Choosing a model by group or by home

Before the test we fixed three **choice rules**:
1. one model for the whole state;
2. one model per bed-size group;
3. one model per home.

Each rule picks the model with the lowest validation MAE at that level. Test MAE:

| Choice rule | 1 day ahead | 3 days ahead | 7 days ahead |
| --- | --- | --- | --- |
| Rule 1: one model statewide | 6.31 | 6.83 | 7.08 |
| Rule 2: one model per bed-size group | 6.30 | 6.83 | 7.08 |
| Rule 3: one model per home | 6.44 | 7.11 | 7.34 |
| Best model per home, picked after seeing the test | 5.92 | 6.38 | 6.63 |

- Rule 3 (per home) did not keep its validation advantage. It was 0.12–0.28 worse than Rule 1. This study cannot say why. A likely reason is that, for a single home, the differences between the top models are small next to day-to-day variation.
- Rule 2 (by bed size) was within 0.02 of Rule 1. Rules by ownership or star rating were not tested.
- The last row picks each home's best model after seeing the test results, so it cannot be used in practice. It shows that lower errors are possible in principle, but choosing on validation did not capture them.

### Prediction intervals

The intervals are split conformal. For each home, horizon and model, the half-width is a quantile of the absolute errors from Jan–Mar 2026 (about 84 per home), and the lower bound is set to no less than zero. The table shows coverage for pooled random forest, with mean interval width in brackets (minutes):

| Nominal level | 1 day ahead | 3 days ahead | 7 days ahead |
| --- | --- | --- | --- |
| 80% | 78.9% (19.3) | 78.8% (20.9) | 78.9% (21.7) |
| 90% | 89.4% (26.0) | 89.4% (28.2) | 89.2% (29.2) |
| 95% | 94.1% (32.0) | 94.1% (34.7) | 93.9% (35.7) |

![Coverage by group](../visualizations/figures/02_test_coverage_by_group.png)

- Coverage was slightly below nominal: about 89% for the 90% interval and about 94% for the 95% interval. Across all 14 models, 90% coverage ranged from 88.2% to 89.6%.
- Coverage was similar across bed-size and star-rating groups. Government homes (17) were lower, at about 86%.
- For individual homes, coverage varies, because each home has only about 85 test days. 55–74 of 671 homes were more than 10 points below 90%.
- Intervals were wider for small homes and government homes (about 36 and 40 minutes at 90%, vs 21–24 for larger homes), because their forecasts miss by more.

## What is still open

- **Early warning of low staffing was not evaluated.** Week 15 covers forecast accuracy and prediction intervals only. To add it to the paper, we would need to define a low-staffing event (for example, below 120 CNA minutes per resident-day, as in Week 9.5), then report how many events are caught and how many alarms are false. Otherwise it stays a potential application.
- **Scope.** The results cover 676 eligible Florida homes with complete 2025 data. We have not tested new homes, homes with short histories, or other states.
- **One test quarter.** The test covers Apr–Jun 2026 only. Results may differ in other seasons.
- **Group rules.** Only choice by bed size was tested. Ownership and star rating were used to break down results, not to choose models.

## Progress

| Step (planned date) | Status |
| --- | --- |
| Tune Ridge and random forest (Dec 11) | Done |
| Recursive vs direct (Dec 11) | Done |
| Add residents, RN and LPN as inputs (Dec 11) | Done |
| Add MLP and LSTM (Dec 11) | Done |
| Results by bed size, ownership and star rating | Done |
| Lock the design, refit on 2025, build prediction intervals from Jan–Mar 2026 (Dec 15) | Done |
| One-time test on Apr–Jun 2026 (Dec 18) | Done (Dec 11). It should not be rerun with changed models, because the test data have now been seen. |

## Validation steps (Oct–Dec 2025)

Everything below comes from the validation period: forecasts for Oct 7 – Dec 31, 2025, on the same 676 homes and dates as Week 14. We used these results to make choices, so they are optimistic.

Pooled models were run with shared scaling and with per-home scaling (see Definitions). "Pooled" without a qualifier means shared scaling.

Summary of the steps:
- **Tuning** helped a little. The best mean MAE went from 6.65 to 6.61, and Ridge's penalty barely matters when pooled.
- **Recursive vs direct** was mixed, with differences of at most 0.12.
- **Extra inputs** (residents, RN, LPN) hurt local models by up to 0.87 and changed pooled models by 0.05 or less.
- **Pooled random forest** had the lowest MAE at every horizon. Pooled Ridge and LSTM were within about 0.05.
- **MLP and LSTM** improved a lot with pooling, but they matched rather than beat random forest and Ridge. The one exception is tiny: by RMSE, pooled LSTM was best at 1 day (9.49 vs 9.49 for Ridge and 9.52 for random forest).
- **Every type of home:** pooled random forest was best or close to best in every bed-size, ownership and star-rating group. Errors were much larger for small, government and higher-rated homes.

### 1. Tuning

We tried a few settings for each model and kept the one with the lowest validation MAE, averaged over 1, 3 and 7 days. For Ridge, the setting is the penalty (alpha). For random forest, it is the minimum leaf size and the share of inputs considered at each split.

| Model | Week 14 setting | Chosen setting | MAE before | MAE after |
| --- | --- | --- | --- | --- |
| Ridge, local | alpha=1.0 | alpha=10.0 | 6.83 | 6.82 |
| Ridge, pooled | alpha=1.0 | alpha=100.0 | 6.69 | 6.69 |
| Ridge, pooled, per-home scaling | alpha=1.0 | alpha=0.1 | 6.83 | 6.83 |
| Random forest, local | min leaf=8,share of inputs per split=1.0 | min leaf=8,share of inputs per split=0.33 | 7.17 | 7.17 |
| Random forest, pooled | min leaf=8,share of inputs per split=1.0 | min leaf=20,share of inputs per split=0.33 | 6.65 | 6.61 |
| Random forest, pooled, per-home scaling | min leaf=8,share of inputs per split=1.0 | min leaf=8,share of inputs per split=0.33 | 6.74 | 6.70 |

Only pooled random forest improved noticeably, by about 0.04. The other changes were below 0.01.

### 2. Recursive vs direct

Recursive and direct are defined above. The two are identical at 1 day, so the table shows mean MAE at 3 and 7 days. Inputs here are CNA history only.

| Model | Recursive | Direct | Kept |
| --- | --- | --- | --- |
| Ridge, local | 7.04 | 7.12 | recursive |
| Ridge, pooled | 6.89 | 6.86 | direct |
| Ridge, pooled, per-home scaling | 7.05 | 7.09 | recursive |
| Random forest, local | 7.33 | 7.41 | recursive |
| Random forest, pooled | 6.82 | 6.80 | direct |
| Random forest, pooled, per-home scaling | 6.91 | 7.03 | recursive |

Direct was slightly better for the two pooled models with shared scaling, and recursive was better for the others. All differences are 0.12 or less. Each model keeps the strategy that did better for it.

### 3. Extra inputs

Starting from each model's setting and strategy above, we added one input set at a time:
- **summaries:** 7-day mean, 14-day mean, 7-day SD and 7-day range of CNA;
- **residents, RN, LPN:** the last 14 days of resident count, and of RN and LPN minutes per resident-day.

Values are mean MAE over 1, 3 and 7 days.

| Model | CNA history only | + weekly summaries | + residents, RN, LPN | Kept |
| --- | --- | --- | --- | --- |
| Ridge, local | 6.82 | 6.88 | 7.70 | CNA only |
| Ridge, pooled | 6.67 | 6.66 | 6.63 | + residents, RN, LPN |
| Ridge, pooled, per-home scaling | 6.83 | 6.82 | 6.79 | + residents, RN, LPN |
| Random forest, local | 7.17 | 7.18 | 7.44 | CNA only |
| Random forest, pooled | 6.60 | 6.61 | 6.59 | + residents, RN, LPN |
| Random forest, pooled, per-home scaling | 6.70 | 6.71 | 6.76 | CNA only |

- **Local models got clearly worse** with residents, RN and LPN. With 259 training days per home, four times as many inputs is too many.
- **Pooled models changed by 0.05 or less.** Our rule keeps the lowest value, so some pooled models now use residents, RN and LPN, but these are near ties.
- In recursive forecasts, future resident and staff values are unknown, so we hold them at their last observed value.

### 4. Validation results

Validation MAE. Bold marks the lowest value in each column.

| Method | 1 day ahead | 3 days ahead | 7 days ahead |
| --- | --- | --- | --- |
| Persistence | 7.77 | 9.43 | 8.40 |
| Seasonal naive | 8.40 | 8.40 | 8.40 |
| Ridge, local | 6.39 | 6.92 | 7.16 |
| Ridge, pooled | 6.24 | 6.69 | 6.96 |
| Ridge, pooled, per-home scaling | 6.33 | 6.86 | 7.18 |
| Random forest, local | 6.84 | 7.23 | 7.43 |
| Random forest, pooled | **6.19** | **6.66** | **6.91** |
| Random forest, pooled, per-home scaling | 6.29 | 6.79 | 7.03 |
| MLP, local | 6.48 | 6.98 | 7.24 |
| MLP, pooled | 6.23 | 6.75 | 7.04 |
| MLP, pooled, per-home scaling | 6.28 | 6.79 | 7.07 |
| LSTM, local | 6.96 | 7.56 | 7.72 |
| LSTM, pooled | 6.20 | 6.69 | 6.96 |
| LSTM, pooled, per-home scaling | 6.26 | 6.79 | 7.07 |

- Pooled random forest had the lowest MAE at every horizon; pooled Ridge was within 0.05.
- Lowest RMSE: LSTM, pooled at 1 day, Random forest, pooled at 3 days, Random forest, pooled at 7 days.
- **MLP and LSTM.** Pooled LSTM was close to pooled random forest (+0.01, +0.03 and +0.05 at 1, 3 and 7 days); pooled MLP was a little further behind. Local versions were clearly worse (1-day MAE 0.25 higher for MLP, 0.76 higher for LSTM).
- **Neural network setup.** MLP: 14 inputs → 16 hidden units → 1 output. LSTM: 16 hidden units reading the 14 days in order. Week 13 settings, 30 epochs, CNA history only, recursive forecasts; no further tuning. Each was trained with 3 random seeds and the forecast is their average. For pooled LSTM, single seeds had 1-day MAE 6.22–6.25; the 3-seed average had 6.20.

### 5. Results by type of home

1-day validation MAE by group. Groups with few homes (government: 17; no star rating: 6) are less certain.

| Size | Homes | Persistence | Ridge, local | Ridge, pooled | RF, local | RF, pooled | LSTM, pooled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ≤100 beds | 166 | 10.45 | 8.70 | 8.57 | 9.46 | 8.49 | 8.54 |
| 101–120 beds | 323 | 7.07 | 5.83 | 5.69 | 6.15 | 5.64 | 5.65 |
| >120 beds | 187 | 6.58 | 5.30 | 5.13 | 5.72 | 5.10 | 5.09 |

| Ownership | Homes | Persistence | Ridge, local | Ridge, pooled | RF, local | RF, pooled | LSTM, pooled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| For profit | 535 | 7.42 | 6.08 | 5.93 | 6.53 | 5.87 | 5.89 |
| Non profit | 124 | 8.61 | 7.23 | 7.09 | 7.71 | 7.08 | 7.07 |
| Government | 17 | 12.53 | 9.96 | 9.86 | 10.19 | 9.62 | 9.70 |

| Star rating | Homes | Persistence | Ridge, local | Ridge, pooled | RF, local | RF, pooled | LSTM, pooled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 star | 102 | 6.94 | 5.57 | 5.53 | 5.93 | 5.48 | 5.49 |
| 2 star | 133 | 6.75 | 5.64 | 5.51 | 6.00 | 5.47 | 5.49 |
| 3 star | 149 | 7.47 | 6.04 | 5.93 | 6.31 | 5.85 | 5.87 |
| 4 star | 135 | 8.29 | 6.80 | 6.64 | 7.50 | 6.53 | 6.55 |
| 5 star | 151 | 8.99 | 7.53 | 7.28 | 8.08 | 7.28 | 7.28 |
| missing | 6 | 9.11 | 7.63 | 7.30 | 8.21 | 7.46 | 7.52 |

![Local MAE minus pooled MAE by group](../visualizations/figures/01_gain_by_group.png)

- **Some homes are much harder to forecast.** MAE was about 8.5 for homes with ≤100 beds, against about 5.1 for homes with more than 120 beds. Government and 4–5 star homes were also harder.
- **Pooled random forest was best or close to best in every group.** It was within 0.2 of the best at 1, 3 and 7 days. Where another model won a group (for example pooled LSTM for homes with more than 120 beds, at 1 day), the margin was 0.01 or less, except in the 6 homes with no star rating.
- **Pooling helped random forest in every group,** by about 0.45–0.97 at 1 day. For Ridge the difference was small (about 0.04–0.33).

### 6. Choice rules picked on validation

The three choice rules from the test section, as picked on validation. All three choose among the same 14 models, separately for each horizon. If a bed-size group had fewer than 20 homes, Rule 2 would fall back to Rule 1. If a home had fewer than 60 validation days, Rule 3 would fall back to Rule 2.

| Horizon | Rule 1: statewide | Rule 2: by bed size | Rule 3: per home |
| --- | --- | --- | --- |
| 1 day ahead | Random forest, pooled | ≤100 beds: Random forest, pooled; 101–120 beds: Random forest, pooled; >120 beds: LSTM, pooled | 13 different methods; most common: Ridge, pooled, per-home scaling (97 homes) |
| 3 days ahead | Random forest, pooled | ≤100 beds: Random forest, pooled; 101–120 beds: Random forest, pooled; >120 beds: Random forest, pooled | 13 different methods; most common: Ridge, pooled, per-home scaling (116 homes) |
| 7 days ahead | Random forest, pooled | ≤100 beds: Random forest, pooled; 101–120 beds: Random forest, pooled; >120 beds: Random forest, pooled | 13 different methods; most common: Ridge, pooled, per-home scaling (102 homes) |

Rules 1 and 2 differ only at 1 day ahead, where one size group picks a different method by a very small margin. Rule 3 spreads homes across many different models. See the test section for how each rule performed.

### 7. The lock and the prediction intervals

Before any Apr–Jun 2026 data were opened, the following were saved with checksums in `visualizations/lock/`:
- the models, settings, strategies and inputs;
- the three choice rules;
- the test dates and scoring rules;
- the rules for missing data;
- the interval half-widths.

**Refit and calibration.** Every model was retrained on all of 2025. It then forecast every day from Dec 31, 2025 to Mar 30, 2026, for target dates Jan 7 – Mar 31. Of the 676 homes, 672 have Jan–Mar 2026 data, all with every day valid. The other 4 have no records that quarter, so they get no interval.

Mean width of the 90% interval (minutes), set from the Jan–Mar 2026 errors:

| Method | 1 day ahead | 3 days ahead | 7 days ahead |
| --- | --- | --- | --- |
| LSTM, pooled | 26.1 | 28.5 | 29.8 |
| Persistence | 33.0 | 39.6 | 36.1 |
| Random forest, pooled | 26.2 | 28.5 | 29.6 |
| Ridge, pooled | 26.2 | 28.3 | 29.7 |

## Questions for you

1. Choosing by bed size added little. Should we also test choice by ownership or star rating, or report one statewide model together with accuracy by type of home?
2. Extra inputs (residents, RN, LPN) did not clearly help. Should we try them in another form, or keep the paper on CNA history?
3. The top pooled models (random forest, Ridge, MLP, LSTM) were within about 0.1 minute of each other on the test. Should the paper treat them as tied and lead with the clearer results: pooling helps, and per-home choice did not hold up?
4. Should the paper include early warning of low-staffing periods? If so, which event definition should we use (for example, below 120 CNA minutes per resident-day)?
