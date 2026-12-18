# Week 14: Statewide data check and first forecasting results

## Summary

- **Study group: 676 Florida nursing homes.** Florida had 689 homes in the CMS payroll staffing data for Oct–Dec 2025. All 689 matched the CMS facility information file (beds, ownership, star rating). Of the 689 homes, 682 had valid records for all 365 days of 2025. After applying the zero-CNA rule, 676 remained in the study group.
- **What we forecast:** certified nursing assistant (CNA) minutes per resident-day, made each day for 1, 3 and 7 days ahead. Every method is scored on the same 676 homes and the same 86 dates (Oct 7 – Dec 31, 2025).
- **Main result so far:** both learning methods (Ridge and random forest) miss by less than the two simple rules. Training one shared model on all homes clearly helped random forest. For Ridge the difference was small.
- **Status:** model settings are not tuned yet. The final test period (Apr–Jun 2026) has not been downloaded or opened.
- **Two decisions I would like your view on:** the size groups and the rule for choosing the study group (see "Questions for you").

## Main results (Dec 4 milestone)

The numbers are the **average forecast miss (MAE)** in CNA minutes per resident-day. Lower is better. For example, 6.24 means the forecast was off by 6.24 minutes per resident per day on average.

"One home" means a separate model for each home, trained only on that home's own history (a **Local** model). "All homes" means one shared model trained on all 676 homes together (a **Global** model). Both kinds forecast a home from that home's own last 14 days.

| Method | 1 day ahead | 3 days ahead | 7 days ahead |
| --- | --- | --- | --- |
| Repeat the forecast day's value (persistence) | 7.77 | 9.43 | 8.40 |
| Use the same weekday last week (seasonal naive) | 8.40 | 8.40 | 8.40 |
| Ridge, one home | 6.40 | 6.93 | 7.17 |
| Ridge, all homes, shared scaling | 6.28 | 6.77 | 7.01 |
| Ridge, all homes, scaling within each home | 6.37 | 6.91 | 7.20 |
| Random forest, one home | 6.79 | 7.25 | 7.47 |
| Random forest, all homes, shared scaling | **6.24** | **6.73** | **6.98** |
| Random forest, all homes, scaling within each home | 6.32 | 6.83 | 7.08 |

How the two simple rules work. Suppose the forecast is made on Nov 10:

- **Persistence** uses the Nov 10 value as the forecast for Nov 11, Nov 13 and Nov 17.
- **Seasonal naive** uses the same weekday one week earlier. The forecast for Nov 11 is the Nov 4 value.

How the two "all homes" versions differ. Before training, the numbers are put on a common scale:

- **Shared scaling** uses one statewide average and spread for every home. The model can still see that some homes usually staff at about 110 minutes and others at about 160.
- **Scaling within each home** uses each home's own average and spread. The model sees each home's ups and downs, but not its usual level. Forecasts are converted back to minutes afterwards.

What the table shows:

- **Every learning model misses by less than both simple rules,** at every horizon. One day ahead, the best miss is about 1.5 minutes smaller than persistence.
- **Misses grow with the horizon:** about 6.2 one day ahead and about 7.0 seven days ahead for the best method.
- **Random forest gains the most from training on all homes.** It has the largest miss of the learning models when trained on one home, and the smallest when trained on all homes. These are first, untuned settings, so we cannot yet say why.
- **Shared scaling did as well as or a little better than scaling within each home,** for both models. One possible reason is that a home's usual level is useful information for the shared model. This needs more testing.
- **Persistence misses more at 3 days than at 7 days.** This fits a weekly staffing pattern, since a 7-day forecast lands on the same weekday, but we have not tested that directly.
- **The winner depends on the measure.** We also computed RMSE, a measure that gives large misses more weight. Ridge and random forest trained on all homes with shared scaling are the two best by both measures. By RMSE, Ridge is slightly better one day ahead (9.55 vs 9.60), and random forest is slightly better at 3 and 7 days.
- These numbers are lower than in Week 13, but they cannot be compared. The homes, the year and the dates are all different.

### Does training on all homes help, and for which homes?

![Gain from training on all homes, by size](../visualizations/figures/01_local_global_gain_by_size.png)

For each home we compute the **gain:** the one-home miss minus the all-homes miss. A positive gain means training on all homes gave that home a smaller miss.

Each bar is the average gain in a size group. The whiskers are an approximate 95% interval for that average. They assume the homes are independent of each other, and they are not forecast ranges.

| Model, all-homes version | 1 day ahead | 3 days ahead | 7 days ahead |
| --- | --- | --- | --- |
| Random forest, shared scaling | +0.55 (191 / 458 / 27) | +0.52 (173 / 462 / 41) | +0.50 (185 / 419 / 72) |
| Random forest, scaling within each home | +0.47 (187 / 470 / 19) | +0.42 (171 / 480 / 25) | +0.40 (179 / 461 / 36) |
| Ridge, shared scaling | +0.12 (88 / 546 / 42) | +0.16 (111 / 496 / 69) | +0.16 (119 / 467 / 90) |
| Ridge, scaling within each home | +0.03 (64 / 551 / 61) | +0.02 (73 / 530 / 73) | −0.03 (76 / 516 / 84) |

Each cell gives the average gain, then in brackets the number of homes that are better / about the same / worse. "About the same" means the gain is within ±0.5 minutes. This is a display threshold we fixed in advance. It is not evidence that smaller differences do not matter in practice.

What this shows:

- **Random forest:** training on all homes helped at every horizon and in every size group. Most homes are about the same, but many more homes got better than got worse.
- **Ridge:** the two ways of training give almost the same result. Between 467 and 551 of the 676 homes are about the same.
- **Size groups:** the ≤100-bed group has the highest average gain for random forest and a small average loss for Ridge with scaling within each home. That group also has the widest whiskers, and the whiskers of all three groups overlap. The figure does not show that small homes benefit more than other homes.
- **The average is pulled up by some large gains.** For random forest, the gain of the typical (median) home is about 0.14–0.22 minutes, smaller than the average.

## Questions for you

1. **Size groups.** Florida homes cluster around 120 beds: 256 of the 689 have exactly 120. The Week 10 groups (<50 / 50–100 / >100 beds) would leave only 34 homes in the smallest group. I propose ≤100 / 101–120 / >120 beds, which gives 166 / 323 / 187 homes in the study group. These cut points were chosen from the bed counts before any results were seen. Is this acceptable?
2. **Study group rule.** Keep homes with a valid record on all 365 days of 2025, and with zero CNA hours on at most 1% of days (at most 3 days). This keeps 676 of 689 homes. Is this rule acceptable?
3. **Paper focus.** Which comparisons would you most like to see in the six-page paper?

## How a forecast is made

![One forecast example](../visualizations/figures/02_forecast_example.png)

On Nov 10 (dashed line), each model looks at the last 14 days of CNA staffing (shaded area) and forecasts 1, 3 and 7 days ahead. The colored dots are the forecasts made on Nov 10. The black line to the right of Nov 10 shows what happened afterwards, which the models had not seen.

We chose this home by a fixed rule: a 120-bed home whose gain from training on all homes is closest to the statewide middle value. It is a typical case, not a best case.

This example also shows that the overall average does not hold for every forecast. One day ahead, the one-home model was closer to what happened (127.8 vs 124.5 actual) than the all-homes model (131.9). At 3 and 7 days, the all-homes model was slightly closer. Both models predict a smoother path than the real staffing, which goes up and down a lot within the week.

We repeat this every day from Sep 30 to Dec 30, for every home. To forecast 3 or 7 days ahead, a model forecasts one day at a time. Each forecast is used as an input for the next day, and no real future values are used along the way. This is called a **recursive** forecast.

### Setup

| Item | Choice |
| --- | --- |
| Data history used | Jan 1 – Sep 30, 2025 |
| First training example | Target date Jan 15, 2025, because each example needs the 14 days before it |
| Training examples | 259 per home; 175,084 for the all-homes model |
| Forecast days | Every day from Sep 30 to Dec 30, 2025 |
| Dates scored | Oct 7 – Dec 31, 2025: 86 dates × 676 homes = 58,136 pairs at each horizon |
| Ridge setting | Penalty 1 (not tuned) |
| Random forest setting | 80 trees, at least 8 days per leaf (not tuned) |
| Other | Forecasts below zero are set to zero |

### Run time

On a laptop with 8 processor cores, the full benchmark ran in under 2 minutes. Ridge took a few seconds. Random forest took about 13 seconds for the 676 one-home models and about 40 seconds for each all-homes model. Adding neural network models (MLP and LSTM, with 3 random starts each) should therefore be practical.

### What these results do and do not show

- They come from the **validation** period (Oct–Dec 2025). We use this period to compare methods and choose settings, so it is not an independent test. The final answer will come from Apr–Jun 2026, opened once after all choices are saved.
- The study group was chosen using all of 2025, including these validation months. No 2026 data were used.
- Model settings are **not tuned** yet, so the gap between one-home and all-homes training may change.
- Oct–Dec includes Thanksgiving and Christmas, while Apr–Jun does not. Rankings may shift between seasons.

## Data check (Nov 30 milestone)

### Time periods

| Period | Target dates | Used for | Status |
| --- | --- | --- | --- |
| Training | Jan 15 – Sep 30, 2025 (history from Jan 1) | Models learn from these days | Used |
| Validation | Oct 7 – Dec 31, 2025 | Compare methods, choose settings | Used in this report |
| Calibration | Jan 7 – Mar 31, 2026 | Set the width of forecast ranges | Not downloaded |
| Test | Apr 7 – Jun 30, 2026 | Final, one-time evaluation | Not downloaded |

The validation, calibration and test target dates each start on the 7th. This way, a 7-day-ahead forecast is always made after the previous period has ended.

### From 689 to 676 homes

| Step | Homes |
| --- | --- |
| Florida homes in PBJ, Oct–Dec 2025 | 689 |
| Matched to the CMS facility information file | 689 |
| Valid record on all 365 days of 2025 | 682 (6 have gaps; 1 has no Jan–Sep history) |
| Zero CNA hours on at most 1% of days | 676 (6 left out) |

A day counts as valid when PBJ has a record, the resident count is above zero, and CNA hours are reported and not negative.

| Size group | Homes in Oct–Dec 2025 | Kept | Left out |
| --- | --- | --- | --- |
| ≤100 beds | 172 | 166 | 6 (3.5%) |
| 101–120 beds | 328 | 323 | 5 (1.5%) |
| >120 beds | 189 | 187 | 2 (1.1%) |
| Total | 689 | 676 | 13 (1.9%) |

Few homes are left out in any group. The ≤100-bed group loses the most.

## Next steps

1. Tune the main settings on the validation period (Ridge penalty, random forest leaf size).
2. Add MLP and LSTM neural networks, trained on one home and on all homes.
3. Compare inputs: the last 14 days only; plus weekly summaries; plus resident count and other staff hours.
4. Compare recursive and direct forecasting at 3 and 7 days. A direct forecast uses a separate model trained to forecast exactly 3 or 7 days ahead.
5. Build forecast ranges on the calibration period, then save all choices in a lock file before opening the test period.

## Appendix A. Words used in this report

| Term | Meaning in plain words |
| --- | --- |
| PBJ | Payroll-Based Journal. CMS data where each nursing home reports, for each day, the hours worked by each type of staff and the number of residents. |
| CNA | Certified nursing assistant. CNAs give most of the hands-on daily care. |
| CNA minutes per resident-day | What we forecast: CNA hours that day × 60, divided by the number of residents that day. Example: 260 CNA hours for 120 residents = 130 minutes per resident. |
| CMS facility information file | The CMS "Provider Information" file, with one row per home: beds, ownership and star rating. We use the version that was public until Sep 24, 2025. |
| Certified beds | The number of beds the home is approved for. Used to group homes by size. |
| Study group (cohort) | The homes included in the analysis. |
| Validation period | A period used to compare methods and choose settings. It can be looked at many times. |
| Calibration period | A later period used to set the width of forecast ranges. |
| Test period | The final period. It is opened only once, after every choice is fixed and saved. |
| Forecast day (origin) | The day the forecast is made. Only data up to and including that day are used. |
| Ridge regression | A straight-line model: the forecast is a weighted sum of the last 14 days. |
| Random forest | A model that averages many decision trees. Each tree is a set of if-then rules learned from the data. |
| MAE | Mean absolute error: the average size of the forecast miss. |
| RMSE | Root mean squared error: like MAE, but large misses count more. |
| Recursive forecast | Forecast one day at a time, using each forecast as an input for the next day. |
| Direct forecast | A separate model trained to forecast exactly 3 or 7 days ahead in one step. |

## Appendix B. More detail on the data

**Ownership and star rating** (689 homes in Oct–Dec 2025): 543 for-profit, 129 non-profit, 17 government. Star ratings: 107 one-star, 135 two-star, 150 three-star, 138 four-star, 153 five-star, 6 without a rating. The government group is small, so results for it will be reported with counts and read with care.

**Size splits we considered**

| Size split | Group 1 | Group 2 | Group 3 |
| --- | --- | --- | --- |
| Week 10: <50 / 50–100 / >100 beds | 34 | 138 | 517 |
| ≤99 / 100–150 / >150 | 162 | 395 | 132 |
| **Proposed: ≤100 / 101–120 / >120** | **172** | **328** | **189** |
| Equal thirds: ≤116 / 117–120 / >120 | 235 | 265 | 189 |

These counts are for the 689 homes before the study group rule. The equal-thirds split looks balanced, but 256 of its 265 middle homes have exactly 120 beds, so the middle group stands for almost a single bed count. The proposed split keeps 100 from Week 10, adds 120 (the middle value), and never puts homes with the same bed count in two groups.

**Daily data quality**

| | Jan–Sep 2025 | Oct–Dec 2025 |
| --- | --- | --- |
| Home-days on the calendar | 188,097 | 63,388 |
| Days with no PBJ record | 728 | 0 |
| Days with resident count missing or zero | 115 | 29 |
| Days with CNA hours missing or negative | 0 | 0 |
| Homes with every day valid | 683 | 688 |

Most problems come from a few homes that are missing a whole quarter. The six homes left out for zero CNA hours had such days on 2.5% to 16.7% of days. We describe these as unusual patterns. We have not checked the original records, so we do not know whether they are reporting errors.
