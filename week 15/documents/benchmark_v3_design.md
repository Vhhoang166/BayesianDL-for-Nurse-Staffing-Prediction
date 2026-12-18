# Benchmark v3: design (written before any v3 model is fitted)

Goal (from the Week 14 meeting): show that the comparison is **comprehensive** on four axes:
models, metrics, data strategy and features. Then turn the results into **recommendations**
by type of home and by task. Everything below is fixed before fitting.

## Data and periods (unchanged from Week 15)

- Homes: the 676 in `week 14/visualizations/cohort/cohort_ids.txt`.
- Target: y = 60 × CNA hours / residents.
- Fit: Jan–Sep 2025.
- Validation: forecasts for Oct 7 – Dec 31, 2025. Used for all tuning and feature choices.
- Refit: all of 2025, with the chosen settings.
- Out-of-sample period 1: Jan 7 – Mar 31, 2026. Point accuracy is reported. These errors also calibrate the prediction intervals.
- Out-of-sample period 2: Apr 7 – Jun 30, 2026. Point accuracy and intervals are reported.
- **Caveat.** Apr–Jun 2026 was already opened once, for the 14 Week 15 models. The v3 models are chosen on validation only, and their settings are saved (lock v3) before they are scored on 2026. Still, Apr–Jun 2026 is no longer an untouched period. We report both 2026 quarters and state this in the paper.
- Horizons: 1, 3 and 7 days ahead. Origins are daily. The same (home, day) pairs are scored for every model.

## Axis 1: models (37 configurations, 24 algorithms)

| Family | Algorithms | Scope |
| --- | --- | --- |
| Baselines | persistence, seasonal naive (same weekday last week), 7-day moving average | per home |
| Statistical time series | ARIMA (order by AIC from a small grid), SARIMA with a weekly season, ETS (Holt–Winters, additive weekly season) | local |
| Linear / regularized | OLS autoregression, Ridge, Lasso, Elastic Net | local and pooled |
| Tree / ensemble | CART, bagged trees, random forest, extra trees, histogram gradient boosting, XGBoost | local and pooled |
| Neural networks | MLP, LSTM, GRU, 1-D CNN, small Transformer encoder | local and pooled |
| Pretrained foundation model | Chronos-Bolt (zero-shot, no training on our data), if it can be installed | — |

- Each trainable model gets a small validation grid (2–6 settings). The setting with the lowest mean validation MAE over the three horizons is kept.
- Neural networks use 3 seeds, averaged.
- Multi-step strategy:
  - Recursive and direct are both tried for the linear and tree models; each keeps the better one on validation.
  - Neural networks are recursive.
  - Statistical models use their native multi-step forecasts.

## Axis 2: data strategy

- **Local:** one model per home.
- **Pooled, shared scaling:** one model on all homes, with statewide mean and SD.
- **Pooled, per-home scaling:** one model on all homes, each home standardized by its own mean and SD. This variant is tried for the representative models only.

## Axis 3: features (pooled models; local models use what fits in 259 days)

Candidate pool. It was drafted with help from a generative-AI assistant and reviewed by us; every feature uses only information available on the forecast day.

| Set | Features | Meaning |
| --- | --- | --- |
| F0 | CNA lags 1–14 | recent history |
| F1 | + rolling mean (7, 14, 28 days), SD (7, 28), 7-day min and max | average level and variability |
| F2 | + target-day calendar: day-of-week (sin/cos and weekend flag), US federal holiday flag, month (sin/cos) | periodic / seasonal pattern |
| F3 | + frequency: amplitude and phase of the 7-day and 3.5-day cycles in the last 28 days (DFT) | strength of the weekly cycle |
| F4 | + residents, RN and LPN minutes per resident-day (lags 1–14) | other operations of the home |
| F5 | + home characteristics: bed count, ownership, star rating, region, urban/rural | facility profile (pooled only) |

- **Study design:**
  - Add one set at a time on three representative pooled models (Ridge, random forest, XGBoost).
  - Then a statistical screening step: rank all features by permutation importance on a training-only hold-out (Jul–Sep 2025 inside the fit period), and keep the smallest set within 1% of the best validation MAE.
- **Final:** every pooled ML model uses the input set chosen on validation for its family.

## Axis 4: metrics

| Type | Metric | Role |
| --- | --- | --- |
| Point, absolute | MAE, RMSE, mean error (bias) | size of the miss; large misses; direction |
| Point, relative | MAPE (actual > 1), sMAPE, MASE (scaled by each home's in-sample seasonal-naive MAE) | comparable across homes of different level |
| Interval | coverage (PICP), mean width (MPIW), normalized width (width / mean actual), Winkler interval score | calibration, sharpness, and both together |
| Ranking | mean rank across homes, win share, Friedman test with Nemenyi critical difference | which models are really different |

- Interval method (all models): split conformal, using absolute errors from Jan–Mar 2026 per home, horizon and model. Nominal levels are 80, 90 and 95%.

## Groups for recommendations

- **Size:** ≤100, 101–120, >120 beds.
- **Ownership:** for-profit, non-profit, government.
- **Quality:** star rating grouped as low (1–2), medium (3), high (4–5).
- **Region:** AHCA health planning districts grouped as North (1–4), Central (5–7), South (8–11).
- **Urban / rural:** USDA RUCC 2023; metro (codes 1–3) vs non-metro (4–9).

Recommendation tables: for each group and task, the top models and whether they differ significantly. Tasks:
- 1-day point forecasts;
- 7-day point forecasts;
- 90% intervals (Winkler score).

## Outputs

- One results table per axis.
- A ranking table by group and task.
- A pipeline figure.
- A manuscript skeleton on the IISE format.
