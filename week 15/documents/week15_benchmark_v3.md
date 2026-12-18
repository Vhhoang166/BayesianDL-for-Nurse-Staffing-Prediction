# Week 15 (v3): Comprehensive benchmark of 40 forecasting models

## What changed after the Week 14 meeting

Dr. Li asked for a **comprehensive** comparison on four axes, plus guidance for decision makers on which models work for which homes and tasks. Benchmark v3 extends Week 15 as follows:

| Axis | Week 15 | Benchmark v3 |
| --- | --- | --- |
| Models | Ridge, random forest, MLP, LSTM (+2 baselines) | **40 configurations, 22 methods**: 3 baselines; ARIMA, SARIMA, ETS; OLS, Ridge, Lasso, Elastic Net; CART, bagging, random forest, extra trees, gradient boosting, XGBoost; MLP, LSTM, GRU, 1-D CNN, Transformer; Chronos-Bolt (zero-shot foundation model) |
| Data strategy | local, pooled (shared scaling), pooled (per-home scaling) | same three; per-home scaling kept for Ridge, random forest and XGBoost |
| Features | CNA lags; + summaries; + residents/RN/LPN | six groups: lags, rolling statistics, calendar (day of week, holidays), frequency (weekly cycle), other staff, home characteristics; plus a statistical screening of the pool |
| Metrics | MAE, RMSE; coverage, width, interval score | + bias, MAPE, sMAPE, MASE, normalized width; mean rank, Friedman test, Nemenyi critical difference |
| Horizons / strategy | 1, 3, 7 days; recursive vs direct | same, chosen per model |
| Groups | size, ownership, star rating | size, ownership, **quality tiers** (low 1–2 / medium 3 / high 4–5 stars) for both the **CMS staffing rating** and the overall rating, **region** (North / Central / South), **urban vs rural** |
| Evaluation periods | Apr–Jun 2026 | **Jan–Mar 2026 and Apr–Jun 2026** |

![Pipeline](../visualizations/figures/v3_00_pipeline.png)

**How the two 2026 quarters are used.** All v3 choices were made on the Oct–Dec 2025 validation period and saved (lock v3) before the 2026 forecasts were made; the models were refit on all of 2025.

- **Jan–Mar 2026** gives point-forecast errors outside the training period (nothing was selected on it). It is also the calibration period for the prediction intervals, so interval quality is **not** judged on it.
- **Apr–Jun 2026** is used to score both point forecasts and intervals. However, it had already been opened once, for the 14 Week 15 models, so it is not an untouched test period.
- Chronos-Bolt was added after lock v3 (in an addendum saved before its 2026 forecasts were made).

## Key findings

1. **A pretrained foundation model, used zero-shot, was the most accurate configuration as run.** Chronos-Bolt was not trained or tuned on our data. Its 1-day MAE was 5.99 in Apr–Jun 2026 and 5.87 in Jan–Mar 2026. The best trained model reached 6.13 (OLS, pooled) and 5.89 (XGBoost, pooled). At 7 days the margin is smaller: 6.87 vs 6.94 in Apr–Jun. It also had the best 90% interval score at 1 day (34.85 vs 35.88). This compares the configurations as run: Chronos reads each home's full history up to the forecast day, while the pooled linear and tree models use at most the last 28 days, the local linear and tree models and the neural networks the last 14 days, and ARIMA, SARIMA and ETS run over each home's full series with parameters fitted on 2025. With only the last 28 days as input, Chronos's 1-day MAE in Apr–Jun was 6.62 (last 14 days: 6.99), compared with 5.99 with full history and 6.13 for the best trained model (see the context check below). So its lead depends on the long input: with a 28-day input, 25 of the 39 other models had a lower 1-day MAE, including every pooled model except pooled CART. Whether the machine-learning models would also gain from a longer input window is not yet tested.
2. **Among trained models, pooled configurations dominate,** and the best pooled models are nearly tied. Pooled linear models (OLS, Ridge) lead in Apr–Jun, and pooled boosting and tree ensembles lead in Jan–Mar, with gaps of a few hundredths of a minute.
3. **Pooled configurations beat one-model-per-home configurations** in 45 of 45 model–horizon comparisons in Apr–Jun and 45 of 45 in Jan–Mar (15 trainable model types × 1, 3, 7 days). The final pooled and local configurations also differ in features, settings and strategy. On validation, the pooled versions had lower mean MAE for 10 of 10 model types when both versions used the same CNA-lag inputs and recursive forecasting.
4. **Richer features help pooled models.** Using all six feature groups lowered validation MAE by about 0.13–0.16 compared with lags alone. Rolling statistics and recent lags carry most of the signal. A one-feature-at-a-time screening kept 20 of 81 features, which matched the full set at 1 day but not at 7 days, so the final models keep the full set.
5. **Observed rankings vary little by type of home.** Chronos ranked first in 48 of 76 group-by-task cells. Where it did not, pooled linear or boosting models ranked first, usually by a small margin. In 35 cells the top two were within 1% of each other (near ties). By the **CMS staffing rating**, Chronos's advantage comes from homes rated 4–5 stars (1-day MAE 6.71 vs 6.95 for the runner-up). In homes rated 1–2 or 3 stars, pooled HGB, OLS, Ridge, XGBoost ranked first (depending on the task), and Chronos was within 1-day MAE 0.02 of them. In rural (non-metro) homes, pooled gradient boosting / XGBoost ranked first for every task, but there are only 35 such homes and the margins are small (as little as 0.006), so this is not enough to recommend a separate model for them. When a home can only use its own data, ETS was the best local model in 67 of 76 cells.
6. **Prediction intervals were close to nominal for every model:** 90% coverage ranged from 88.0% to 89.6%.

## Main results (2026)

Scored pairs per horizon: 56,448 (Jan–Mar) and 57,267 (Apr–Jun). Every model is scored on the same pairs.

### Best model in each family (Apr–Jun MAE)

| Family | Best at 1 day | MAE | Best at 7 days | MAE |
| --- | --- | --- | --- | --- |
| Baseline | Moving average (7 days) | 6.89 | Moving average (7 days) | 7.73 |
| Statistical | ETS | 6.30 | ETS | 7.11 |
| Linear | OLS, pooled | 6.13 | OLS, pooled | 6.94 |
| Tree/ensemble | RF, pooled | 6.17 | RF, pooled | 6.97 |
| Neural network | MLP, pooled | 6.21 | GRU, pooled | 7.06 |
| Foundation model | Chronos-Bolt (zero-shot) | 5.99 | Chronos-Bolt (zero-shot) | 6.87 |

### All 40 models, ranked by Apr–Jun 1-day MAE

Bold marks the lowest value in each column.

| # | Model | Family | Apr–Jun 1 day | Apr–Jun 3 days | Apr–Jun 7 days | Jan–Mar 1 day | Jan–Mar 7 days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Chronos-Bolt (zero-shot) | Foundation model | **5.99** | **6.50** | **6.87** | **5.87** | 6.68 |
| 2 | OLS, pooled | Linear | 6.13 | 6.63 | 6.94 | 5.94 | 6.70 |
| 3 | Ridge, pooled | Linear | 6.13 | 6.63 | 6.95 | 5.94 | 6.71 |
| 4 | ElasticNet, pooled | Linear | 6.15 | 6.65 | 6.96 | 5.96 | 6.72 |
| 5 | RF, pooled | Tree/ensemble | 6.17 | 6.68 | 6.97 | 5.91 | 6.70 |
| 6 | Lasso, pooled | Linear | 6.17 | 6.66 | 6.97 | 5.99 | 6.73 |
| 7 | ExtraTrees, pooled | Tree/ensemble | 6.17 | 6.68 | 6.98 | 5.90 | 6.70 |
| 8 | Bagging, pooled | Tree/ensemble | 6.18 | 6.70 | 7.00 | 5.93 | 6.74 |
| 9 | HGB, pooled | Tree/ensemble | 6.19 | 6.69 | 7.02 | 5.90 | 6.70 |
| 10 | XGBoost, pooled | Tree/ensemble | 6.19 | 6.68 | 7.00 | 5.89 | **6.68** |
| 11 | Ridge, pooled, per-home scaling | Linear | 6.21 | 6.80 | 7.21 | 5.96 | 6.84 |
| 12 | MLP, pooled | Neural network | 6.21 | 6.79 | 7.09 | 6.04 | 6.91 |
| 13 | GRU, pooled | Neural network | 6.24 | 6.78 | 7.06 | 6.04 | 6.88 |
| 14 | CNN, pooled | Neural network | 6.24 | 6.85 | 7.14 | 6.05 | 6.90 |
| 15 | LSTM, pooled | Neural network | 6.27 | 6.82 | 7.09 | 6.03 | 6.87 |
| 16 | Transformer, pooled | Neural network | 6.28 | 6.84 | 7.10 | 6.05 | 6.89 |
| 17 | ETS | Statistical | 6.30 | 6.81 | 7.11 | 6.07 | 6.92 |
| 18 | XGBoost, pooled, per-home scaling | Tree/ensemble | 6.32 | 6.95 | 7.38 | 5.90 | 6.74 |
| 19 | RF, pooled, per-home scaling | Tree/ensemble | 6.40 | 6.96 | 7.35 | 5.97 | 6.81 |
| 20 | ElasticNet, local | Linear | 6.45 | 7.06 | 7.37 | 6.13 | 6.90 |
| 21 | Lasso, local | Linear | 6.45 | 7.06 | 7.37 | 6.13 | 6.89 |
| 22 | Ridge, local | Linear | 6.45 | 7.06 | 7.37 | 6.14 | 6.90 |
| 23 | OLS, local | Linear | 6.46 | 7.06 | 7.37 | 6.15 | 6.92 |
| 24 | MLP, local | Neural network | 6.54 | 7.13 | 7.42 | 6.24 | 7.09 |
| 25 | ARIMA | Statistical | 6.59 | 7.23 | 7.51 | 6.26 | 7.04 |
| 26 | SARIMA | Statistical | 6.62 | 7.38 | 7.77 | 6.25 | 7.14 |
| 27 | CART, pooled | Tree/ensemble | 6.66 | 7.18 | 7.46 | 6.40 | 7.21 |
| 28 | CNN, local | Neural network | 6.67 | 7.33 | 7.63 | 6.33 | 7.22 |
| 29 | Transformer, local | Neural network | 6.87 | 7.44 | 7.65 | 6.33 | 7.12 |
| 30 | Moving average (7 days) | Baseline | 6.89 | 7.27 | 7.73 | 6.67 | 7.50 |
| 31 | GRU, local | Neural network | 6.98 | 7.67 | 7.85 | 6.41 | 7.22 |
| 32 | RF, local | Tree/ensemble | 7.06 | 7.57 | 7.76 | 6.48 | 7.13 |
| 33 | ExtraTrees, local | Tree/ensemble | 7.07 | 7.53 | 7.70 | 6.43 | 7.02 |
| 34 | LSTM, local | Neural network | 7.14 | 7.78 | 7.93 | 6.53 | 7.28 |
| 35 | Bagging, local | Tree/ensemble | 7.15 | 7.60 | 7.75 | 6.51 | 7.07 |
| 36 | HGB, local | Tree/ensemble | 7.33 | 7.88 | 8.09 | 6.72 | 7.50 |
| 37 | XGBoost, local | Tree/ensemble | 7.36 | 7.89 | 8.09 | 6.71 | 7.50 |
| 38 | CART, local | Tree/ensemble | 7.71 | 8.22 | 8.21 | 7.03 | 7.54 |
| 39 | Persistence | Baseline | 7.75 | 9.68 | 8.47 | 7.53 | 8.30 |
| 40 | Seasonal naive | Baseline | 8.47 | 8.47 | 8.47 | 8.30 | 8.30 |

![Ranking](../visualizations/figures/v3_01_rank_all_models.png)

The table ranks models by MAE over all home-days. The figure ranks them by their average rank across homes, which gives each home equal weight. The two orders differ in the top group. Among trained models, pooled linear models have the lowest MAE over all home-days and a lower RMSE (fewer large misses), while pooled tree ensembles have a better average rank, i.e. they do better in more of the individual homes.

The Friedman test rejects "all models equal" (p < 0.001 at every horizon). By the Nemenyi critical difference, these models are not significantly different from the best:
- **1 day ahead:** Chronos-Bolt (zero-shot); XGBoost, pooled; XGBoost, pooled, per-home scaling; RF, pooled; HGB, pooled; ExtraTrees, pooled; RF, pooled, per-home scaling; Bagging, pooled; Ridge, pooled, per-home scaling.
- **7 days ahead:** Chronos-Bolt (zero-shot); XGBoost, pooled; RF, pooled; Ridge, pooled, per-home scaling; ExtraTrees, pooled; HGB, pooled; RF, pooled, per-home scaling; XGBoost, pooled, per-home scaling; Bagging, pooled; OLS, pooled; Ridge, pooled; ElasticNet, pooled.

### Relative and bias metrics (Apr–Jun, 1 day ahead, top 12)

| Model | MAE | RMSE | Bias (ME) | MAPE % | sMAPE % | MASE |
| --- | --- | --- | --- | --- | --- | --- |
| Chronos-Bolt (zero-shot) | 5.99 | 9.10 | -0.40 | 4.2 | 4.5 | 0.72 |
| OLS, pooled | 6.13 | 9.87 | -0.12 | 4.3 | 4.6 | 0.73 |
| Ridge, pooled | 6.13 | 9.87 | -0.12 | 4.3 | 4.6 | 0.73 |
| ElasticNet, pooled | 6.15 | 9.92 | -0.13 | 4.3 | 4.6 | 0.74 |
| RF, pooled | 6.17 | 11.70 | -0.24 | 4.3 | 4.6 | 0.73 |
| Lasso, pooled | 6.17 | 9.98 | -0.14 | 4.3 | 4.6 | 0.74 |
| ExtraTrees, pooled | 6.17 | 11.69 | -0.22 | 4.3 | 4.6 | 0.73 |
| Bagging, pooled | 6.18 | 11.68 | -0.22 | 4.3 | 4.6 | 0.73 |
| HGB, pooled | 6.19 | 11.77 | -0.18 | 4.3 | 4.5 | 0.74 |
| XGBoost, pooled | 6.19 | 11.75 | -0.19 | 4.3 | 4.5 | 0.74 |
| Ridge, pooled, per-home scaling | 6.21 | 10.29 | +0.02 | 4.4 | 4.6 | 0.74 |
| MLP, pooled | 6.21 | 9.99 | -0.30 | 4.4 | 4.6 | 0.74 |

### Context check: Chronos with a shorter input

Chronos reads all available history, while the pooled linear and tree models see at most the last 28 days and the local linear and tree models and the neural networks the last 14 days (ARIMA, SARIMA and ETS run over the full series). To see whether its lead comes from the model or from the longer input, we reran it with only the last 28 or 14 days. This is a check for interpretation, not a new candidate: nothing was chosen from it. For 2026, MAE is on the same pairs as above. For validation, it is on all pairs with a valid actual (a different set from the one used elsewhere in this report), so the validation rows only compare Chronos inputs with each other. "Best trained model" is the lowest MAE among the 39 models in lock v3 at each horizon (it can be a different model at each horizon).

| Period | Model, input | 1 day | 3 days | 7 days |
| --- | --- | --- | --- | --- |
| Oct–Dec 2025 (validation) | Chronos-Bolt, all history | 6.07 | 6.50 | 6.81 |
| Oct–Dec 2025 (validation) | Chronos-Bolt, last 28 days | 6.61 | 7.21 | 7.16 |
| Oct–Dec 2025 (validation) | Chronos-Bolt, last 14 days | 6.95 | 7.68 | 7.24 |
| Jan–Mar 2026 | Chronos-Bolt, all history | 5.87 | 6.35 | 6.68 |
| Jan–Mar 2026 | Chronos-Bolt, last 28 days | 6.45 | 7.09 | 7.07 |
| Jan–Mar 2026 | Chronos-Bolt, last 14 days | 6.77 | 7.55 | 7.22 |
| Jan–Mar 2026 | Best trained model (XGBoost, pooled) | 5.89 | 6.39 | 6.68 |
| Apr–Jun 2026 | Chronos-Bolt, all history | 5.99 | 6.50 | 6.87 |
| Apr–Jun 2026 | Chronos-Bolt, last 28 days | 6.62 | 7.30 | 7.27 |
| Apr–Jun 2026 | Chronos-Bolt, last 14 days | 6.99 | 7.87 | 7.42 |
| Apr–Jun 2026 | Best trained model (OLS, pooled) | 6.13 | 6.63 | 6.94 |

### Local and pooled configurations selected on validation (Apr–Jun MAE)

| Model | Local 1d | Pooled 1d | Local − pooled 1d | Local 7d | Pooled 7d | Local − pooled 7d |
| --- | --- | --- | --- | --- | --- | --- |
| OLS | 6.46 | 6.13 | +0.33 | 7.37 | 6.94 | +0.43 |
| Ridge | 6.45 | 6.13 | +0.32 | 7.37 | 6.95 | +0.43 |
| Lasso | 6.45 | 6.17 | +0.28 | 7.37 | 6.97 | +0.40 |
| ElasticNet | 6.45 | 6.15 | +0.30 | 7.37 | 6.96 | +0.41 |
| CART | 7.71 | 6.66 | +1.05 | 8.21 | 7.46 | +0.75 |
| Bagging | 7.15 | 6.18 | +0.97 | 7.75 | 7.00 | +0.75 |
| RF | 7.06 | 6.17 | +0.89 | 7.76 | 6.97 | +0.79 |
| ExtraTrees | 7.07 | 6.17 | +0.90 | 7.70 | 6.98 | +0.72 |
| HGB | 7.33 | 6.19 | +1.14 | 8.09 | 7.02 | +1.07 |
| XGBoost | 7.36 | 6.19 | +1.17 | 8.09 | 7.00 | +1.09 |
| MLP | 6.54 | 6.21 | +0.33 | 7.42 | 7.09 | +0.33 |
| LSTM | 7.14 | 6.27 | +0.87 | 7.93 | 7.09 | +0.84 |
| GRU | 6.98 | 6.24 | +0.74 | 7.85 | 7.06 | +0.78 |
| CNN | 6.67 | 6.24 | +0.43 | 7.63 | 7.14 | +0.49 |
| Transformer | 6.87 | 6.28 | +0.59 | 7.65 | 7.10 | +0.55 |

Each row compares the final local and pooled configurations of one model type. They differ in more than the training data: the local linear and tree models use CNA lags and recursive forecasts, while the pooled ones use all feature groups and (mostly) direct forecasts, each with its own tuned settings; the neural networks differ in training data, scaling and batch size. So the table shows which configuration works better in practice, not how much pooling alone helps. Across 1, 3 and 7 days, the pooled configuration had lower MAE in 45 of 45 pairs in Apr–Jun and 45 of 45 in Jan–Mar.

On validation, the pooled versions had lower mean MAE for 10 of 10 model types when both versions used the same CNA-lag inputs and recursive forecasting (tuning table below). Scaling and tuned settings still differed between the two versions, so this is closer to, but not exactly, the effect of pooling alone.

## Observed rankings by type of home and task (Apr–Jun 2026)

Each cell gives the model that ranked first and its margin over the second; "near tie" marks margins under 1% of the best value. These are observed rankings in one quarter, not tested recommendations: small groups and near ties should not drive a model choice. Homes are counted separately for point forecasts and intervals (statewide 675 / 671), because a home needs at least 60 Jan–Mar errors to get an interval. MAE and the 90% Winkler interval score are in minutes. Quality tiers follow Dr. Li's split (low 1–2, medium 3, high 4–5 stars) and are shown for both the CMS **staffing** rating and the **overall** rating (Provider Info, Sep 2025). The staffing-rating grouping was added on Dec 12 after the 2026 results; it only regroups the same forecasts and changes no model. Urban/rural uses the USDA 2023 rural–urban codes of the home's county; for example, the 113 homes in the Tampa Bay area (Hillsborough, Pinellas, Pasco, Hernando) are all in the metro group.

| Grouping | Group | Homes (point / interval) | 1-day MAE | 7-day MAE | 1-day interval | 7-day interval |
| --- | --- | --- | --- | --- | --- | --- |
| Size | <=100 beds | 165 / 163 | Chronos-Bolt (zero-shot) (+0.17) | Chronos-Bolt (zero-shot) (+0.02, near tie) | Chronos-Bolt (zero-shot) (+1.60) | Ridge, pooled (+0.04, near tie) |
| Size | 101-120 beds | 323 / 321 | Chronos-Bolt (zero-shot) (+0.02, near tie) | Chronos-Bolt (zero-shot) (+0.00, near tie) | HGB, pooled (+0.03, near tie) | OLS, pooled (+0.00, near tie) |
| Size | >120 beds | 187 / 187 | Chronos-Bolt (zero-shot) (+0.20) | Chronos-Bolt (zero-shot) (+0.22) | Chronos-Bolt (zero-shot) (+1.74) | Chronos-Bolt (zero-shot) (+1.34) |
| Ownership | For profit | 535 / 531 | Chronos-Bolt (zero-shot) (+0.08) | Chronos-Bolt (zero-shot) (+0.01, near tie) | Chronos-Bolt (zero-shot) (+0.37) | Ridge, pooled (+0.00, near tie) |
| Ownership | Non profit | 123 / 123 | Chronos-Bolt (zero-shot) (+0.19) | Chronos-Bolt (zero-shot) (+0.18) | Chronos-Bolt (zero-shot) (+1.02) | Chronos-Bolt (zero-shot) (+1.37) |
| Ownership | Government | 17 / 17 | Chronos-Bolt (zero-shot) (+1.00) | Chronos-Bolt (zero-shot) (+0.54) | Chronos-Bolt (zero-shot) (+6.33) | Chronos-Bolt (zero-shot) (+3.14) |
| Overall rating | Low (1-2 stars) | 234 / 232 | Chronos-Bolt (zero-shot) (+0.10) | Chronos-Bolt (zero-shot) (+0.06, near tie) | Chronos-Bolt (zero-shot) (+0.56) | Chronos-Bolt (zero-shot) (+0.70) |
| Overall rating | Medium (3 stars) | 149 / 149 | Chronos-Bolt (zero-shot) (+0.03, near tie) | Chronos-Bolt (zero-shot) (+0.01, near tie) | OLS, pooled (+0.01, near tie) | Ridge, pooled (+0.02, near tie) |
| Overall rating | High (4-5 stars) | 286 / 284 | Chronos-Bolt (zero-shot) (+0.21) | Chronos-Bolt (zero-shot) (+0.14) | Chronos-Bolt (zero-shot) (+2.06) | Chronos-Bolt (zero-shot) (+1.26) |
| Overall rating | No rating | 6 / 6 | OLS, pooled (+0.03, near tie) | XGBoost, pooled (+0.01, near tie) | Ridge, pooled (+0.00, near tie) | XGBoost, pooled (+0.01, near tie) |
| Staffing rating | Low (1-2 stars) | 132 / 132 | XGBoost, pooled (+0.01, near tie) | OLS, pooled (+0.00, near tie) | XGBoost, pooled (+0.01, near tie) | OLS, pooled (+0.08, near tie) |
| Staffing rating | Medium (3 stars) | 234 / 232 | HGB, pooled (+0.00, near tie) | XGBoost, pooled (+0.00, near tie) | HGB, pooled (+0.01, near tie) | Ridge, pooled (+0.02, near tie) |
| Staffing rating | High (4-5 stars) | 303 / 301 | Chronos-Bolt (zero-shot) (+0.24) | Chronos-Bolt (zero-shot) (+0.19) | Chronos-Bolt (zero-shot) (+2.56) | Chronos-Bolt (zero-shot) (+1.09) |
| Staffing rating | No rating | 6 / 6 | OLS, pooled (+0.03, near tie) | XGBoost, pooled (+0.01, near tie) | Ridge, pooled (+0.00, near tie) | XGBoost, pooled (+0.01, near tie) |
| Region | North | 219 / 217 | Chronos-Bolt (zero-shot) (+0.08) | OLS, pooled (+0.01, near tie) | Chronos-Bolt (zero-shot) (+1.03) | Ridge, pooled (+0.01, near tie) |
| Region | Central | 221 / 220 | Chronos-Bolt (zero-shot) (+0.13) | Chronos-Bolt (zero-shot) (+0.10) | Chronos-Bolt (zero-shot) (+0.76) | Chronos-Bolt (zero-shot) (+0.93) |
| Region | South | 235 / 234 | Chronos-Bolt (zero-shot) (+0.18) | Chronos-Bolt (zero-shot) (+0.14) | Chronos-Bolt (zero-shot) (+0.94) | Chronos-Bolt (zero-shot) (+1.01) |
| Urban/rural | Metro | 640 / 636 | Chronos-Bolt (zero-shot) (+0.14) | Chronos-Bolt (zero-shot) (+0.08) | Chronos-Bolt (zero-shot) (+1.08) | Chronos-Bolt (zero-shot) (+0.68) |
| Urban/rural | Non-metro | 35 / 35 | HGB, pooled (+0.01, near tie) | HGB, pooled (+0.01, near tie) | XGBoost, pooled (+0.20, near tie) | HGB, pooled (+0.06, near tie) |

## Prediction intervals (Apr–Jun 2026, 90%)

Six best models by Winkler score at each horizon:

| Horizon | Model | Coverage % | Width | Width / mean % | Winkler |
| --- | --- | --- | --- | --- | --- |
| 1 day | Chronos-Bolt (zero-shot) | 89.4 | 25.30 | 18.2 | 34.85 |
| 1 day | Ridge, pooled | 89.5 | 25.47 | 18.3 | 35.88 |
| 1 day | OLS, pooled | 89.6 | 25.46 | 18.3 | 35.89 |
| 1 day | ElasticNet, pooled | 89.5 | 25.54 | 18.4 | 35.98 |
| 1 day | Lasso, pooled | 89.6 | 25.71 | 18.5 | 36.10 |
| 1 day | MLP, pooled | 89.6 | 25.95 | 18.7 | 36.39 |
| 7 days | Chronos-Bolt (zero-shot) | 89.2 | 28.50 | 20.5 | 42.19 |
| 7 days | Ridge, pooled | 89.4 | 28.69 | 20.6 | 42.84 |
| 7 days | OLS, pooled | 89.4 | 28.72 | 20.7 | 42.86 |
| 7 days | ElasticNet, pooled | 89.2 | 28.71 | 20.6 | 42.95 |
| 7 days | Lasso, pooled | 89.2 | 28.76 | 20.7 | 43.03 |
| 7 days | ETS | 89.2 | 29.57 | 21.3 | 43.11 |

Across all 40 models, coverage ranged from 88.0% to 89.6% for the 90% interval, and from 92.9% to 94.4% for the 95% interval.

## Validation steps (Oct–Dec 2025)

### Tuning and multi-step strategy (CNA lags only; mean MAE over 1, 3, 7 days)

| Model | Local MAE | Pooled MAE | Local strategy | Pooled strategy |
| --- | --- | --- | --- | --- |
| OLS | 6.85 | 6.69 | recursive | direct |
| Ridge | 6.84 | 6.69 | recursive | direct |
| Lasso | 6.82 | 6.68 | recursive | direct |
| ElasticNet | 6.83 | 6.69 | recursive | direct |
| CART | 7.73 | 7.01 | recursive | recursive |
| Bagging | 7.23 | 6.64 | recursive | direct |
| RF | 7.19 | 6.62 | recursive | direct |
| ExtraTrees | 7.14 | 6.62 | recursive | direct |
| HGB | 7.48 | 6.63 | recursive | direct |
| XGBoost | 7.51 | 6.63 | recursive | direct |

### Features (pooled models; one group added at a time, then all)

| Feature set | Pooled Ridge | Pooled RF and XGBoost (mean) |
| --- | --- | --- |
| F0 lags | 6.67 | 6.61 |
| F0 + rolling stats | 6.63 | 6.59 |
| F0 + calendar | 6.63 | 6.54 |
| F0 + frequency | 6.58 | 6.55 |
| F0 + residents/RN/LPN | 6.63 | 6.59 |
| F0 + home characteristics | 6.66 | 6.59 |
| All sets | 6.51 | 6.48 |

Kept for the final pooled models: linear — **All sets**; trees — **All sets**.

**Statistical screening of the feature pool.** We used a pooled XGBoost (1 day ahead), fitted on Jan–Jun 2025 and scored on Jul–Sep 2025, so validation was not used. Each feature block was shuffled in turn, and we measured how much the scaled MAE increased:

| Feature block shuffled | Increase in (scaled) MAE |
| --- | --- |
| roll | +0.3116 |
| lags | +0.1987 |
| cal | +0.0074 |
| freq | +0.0070 |
| ops | +0.0025 |
| static | -0.0001 |

**Screening one feature at a time.** On the same split, every feature in the pool was ranked by (a) its Spearman correlation with the next-day target and (b) its permutation importance. Going down the importance ranking, a feature was dropped if its |Spearman| with an already kept feature was above 0.95 (redundant). We then kept the smallest top-k set whose hold-out error was within 0.5% of using all features. The full list, with a plain meaning for each feature, is in `visualizations/v3/validation/feature_screening.csv`.

| Feature group | In pool | After redundancy filter | Selected |
| --- | --- | --- | --- |
| CNA lags | 14 | 14 | 10 |
| Rolling statistics | 7 | 5 | 3 |
| Calendar | 6 | 6 | 1 |
| Frequency | 4 | 4 | 3 |
| Residents, RN, LPN | 42 | 29 | 3 |
| Home characteristics | 8 | 8 | 0 |
| **Total** | 81 | 66 | 20 |

Top 10 features by permutation importance:

| Rank | Feature | Group | Meaning | Spearman with target | Permutation importance |
| --- | --- | --- | --- | --- | --- |
| 1 | roll_mean7 | Rolling statistics | average of the last 7 days | +0.83 | 0.1877 |
| 2 | cna_lag0 | CNA lags | CNA minutes per resident-day on the forecast day | +0.79 | 0.1066 |
| 3 | roll_mean14 | Rolling statistics | average of the last 14 days | +0.83 | 0.0179 |
| 4 | cna_lag13 | CNA lags | CNA minutes per resident-day 13 days before the forecast day | +0.77 | 0.0173 |
| 5 | roll_mean28 | Rolling statistics | average of the last 28 days | +0.82 | 0.0069 |
| 6 | cna_lag1 | CNA lags | CNA minutes per resident-day 1 day before the forecast day | +0.73 | 0.0069 |
| 7 | dow_sin | Calendar | day of week of the target day (sine) | +0.12 | 0.0056 |
| 8 | freq7_cos | Frequency | strength/phase of the 7-day cycle in the last 28 days (cosine part) | +0.14 | 0.0040 |
| 9 | cna_lag6 | CNA lags | CNA minutes per resident-day 6 days before the forecast day | +0.77 | 0.0016 |
| 10 | cna_lag2 | CNA lags | CNA minutes per resident-day 2 days before the forecast day | +0.70 | 0.0012 |

Validation check (Oct–Dec 2025 MAE, same settings as the final pooled models):

| Model, features | 1 day | 3 days | 7 days | Mean |
| --- | --- | --- | --- | --- |
| XGBoost pooled, All 81 features | 6.08 | 6.52 | 6.82 | 6.47 |
| XGBoost pooled, Screened subset (20) | 6.09 | 6.53 | 6.95 | 6.52 |
| Ridge pooled, All 81 features | 6.14 | 6.56 | 6.83 | 6.51 |
| Ridge pooled, Screened subset (20) | 6.17 | 6.61 | 7.02 | 6.60 |

The screened set of 20 features matches the full set at 1 day but is worse at 7 days, because the screening was done for 1-day forecasts. The final (locked) pooled models therefore keep all 81 features; the screening step stays in the pipeline as a way to obtain a smaller, easier-to-explain model for 1-day use.

## AI component and what is still open

- **Feature pool.** The candidate pool of 81 features was drafted with the help of a generative-AI assistant, reviewed by us, and then screened statistically, one block and one feature at a time (above). This is the "generative AI informs the features, statistics select them" step Dr. Li suggested. It shows AI-assisted feature proposal inside the pipeline; we have not shown that AI-proposed features are better than a set chosen by an expert. A fully automated version, in which an LLM API proposes features from a data description, can be added if we decide to.
- **Pretrained foundation model.** Chronos-Bolt (small; Amazon; Hugging Face revision 772f3d25d3) was added after lock v3 as a zero-shot model. It has no training or tuning on our data, so no validation choice was involved. Its point forecast is the median of its quantile forecast, and its intervals use the same conformal rule as every other model.
- **Early warning of low-staffing periods** is still not evaluated.
