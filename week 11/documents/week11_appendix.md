# Week 11 facility appendix

This appendix covers all 15 facilities in the Week 11 experiment. Use the facility list to move between sections within this document. Figures are embedded, and there are no links to other project files.

## Choose a facility

- **Small:** [105149](#facility-105149), [105875](#facility-105875), [105886](#facility-105886), [106055](#facility-106055), [106113](#facility-106113)
- **Medium:** [105250](#facility-105250), [105379](#facility-105379), [105578](#facility-105578), [105634](#facility-105634), [105937](#facility-105937)
- **Large:** [105454](#facility-105454), [105631](#facility-105631), [105666](#facility-105666), [105855](#facility-105855), [106093](#facility-106093)


## Facility 105149

**NORTH HEALTHCARE AND REHABILITATION CENTER (small)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 13.52 | 7.02 | 8.99 |
| ARX | Expanded | 13.52 | 7.02 | 8.99 |
| MLP | CNA-only | 18.19 | 6.12 | 9.30 |
| MLP | Expanded | 18.19 | 6.12 | 9.30 |
| RF | CNA-only | 9.00 | 6.35 | 10.28 |
| RF | Expanded | 9.00 | 6.35 | 10.28 |
| SARIMAX | CNA-only | 11.93 | 7.50 | 9.82 |
| SARIMAX | Expanded | 11.93 | 7.50 | 9.82 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 8.993 | 7.813 | 0 |
| ARX | CNA-only | 2 | 9.634 | 8.432 | 0 |
| ARX | CNA-only | 3 | 9.749 | 8.612 | 0 |
| ARX | Expanded | 1 | 8.993 | 7.813 | 0 |
| ARX | Expanded | 2 | 9.634 | 8.432 | 0 |
| ARX | Expanded | 3 | 9.749 | 8.612 | 0 |
| MLP | CNA-only | 1 | 9.302 | 8.143 | 0 |
| MLP | CNA-only | 2 | 9.252 | 8.091 | 0 |
| MLP | CNA-only | 3 | 9.247 | 8.086 | 0 |
| MLP | Expanded | 1 | 9.302 | 8.143 | 0 |
| MLP | Expanded | 2 | 9.252 | 8.091 | 0 |
| MLP | Expanded | 3 | 9.247 | 8.086 | 0 |
| Persistence | Baseline | 1 | 10.987 | 9.339 | 0 |
| Persistence | Baseline | 2 | 11.411 | 9.604 | 0 |
| Persistence | Baseline | 3 | 11.941 | 10.201 | 0 |
| RF | CNA-only | 1 | 10.280 | 9.074 | 0 |
| RF | CNA-only | 2 | 10.661 | 9.437 | 0 |
| RF | CNA-only | 3 | 10.838 | 9.574 | 0 |
| RF | Expanded | 1 | 10.280 | 9.074 | 0 |
| RF | Expanded | 2 | 10.661 | 9.437 | 0 |
| RF | Expanded | 3 | 10.838 | 9.574 | 0 |
| Rolling mean 7 | Baseline | 1 | 8.790 | 7.532 | 0 |
| Rolling mean 7 | Baseline | 2 | 9.171 | 7.858 | 0 |
| Rolling mean 7 | Baseline | 3 | 9.421 | 8.084 | 0 |
| SARIMAX | CNA-only | 1 | 9.820 | 8.450 | 0 |
| SARIMAX | CNA-only | 2 | 10.535 | 9.108 | 0 |
| SARIMAX | CNA-only | 3 | 11.156 | 9.771 | 0 |
| SARIMAX | Expanded | 1 | 9.820 | 8.450 | 0 |
| SARIMAX | Expanded | 2 | 10.535 | 9.108 | 0 |
| SARIMAX | Expanded | 3 | 11.156 | 9.771 | 0 |
| Seasonal naive | Baseline | 1 | 11.985 | 10.213 | 0 |
| Seasonal naive | Baseline | 2 | 11.985 | 10.213 | 0 |
| Seasonal naive | Baseline | 3 | 11.985 | 10.213 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | cna_summaries | 5 | 5 | 7.024 | 0 | {"alpha": 100.0} |
| ARX | Expanded | 1 | cna_summaries | 5 | 5 | 7.024 | 0 | {"alpha": 100.0} |
| MLP | CNA-only | 1 | lags_only | 1 | 1 | 6.121 | 10 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | lags_only | 1 | 1 | 6.121 | 10 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| RF | CNA-only | 1 | cna_summaries | 5 | 5 | 6.349 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 1 | cna_summaries | 5 | 5 | 6.349 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| SARIMAX | CNA-only | 1 | cna_summaries | 5 | 5 | 7.502 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 1 | cna_summaries | 5 | 5 | 7.502 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**ARX, Expanded:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, CNA-only:** cna_lag1.

**MLP, Expanded:** cna_lag1.

**RF, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**RF, Expanded:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**SARIMAX, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**SARIMAX, Expanded:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

</details>

![105149: statistical approaches](../visualizations/figures/appendix/105149_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105149: nonlinear approaches](../visualizations/figures/appendix/105149_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105875

**COLONIAL SKILLED NURSING FACILITY LLC (small)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 13.35 | 16.25 | 14.44 |
| ARX | Expanded | 13.35 | 16.25 | 14.44 |
| MLP | CNA-only | 11.41 | 16.15 | 14.08 |
| MLP | Expanded | 11.41 | 16.15 | 14.08 |
| RF | CNA-only | 11.80 | 16.51 | 14.07 |
| RF | Expanded | 11.80 | 16.51 | 14.07 |
| SARIMAX | CNA-only | 13.18 | 16.32 | 14.29 |
| SARIMAX | Expanded | 13.18 | 16.32 | 14.29 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 14.439 | 14.908 | 0 |
| ARX | CNA-only | 2 | 14.520 | 14.854 | 0 |
| ARX | CNA-only | 3 | 14.813 | 15.003 | 0 |
| ARX | Expanded | 1 | 14.439 | 14.908 | 0 |
| ARX | Expanded | 2 | 14.520 | 14.854 | 0 |
| ARX | Expanded | 3 | 14.813 | 15.003 | 0 |
| MLP | CNA-only | 1 | 14.077 | 14.564 | 0 |
| MLP | CNA-only | 2 | 14.159 | 14.576 | 0 |
| MLP | CNA-only | 3 | 13.685 | 14.114 | 0 |
| MLP | Expanded | 1 | 14.077 | 14.564 | 0 |
| MLP | Expanded | 2 | 14.159 | 14.576 | 0 |
| MLP | Expanded | 3 | 13.685 | 14.114 | 0 |
| Persistence | Baseline | 1 | 21.446 | 22.079 | 0 |
| Persistence | Baseline | 2 | 24.121 | 25.948 | 0 |
| Persistence | Baseline | 3 | 20.459 | 21.746 | 0 |
| RF | CNA-only | 1 | 14.070 | 14.324 | 0 |
| RF | CNA-only | 2 | 14.249 | 14.556 | 0 |
| RF | CNA-only | 3 | 14.282 | 14.341 | 0 |
| RF | Expanded | 1 | 14.070 | 14.324 | 0 |
| RF | Expanded | 2 | 14.249 | 14.556 | 0 |
| RF | Expanded | 3 | 14.282 | 14.341 | 0 |
| Rolling mean 7 | Baseline | 1 | 15.542 | 17.059 | 0 |
| Rolling mean 7 | Baseline | 2 | 15.287 | 16.876 | 0 |
| Rolling mean 7 | Baseline | 3 | 14.680 | 16.167 | 0 |
| SARIMAX | CNA-only | 1 | 14.286 | 14.593 | 0 |
| SARIMAX | CNA-only | 2 | 14.284 | 14.403 | 0 |
| SARIMAX | CNA-only | 3 | 14.526 | 14.503 | 0 |
| SARIMAX | Expanded | 1 | 14.286 | 14.593 | 0 |
| SARIMAX | Expanded | 2 | 14.284 | 14.403 | 0 |
| SARIMAX | Expanded | 3 | 14.526 | 14.503 | 0 |
| Seasonal naive | Baseline | 1 | 22.731 | 24.007 | 0 |
| Seasonal naive | Baseline | 2 | 22.731 | 24.007 | 0 |
| Seasonal naive | Baseline | 3 | 22.731 | 24.007 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 14 | cna_summaries | 18 | 18 | 16.255 | 0 | {"alpha": 10.0} |
| ARX | Expanded | 14 | cna_summaries | 18 | 18 | 16.255 | 0 | {"alpha": 10.0} |
| MLP | CNA-only | 14 | lags_only | 14 | 14 | 16.154 | 90 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 14 | lags_only | 14 | 14 | 16.154 | 90 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| RF | CNA-only | 14 | lags_only | 14 | 14 | 16.513 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 14 | lags_only | 14 | 14 | 16.513 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| SARIMAX | CNA-only | 14 | cna_summaries | 18 | 16 | 16.324 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 14 | cna_summaries | 18 | 16 | 16.324 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**ARX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**MLP, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**SARIMAX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**SARIMAX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

</details>

![105875: statistical approaches](../visualizations/figures/appendix/105875_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105875: nonlinear approaches](../visualizations/figures/appendix/105875_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105886

**SAVANNAH COVE (small)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 12.44 | 13.78 | 16.07 |
| ARX | Expanded | 12.03 | 13.43 | 15.62 |
| MLP | CNA-only | 12.39 | 13.90 | 15.89 |
| MLP | Expanded | 12.39 | 13.90 | 15.89 |
| RF | CNA-only | 11.67 | 13.49 | 15.91 |
| RF | Expanded | 11.67 | 13.49 | 15.91 |
| SARIMAX | CNA-only | 12.46 | 13.68 | 16.41 |
| SARIMAX | Expanded | 12.04 | 13.45 | 15.58 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 16.072 | 11.452 | 0 |
| ARX | CNA-only | 2 | 18.592 | 12.916 | 0 |
| ARX | CNA-only | 3 | 19.195 | 13.307 | 0 |
| ARX | Expanded | 1 | 15.617 | 11.112 | 0 |
| ARX | Expanded | 2 | 17.714 | 12.430 | 0 |
| ARX | Expanded | 3 | 18.940 | 13.264 | 0 |
| MLP | CNA-only | 1 | 15.888 | 11.347 | 0 |
| MLP | CNA-only | 2 | 17.918 | 12.334 | 0 |
| MLP | CNA-only | 3 | 18.407 | 12.573 | 0 |
| MLP | Expanded | 1 | 15.888 | 11.347 | 0 |
| MLP | Expanded | 2 | 17.918 | 12.334 | 0 |
| MLP | Expanded | 3 | 18.407 | 12.573 | 0 |
| Persistence | Baseline | 1 | 17.264 | 12.366 | 0 |
| Persistence | Baseline | 2 | 24.301 | 16.459 | 0 |
| Persistence | Baseline | 3 | 26.282 | 17.537 | 0 |
| RF | CNA-only | 1 | 15.912 | 11.251 | 0 |
| RF | CNA-only | 2 | 18.636 | 12.791 | 0 |
| RF | CNA-only | 3 | 19.813 | 13.588 | 0 |
| RF | Expanded | 1 | 15.912 | 11.251 | 0 |
| RF | Expanded | 2 | 18.636 | 12.791 | 0 |
| RF | Expanded | 3 | 19.813 | 13.588 | 0 |
| Rolling mean 7 | Baseline | 1 | 21.925 | 14.688 | 0 |
| Rolling mean 7 | Baseline | 2 | 23.783 | 15.788 | 0 |
| Rolling mean 7 | Baseline | 3 | 24.854 | 16.401 | 0 |
| SARIMAX | CNA-only | 1 | 16.405 | 11.599 | 0 |
| SARIMAX | CNA-only | 2 | 18.935 | 13.092 | 0 |
| SARIMAX | CNA-only | 3 | 19.666 | 13.544 | 0 |
| SARIMAX | Expanded | 1 | 15.581 | 11.071 | 0 |
| SARIMAX | Expanded | 2 | 17.892 | 12.540 | 0 |
| SARIMAX | Expanded | 3 | 19.077 | 13.356 | 0 |
| Seasonal naive | Baseline | 1 | 29.319 | 19.269 | 0 |
| Seasonal naive | Baseline | 2 | 29.319 | 19.269 | 0 |
| Seasonal naive | Baseline | 3 | 29.319 | 19.269 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | lags_only | 1 | 1 | 13.777 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 1 | ranked4 | 5 | 5 | 13.426 | 0 | {"alpha": 10.0} |
| MLP | CNA-only | 1 | lags_only | 1 | 1 | 13.903 | 120 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | lags_only | 1 | 1 | 13.903 | 120 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| RF | CNA-only | 1 | lags_only | 1 | 1 | 13.494 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| RF | Expanded | 1 | lags_only | 1 | 1 | 13.494 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| SARIMAX | CNA-only | 1 | lags_only | 1 | 1 | 13.683 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |
| SARIMAX | Expanded | 1 | ranked4 | 5 | 5 | 13.455 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1.

**ARX, Expanded:** cna_lag1, cna_mean7, residents_lag1, residents_lag2, residents_mean7.

**MLP, CNA-only:** cna_lag1.

**MLP, Expanded:** cna_lag1.

**RF, CNA-only:** cna_lag1.

**RF, Expanded:** cna_lag1.

**SARIMAX, CNA-only:** cna_lag1.

**SARIMAX, Expanded:** cna_lag1, cna_mean7, residents_lag1, residents_lag2, residents_mean7.

</details>

![105886: statistical approaches](../visualizations/figures/appendix/105886_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105886: nonlinear approaches](../visualizations/figures/appendix/105886_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 106055

**NORTHWEST FLORIDA COMMUNITY HOSPITAL (SNU) (small)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 17.11 | 15.69 | 18.56 |
| ARX | Expanded | 18.09 | 14.89 | 19.02 |
| MLP | CNA-only | 14.13 | 15.35 | 18.12 |
| MLP | Expanded | 13.44 | 14.46 | 17.62 |
| RF | CNA-only | 13.44 | 16.40 | 18.23 |
| RF | Expanded | 12.81 | 15.88 | 17.84 |
| SARIMAX | CNA-only | 15.81 | 16.46 | 19.11 |
| SARIMAX | Expanded | 16.26 | 15.51 | 20.41 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 18.564 | 16.212 | 0 |
| ARX | CNA-only | 2 | 18.898 | 16.603 | 0 |
| ARX | CNA-only | 3 | 18.733 | 16.422 | 0 |
| ARX | Expanded | 1 | 19.019 | 16.294 | 0 |
| ARX | Expanded | 2 | 19.606 | 16.935 | 0 |
| ARX | Expanded | 3 | 19.616 | 16.977 | 0 |
| MLP | CNA-only | 1 | 18.120 | 15.740 | 0 |
| MLP | CNA-only | 2 | 18.599 | 16.262 | 0 |
| MLP | CNA-only | 3 | 18.323 | 15.996 | 0 |
| MLP | Expanded | 1 | 17.618 | 15.136 | 0 |
| MLP | Expanded | 2 | 18.149 | 15.685 | 0 |
| MLP | Expanded | 3 | 18.088 | 15.600 | 0 |
| Persistence | Baseline | 1 | 23.588 | 19.550 | 0 |
| Persistence | Baseline | 2 | 28.485 | 24.161 | 0 |
| Persistence | Baseline | 3 | 27.305 | 23.671 | 0 |
| RF | CNA-only | 1 | 18.226 | 15.709 | 0 |
| RF | CNA-only | 2 | 18.580 | 16.073 | 0 |
| RF | CNA-only | 3 | 18.582 | 16.067 | 0 |
| RF | Expanded | 1 | 17.841 | 15.267 | 0 |
| RF | Expanded | 2 | 18.018 | 15.502 | 0 |
| RF | Expanded | 3 | 18.138 | 15.596 | 0 |
| Rolling mean 7 | Baseline | 1 | 19.845 | 17.142 | 0 |
| Rolling mean 7 | Baseline | 2 | 20.599 | 17.860 | 0 |
| Rolling mean 7 | Baseline | 3 | 20.398 | 17.707 | 0 |
| SARIMAX | CNA-only | 1 | 19.115 | 16.449 | 0 |
| SARIMAX | CNA-only | 2 | 19.436 | 16.822 | 0 |
| SARIMAX | CNA-only | 3 | 19.350 | 16.704 | 0 |
| SARIMAX | Expanded | 1 | 20.409 | 17.251 | 0 |
| SARIMAX | Expanded | 2 | 21.182 | 18.004 | 0 |
| SARIMAX | Expanded | 3 | 21.797 | 18.507 | 0 |
| Seasonal naive | Baseline | 1 | 26.643 | 22.689 | 0 |
| Seasonal naive | Baseline | 2 | 26.643 | 22.689 | 0 |
| Seasonal naive | Baseline | 3 | 26.643 | 22.689 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 14 | lags_only | 14 | 14 | 15.689 | 0 | {"alpha": 100.0} |
| ARX | Expanded | 1 | ranked4 | 5 | 5 | 14.888 | 0 | {"alpha": 100.0} |
| MLP | CNA-only | 14 | lags_only | 14 | 14 | 15.349 | 120 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 14 | ranked4 | 18 | 18 | 14.465 | 95 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| RF | CNA-only | 14 | lags_only | 14 | 14 | 16.402 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| RF | Expanded | 14 | ranked12 | 26 | 26 | 15.881 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| SARIMAX | CNA-only | 7 | lags_only | 7 | 7 | 16.460 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |
| SARIMAX | Expanded | 1 | ranked12 | 13 | 13 | 15.513 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**ARX, Expanded:** cna_lag1, cna_mean14, rn_don_lag7, lpn_admin_lag7, lpn_admin_lag14.

**MLP, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**MLP, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean14, rn_don_lag7, rn_don_lag14, lpn_admin_lag14.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, rn_lag1, rn_lag14, rn_mean7, rn_mean14, rn_std7, rn_don_lag7, rn_don_lag14, lpn_admin_lag3, lpn_admin_lag7, lpn_admin_lag14.

**SARIMAX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**SARIMAX, Expanded:** cna_lag1, cna_mean7, cna_mean14, rn_lag2, rn_lag3, rn_mean7, rn_mean14, rn_don_lag3, rn_don_lag7, rn_don_lag14, lpn_admin_lag3, lpn_admin_lag7, lpn_admin_lag14.

</details>

![106055: statistical approaches](../visualizations/figures/appendix/106055_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![106055: nonlinear approaches](../visualizations/figures/appendix/106055_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 106113

**LEE MEMORIAL HOSPITAL SKILLED NURSING UNIT (small)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 12.50 | 16.35 | 16.87 |
| ARX | Expanded | 12.50 | 16.35 | 16.87 |
| MLP | CNA-only | 12.39 | 16.36 | 17.38 |
| MLP | Expanded | 12.39 | 16.36 | 17.38 |
| RF | CNA-only | 11.28 | 16.50 | 19.18 |
| RF | Expanded | 11.28 | 16.50 | 19.18 |
| SARIMAX | CNA-only | 12.50 | 16.35 | 16.93 |
| SARIMAX | Expanded | 12.50 | 16.35 | 16.93 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 16.869 | 8.183 | 0 |
| ARX | CNA-only | 2 | 19.945 | 9.397 | 0 |
| ARX | CNA-only | 3 | 20.486 | 9.557 | 0 |
| ARX | Expanded | 1 | 16.869 | 8.183 | 0 |
| ARX | Expanded | 2 | 19.945 | 9.397 | 0 |
| ARX | Expanded | 3 | 20.486 | 9.557 | 0 |
| MLP | CNA-only | 1 | 17.381 | 8.376 | 0 |
| MLP | CNA-only | 2 | 20.932 | 9.936 | 0 |
| MLP | CNA-only | 3 | 21.470 | 10.156 | 0 |
| MLP | Expanded | 1 | 17.381 | 8.376 | 0 |
| MLP | Expanded | 2 | 20.932 | 9.936 | 0 |
| MLP | Expanded | 3 | 21.470 | 10.156 | 0 |
| Persistence | Baseline | 1 | 18.434 | 9.332 | 0 |
| Persistence | Baseline | 2 | 29.361 | 14.828 | 0 |
| Persistence | Baseline | 3 | 34.120 | 17.426 | 0 |
| RF | CNA-only | 1 | 19.181 | 8.780 | 0 |
| RF | CNA-only | 2 | 21.931 | 10.410 | 0 |
| RF | CNA-only | 3 | 22.736 | 10.931 | 0 |
| RF | Expanded | 1 | 19.181 | 8.780 | 0 |
| RF | Expanded | 2 | 21.931 | 10.410 | 0 |
| RF | Expanded | 3 | 22.736 | 10.931 | 0 |
| Rolling mean 7 | Baseline | 1 | 27.105 | 13.698 | 0 |
| Rolling mean 7 | Baseline | 2 | 29.435 | 14.850 | 0 |
| Rolling mean 7 | Baseline | 3 | 30.627 | 15.511 | 0 |
| SARIMAX | CNA-only | 1 | 16.928 | 8.218 | 0 |
| SARIMAX | CNA-only | 2 | 20.089 | 9.481 | 0 |
| SARIMAX | CNA-only | 3 | 20.441 | 9.548 | 0 |
| SARIMAX | Expanded | 1 | 16.928 | 8.218 | 0 |
| SARIMAX | Expanded | 2 | 20.089 | 9.481 | 0 |
| SARIMAX | Expanded | 3 | 20.441 | 9.548 | 0 |
| Seasonal naive | Baseline | 1 | 34.180 | 17.790 | 0 |
| Seasonal naive | Baseline | 2 | 34.180 | 17.790 | 0 |
| Seasonal naive | Baseline | 3 | 34.180 | 17.790 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | lags_only | 1 | 1 | 16.350 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 1 | lags_only | 1 | 1 | 16.350 | 0 | {"alpha": 0.1} |
| MLP | CNA-only | 1 | lags_only | 1 | 1 | 16.361 | 120 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | lags_only | 1 | 1 | 16.361 | 120 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| RF | CNA-only | 1 | cna_summaries | 5 | 5 | 16.502 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 1 | cna_summaries | 5 | 5 | 16.502 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| SARIMAX | CNA-only | 1 | lags_only | 1 | 1 | 16.350 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 1 | lags_only | 1 | 1 | 16.350 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1.

**ARX, Expanded:** cna_lag1.

**MLP, CNA-only:** cna_lag1.

**MLP, Expanded:** cna_lag1.

**RF, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**RF, Expanded:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**SARIMAX, CNA-only:** cna_lag1.

**SARIMAX, Expanded:** cna_lag1.

</details>

![106113: statistical approaches](../visualizations/figures/appendix/106113_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![106113: nonlinear approaches](../visualizations/figures/appendix/106113_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105250

**SUNRISE POINT HEALTH AND REHABILITATION CENTER (medium)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 6.70 | 9.32 | 7.39 |
| ARX | Expanded | 6.70 | 9.32 | 7.39 |
| MLP | CNA-only | 6.43 | 10.46 | 7.46 |
| MLP | Expanded | 9.43 | 9.45 | 10.51 |
| RF | CNA-only | 5.92 | 14.64 | 8.26 |
| RF | Expanded | 5.92 | 14.64 | 8.26 |
| SARIMAX | CNA-only | 6.69 | 9.29 | 7.41 |
| SARIMAX | Expanded | 6.69 | 9.29 | 7.41 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 7.388 | 5.308 | 0 |
| ARX | CNA-only | 2 | 8.208 | 5.899 | 0 |
| ARX | CNA-only | 3 | 8.193 | 5.922 | 0 |
| ARX | Expanded | 1 | 7.388 | 5.308 | 0 |
| ARX | Expanded | 2 | 8.208 | 5.899 | 0 |
| ARX | Expanded | 3 | 8.193 | 5.922 | 0 |
| MLP | CNA-only | 1 | 7.459 | 5.348 | 0 |
| MLP | CNA-only | 2 | 8.215 | 5.885 | 0 |
| MLP | CNA-only | 3 | 8.222 | 5.909 | 0 |
| MLP | Expanded | 1 | 10.510 | 7.724 | 0 |
| MLP | Expanded | 2 | 12.950 | 9.486 | 0 |
| MLP | Expanded | 3 | 13.772 | 10.084 | 0 |
| Persistence | Baseline | 1 | 9.577 | 6.821 | 0 |
| Persistence | Baseline | 2 | 10.690 | 7.579 | 0 |
| Persistence | Baseline | 3 | 10.746 | 7.692 | 0 |
| RF | CNA-only | 1 | 8.260 | 5.940 | 0 |
| RF | CNA-only | 2 | 9.393 | 6.727 | 0 |
| RF | CNA-only | 3 | 9.039 | 6.505 | 0 |
| RF | Expanded | 1 | 8.260 | 5.940 | 0 |
| RF | Expanded | 2 | 9.393 | 6.727 | 0 |
| RF | Expanded | 3 | 9.039 | 6.505 | 0 |
| Rolling mean 7 | Baseline | 1 | 8.093 | 5.793 | 0 |
| Rolling mean 7 | Baseline | 2 | 8.591 | 6.142 | 0 |
| Rolling mean 7 | Baseline | 3 | 8.663 | 6.203 | 0 |
| SARIMAX | CNA-only | 1 | 7.412 | 5.317 | 0 |
| SARIMAX | CNA-only | 2 | 8.138 | 5.847 | 0 |
| SARIMAX | CNA-only | 3 | 8.124 | 5.868 | 0 |
| SARIMAX | Expanded | 1 | 7.412 | 5.317 | 0 |
| SARIMAX | Expanded | 2 | 8.138 | 5.847 | 0 |
| SARIMAX | Expanded | 3 | 8.124 | 5.868 | 0 |
| Seasonal naive | Baseline | 1 | 11.126 | 7.919 | 0 |
| Seasonal naive | Baseline | 2 | 11.126 | 7.919 | 0 |
| Seasonal naive | Baseline | 3 | 11.126 | 7.919 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 14 | lags_only | 14 | 14 | 9.320 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 14 | lags_only | 14 | 14 | 9.320 | 0 | {"alpha": 0.1} |
| MLP | CNA-only | 14 | cna_summaries | 18 | 18 | 10.461 | 40 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | ranked4 | 5 | 5 | 9.455 | 10 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| RF | CNA-only | 7 | lags_only | 7 | 7 | 14.639 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| RF | Expanded | 7 | lags_only | 7 | 7 | 14.639 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| SARIMAX | CNA-only | 14 | lags_only | 14 | 14 | 9.288 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |
| SARIMAX | Expanded | 14 | lags_only | 14 | 14 | 9.288 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**ARX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**MLP, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, Expanded:** cna_lag1, cna_mean7, cna_mean14, residents_mean14, rn_admin_mean7.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**SARIMAX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**SARIMAX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

</details>

![105250: statistical approaches](../visualizations/figures/appendix/105250_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105250: nonlinear approaches](../visualizations/figures/appendix/105250_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105379

**KISSIMMEE HEALTH AND REHABILITATION CENTER (medium)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 2.21 | 3.00 | 3.94 |
| ARX | Expanded | 2.21 | 3.00 | 3.94 |
| MLP | CNA-only | 2.44 | 2.86 | 4.05 |
| MLP | Expanded | 2.46 | 2.86 | 4.17 |
| RF | CNA-only | 1.84 | 2.95 | 3.96 |
| RF | Expanded | 1.86 | 2.95 | 4.00 |
| SARIMAX | CNA-only | 2.20 | 3.17 | 3.72 |
| SARIMAX | Expanded | 2.20 | 3.17 | 3.72 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 3.939 | 3.065 | 0 |
| ARX | CNA-only | 2 | 4.260 | 3.309 | 0 |
| ARX | CNA-only | 3 | 4.290 | 3.332 | 0 |
| ARX | Expanded | 1 | 3.939 | 3.065 | 0 |
| ARX | Expanded | 2 | 4.260 | 3.309 | 0 |
| ARX | Expanded | 3 | 4.290 | 3.332 | 0 |
| MLP | CNA-only | 1 | 4.050 | 3.146 | 0 |
| MLP | CNA-only | 2 | 4.054 | 3.146 | 0 |
| MLP | CNA-only | 3 | 4.167 | 3.229 | 0 |
| MLP | Expanded | 1 | 4.173 | 3.216 | 0 |
| MLP | Expanded | 2 | 4.194 | 3.233 | 0 |
| MLP | Expanded | 3 | 4.037 | 3.118 | 0 |
| Persistence | Baseline | 1 | 3.889 | 3.060 | 0 |
| Persistence | Baseline | 2 | 5.250 | 4.121 | 0 |
| Persistence | Baseline | 3 | 5.204 | 4.092 | 0 |
| RF | CNA-only | 1 | 3.963 | 3.075 | 0 |
| RF | CNA-only | 2 | 4.081 | 3.153 | 0 |
| RF | CNA-only | 3 | 4.138 | 3.196 | 0 |
| RF | Expanded | 1 | 3.999 | 3.099 | 0 |
| RF | Expanded | 2 | 4.149 | 3.209 | 0 |
| RF | Expanded | 3 | 4.153 | 3.212 | 0 |
| Rolling mean 7 | Baseline | 1 | 4.059 | 3.187 | 0 |
| Rolling mean 7 | Baseline | 2 | 4.328 | 3.398 | 0 |
| Rolling mean 7 | Baseline | 3 | 4.456 | 3.498 | 0 |
| SARIMAX | CNA-only | 1 | 3.717 | 2.880 | 0 |
| SARIMAX | CNA-only | 2 | 4.154 | 3.211 | 0 |
| SARIMAX | CNA-only | 3 | 4.173 | 3.222 | 0 |
| SARIMAX | Expanded | 1 | 3.717 | 2.880 | 0 |
| SARIMAX | Expanded | 2 | 4.154 | 3.211 | 0 |
| SARIMAX | Expanded | 3 | 4.173 | 3.222 | 0 |
| Seasonal naive | Baseline | 1 | 4.508 | 3.521 | 0 |
| Seasonal naive | Baseline | 2 | 4.508 | 3.521 | 0 |
| Seasonal naive | Baseline | 3 | 4.508 | 3.521 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 14 | cna_summaries | 18 | 18 | 3.001 | 0 | {"alpha": 100.0} |
| ARX | Expanded | 14 | cna_summaries | 18 | 18 | 3.001 | 0 | {"alpha": 100.0} |
| MLP | CNA-only | 1 | cna_summaries | 5 | 5 | 2.859 | 5 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 7 | ranked4 | 11 | 11 | 2.858 | 15 | {"hidden_layer_sizes": [16], "activation": "tanh", "alpha": 0.1, "learning_rate_init": 0.001} |
| RF | CNA-only | 14 | cna_summaries | 18 | 18 | 2.954 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 14 | ranked4 | 18 | 18 | 2.946 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| SARIMAX | CNA-only | 1 | lags_only | 1 | 1 | 3.168 | 0 | {"order": [0, 0, 0], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 1 | lags_only | 1 | 1 | 3.168 | 0 | {"order": [0, 0, 0], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**ARX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_std7, rn_admin_std7, rn_admin_range7, lpn_admin_lag7.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, lpn_lag3, lpn_std7, lpn_admin_mean7, lpn_admin_mean14.

**SARIMAX, CNA-only:** cna_lag1.

**SARIMAX, Expanded:** cna_lag1.

</details>

![105379: statistical approaches](../visualizations/figures/appendix/105379_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105379: nonlinear approaches](../visualizations/figures/appendix/105379_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105578

**ASPIRE AT THE SEA - HARBOR BEACH (medium)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 5.22 | 4.07 | 5.97 |
| ARX | Expanded | 5.22 | 4.07 | 5.97 |
| MLP | CNA-only | 5.73 | 3.90 | 5.88 |
| MLP | Expanded | 5.73 | 3.90 | 5.88 |
| RF | CNA-only | 3.65 | 4.03 | 5.91 |
| RF | Expanded | 3.65 | 4.03 | 5.91 |
| SARIMAX | CNA-only | 5.22 | 4.09 | 6.01 |
| SARIMAX | Expanded | 5.22 | 4.09 | 6.01 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 5.967 | 4.778 | 0 |
| ARX | CNA-only | 2 | 5.846 | 4.671 | 0 |
| ARX | CNA-only | 3 | 5.859 | 4.671 | 0 |
| ARX | Expanded | 1 | 5.967 | 4.778 | 0 |
| ARX | Expanded | 2 | 5.846 | 4.671 | 0 |
| ARX | Expanded | 3 | 5.859 | 4.671 | 0 |
| MLP | CNA-only | 1 | 5.883 | 4.668 | 0 |
| MLP | CNA-only | 2 | 5.793 | 4.556 | 0 |
| MLP | CNA-only | 3 | 5.855 | 4.587 | 0 |
| MLP | Expanded | 1 | 5.883 | 4.668 | 0 |
| MLP | Expanded | 2 | 5.793 | 4.556 | 0 |
| MLP | Expanded | 3 | 5.855 | 4.587 | 0 |
| Persistence | Baseline | 1 | 7.391 | 5.908 | 0 |
| Persistence | Baseline | 2 | 8.124 | 6.501 | 0 |
| Persistence | Baseline | 3 | 8.607 | 6.897 | 0 |
| RF | CNA-only | 1 | 5.908 | 4.711 | 0 |
| RF | CNA-only | 2 | 5.846 | 4.659 | 0 |
| RF | CNA-only | 3 | 5.817 | 4.619 | 0 |
| RF | Expanded | 1 | 5.908 | 4.711 | 0 |
| RF | Expanded | 2 | 5.846 | 4.659 | 0 |
| RF | Expanded | 3 | 5.817 | 4.619 | 0 |
| Rolling mean 7 | Baseline | 1 | 5.766 | 4.601 | 0 |
| Rolling mean 7 | Baseline | 2 | 5.883 | 4.694 | 0 |
| Rolling mean 7 | Baseline | 3 | 5.869 | 4.680 | 0 |
| SARIMAX | CNA-only | 1 | 6.007 | 4.811 | 0 |
| SARIMAX | CNA-only | 2 | 5.866 | 4.688 | 0 |
| SARIMAX | CNA-only | 3 | 5.879 | 4.688 | 0 |
| SARIMAX | Expanded | 1 | 6.007 | 4.811 | 0 |
| SARIMAX | Expanded | 2 | 5.866 | 4.688 | 0 |
| SARIMAX | Expanded | 3 | 5.879 | 4.688 | 0 |
| Seasonal naive | Baseline | 1 | 7.581 | 6.100 | 0 |
| Seasonal naive | Baseline | 2 | 7.581 | 6.100 | 0 |
| Seasonal naive | Baseline | 3 | 7.581 | 6.100 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 14 | cna_summaries | 18 | 18 | 4.071 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 14 | cna_summaries | 18 | 18 | 4.071 | 0 | {"alpha": 0.1} |
| MLP | CNA-only | 1 | lags_only | 1 | 1 | 3.898 | 30 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | lags_only | 1 | 1 | 3.898 | 30 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| RF | CNA-only | 7 | cna_summaries | 11 | 11 | 4.032 | 0 | {"n_estimators": 120, "max_depth": 6, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 7 | cna_summaries | 11 | 11 | 4.032 | 0 | {"n_estimators": 120, "max_depth": 6, "min_samples_leaf": 4, "max_features": 1.0} |
| SARIMAX | CNA-only | 14 | cna_summaries | 18 | 16 | 4.093 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 14 | cna_summaries | 18 | 16 | 4.093 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**ARX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, CNA-only:** cna_lag1.

**MLP, Expanded:** cna_lag1.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_mean7, cna_mean14, cna_std7, cna_range7.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_mean7, cna_mean14, cna_std7, cna_range7.

**SARIMAX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**SARIMAX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

</details>

![105578: statistical approaches](../visualizations/figures/appendix/105578_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105578: nonlinear approaches](../visualizations/figures/appendix/105578_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105634

**GULFSIDE HEALTH AND REHABILITATION CENTER (medium)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 5.60 | 6.99 | 7.86 |
| ARX | Expanded | 5.30 | 6.87 | 7.34 |
| MLP | CNA-only | 5.48 | 6.92 | 9.24 |
| MLP | Expanded | 5.85 | 6.70 | 8.96 |
| RF | CNA-only | 4.71 | 7.02 | 7.80 |
| RF | Expanded | 4.71 | 7.02 | 7.80 |
| SARIMAX | CNA-only | 5.58 | 6.83 | 8.09 |
| SARIMAX | Expanded | 5.58 | 6.83 | 8.09 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 7.862 | 5.758 | 0 |
| ARX | CNA-only | 2 | 9.006 | 6.574 | 0 |
| ARX | CNA-only | 3 | 9.026 | 6.592 | 0 |
| ARX | Expanded | 1 | 7.335 | 5.332 | 0 |
| ARX | Expanded | 2 | 8.352 | 6.031 | 0 |
| ARX | Expanded | 3 | 8.427 | 6.067 | 0 |
| MLP | CNA-only | 1 | 9.244 | 6.860 | 0 |
| MLP | CNA-only | 2 | 10.149 | 7.504 | 0 |
| MLP | CNA-only | 3 | 9.978 | 7.372 | 0 |
| MLP | Expanded | 1 | 8.957 | 6.477 | 0 |
| MLP | Expanded | 2 | 10.185 | 7.394 | 0 |
| MLP | Expanded | 3 | 9.939 | 7.237 | 0 |
| Persistence | Baseline | 1 | 9.024 | 6.641 | 0 |
| Persistence | Baseline | 2 | 12.152 | 9.053 | 0 |
| Persistence | Baseline | 3 | 13.936 | 10.453 | 0 |
| RF | CNA-only | 1 | 7.804 | 5.650 | 0 |
| RF | CNA-only | 2 | 8.783 | 6.352 | 0 |
| RF | CNA-only | 3 | 9.322 | 6.752 | 0 |
| RF | Expanded | 1 | 7.804 | 5.650 | 0 |
| RF | Expanded | 2 | 8.783 | 6.352 | 0 |
| RF | Expanded | 3 | 9.322 | 6.752 | 0 |
| Rolling mean 7 | Baseline | 1 | 10.396 | 7.738 | 0 |
| Rolling mean 7 | Baseline | 2 | 11.221 | 8.353 | 0 |
| Rolling mean 7 | Baseline | 3 | 11.439 | 8.528 | 0 |
| SARIMAX | CNA-only | 1 | 8.094 | 5.945 | 0 |
| SARIMAX | CNA-only | 2 | 9.231 | 6.751 | 0 |
| SARIMAX | CNA-only | 3 | 9.151 | 6.688 | 0 |
| SARIMAX | Expanded | 1 | 8.094 | 5.945 | 0 |
| SARIMAX | Expanded | 2 | 9.231 | 6.751 | 0 |
| SARIMAX | Expanded | 3 | 9.151 | 6.688 | 0 |
| Seasonal naive | Baseline | 1 | 13.008 | 9.749 | 0 |
| Seasonal naive | Baseline | 2 | 13.008 | 9.749 | 0 |
| Seasonal naive | Baseline | 3 | 13.008 | 9.749 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | cna_summaries | 5 | 5 | 6.989 | 0 | {"alpha": 10.0} |
| ARX | Expanded | 1 | ranked4 | 5 | 5 | 6.875 | 0 | {"alpha": 10.0} |
| MLP | CNA-only | 1 | cna_summaries | 5 | 5 | 6.922 | 100 | {"hidden_layer_sizes": [16], "activation": "tanh", "alpha": 0.1, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | ranked12 | 13 | 13 | 6.702 | 25 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| RF | CNA-only | 7 | lags_only | 7 | 7 | 7.024 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 7 | lags_only | 7 | 7 | 7.024 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| SARIMAX | CNA-only | 1 | lags_only | 1 | 1 | 6.830 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |
| SARIMAX | Expanded | 1 | lags_only | 1 | 1 | 6.830 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**ARX, Expanded:** cna_lag1, lpn_std7, lpn_range7, rn_don_lag7, rn_don_lag14.

**MLP, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, Expanded:** cna_lag1, cna_mean7, cna_std7, residents_lag3, residents_std7, rn_mean7, rn_std7, rn_range7, lpn_mean14, lpn_range7, rn_don_lag3, rn_admin_std7, lpn_admin_lag2.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**SARIMAX, CNA-only:** cna_lag1.

**SARIMAX, Expanded:** cna_lag1.

</details>

![105634: statistical approaches](../visualizations/figures/appendix/105634_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105634: nonlinear approaches](../visualizations/figures/appendix/105634_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105937

**BLUE PALMS HEALTH AND REHABILITATION CENTER OF DEL (medium)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 9.87 | 9.36 | 8.91 |
| ARX | Expanded | 9.31 | 8.95 | 19.54 |
| MLP | CNA-only | 11.12 | 9.18 | 9.29 |
| MLP | Expanded | 12.54 | 8.32 | 11.69 |
| RF | CNA-only | 8.34 | 10.84 | 8.90 |
| RF | Expanded | 8.34 | 10.84 | 8.90 |
| SARIMAX | CNA-only | 9.78 | 9.05 | 8.78 |
| SARIMAX | Expanded | 9.43 | 8.96 | 20.31 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 8.908 | 7.267 | 0 |
| ARX | CNA-only | 2 | 8.951 | 7.326 | 0 |
| ARX | CNA-only | 3 | 8.924 | 7.360 | 0 |
| ARX | Expanded | 1 | 19.543 | 16.330 | 0 |
| ARX | Expanded | 2 | 25.600 | 21.287 | 0 |
| ARX | Expanded | 3 | 30.840 | 25.534 | 0 |
| MLP | CNA-only | 1 | 9.292 | 7.563 | 0 |
| MLP | CNA-only | 2 | 9.236 | 7.524 | 0 |
| MLP | CNA-only | 3 | 9.335 | 7.638 | 0 |
| MLP | Expanded | 1 | 11.688 | 9.477 | 0 |
| MLP | Expanded | 2 | 10.827 | 8.724 | 0 |
| MLP | Expanded | 3 | 11.094 | 8.923 | 0 |
| Persistence | Baseline | 1 | 11.357 | 9.147 | 0 |
| Persistence | Baseline | 2 | 11.739 | 9.442 | 0 |
| Persistence | Baseline | 3 | 12.212 | 9.889 | 0 |
| RF | CNA-only | 1 | 8.901 | 7.276 | 0 |
| RF | CNA-only | 2 | 9.147 | 7.465 | 0 |
| RF | CNA-only | 3 | 9.097 | 7.445 | 0 |
| RF | Expanded | 1 | 8.901 | 7.276 | 0 |
| RF | Expanded | 2 | 9.147 | 7.465 | 0 |
| RF | Expanded | 3 | 9.097 | 7.445 | 0 |
| Rolling mean 7 | Baseline | 1 | 8.463 | 6.854 | 0 |
| Rolling mean 7 | Baseline | 2 | 8.625 | 6.981 | 0 |
| Rolling mean 7 | Baseline | 3 | 8.799 | 7.129 | 0 |
| SARIMAX | CNA-only | 1 | 8.781 | 7.175 | 0 |
| SARIMAX | CNA-only | 2 | 8.900 | 7.290 | 0 |
| SARIMAX | CNA-only | 3 | 8.839 | 7.295 | 0 |
| SARIMAX | Expanded | 1 | 20.313 | 16.977 | 0 |
| SARIMAX | Expanded | 2 | 26.349 | 21.923 | 0 |
| SARIMAX | Expanded | 3 | 31.607 | 26.193 | 0 |
| Seasonal naive | Baseline | 1 | 11.212 | 9.138 | 0 |
| Seasonal naive | Baseline | 2 | 11.212 | 9.138 | 0 |
| Seasonal naive | Baseline | 3 | 11.212 | 9.138 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 7 | lags_only | 7 | 7 | 9.356 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 14 | ranked4 | 18 | 18 | 8.954 | 0 | {"alpha": 0.1} |
| MLP | CNA-only | 1 | cna_summaries | 5 | 5 | 9.179 | 5 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 7 | ranked12 | 19 | 19 | 8.317 | 10 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| RF | CNA-only | 7 | cna_summaries | 11 | 11 | 10.839 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| RF | Expanded | 7 | cna_summaries | 11 | 11 | 10.839 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| SARIMAX | CNA-only | 7 | lags_only | 7 | 7 | 9.053 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 7 | ranked4 | 11 | 10 | 8.960 | 0 | {"order": [0, 0, 0], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**ARX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, residents_lag1, residents_lag2, lpn_admin_mean14.

**MLP, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_mean7, residents_lag1, residents_lag2, rn_lag7, rn_mean14, rn_range7, lpn_mean14, rn_don_mean14, rn_admin_lag7, lpn_admin_lag7, lpn_admin_lag14, lpn_admin_mean14.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_mean7, cna_mean14, cna_std7, cna_range7.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_mean7, cna_mean14, cna_std7, cna_range7.

**SARIMAX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**SARIMAX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_mean7, residents_lag1, residents_lag2, lpn_admin_mean14.

</details>

![105937: statistical approaches](../visualizations/figures/appendix/105937_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105937: nonlinear approaches](../visualizations/figures/appendix/105937_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105454

**CREEKSIDE HEALTH AND REHABILITATION CENTER (large)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 2.55 | 2.56 | 2.61 |
| ARX | Expanded | 2.27 | 2.55 | 2.45 |
| MLP | CNA-only | 2.30 | 2.49 | 2.66 |
| MLP | Expanded | 2.09 | 2.33 | 2.32 |
| RF | CNA-only | 1.66 | 2.56 | 2.66 |
| RF | Expanded | 1.85 | 2.42 | 2.42 |
| SARIMAX | CNA-only | 2.52 | 2.55 | 2.60 |
| SARIMAX | Expanded | 2.52 | 2.55 | 2.60 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 2.612 | 2.065 | 0 |
| ARX | CNA-only | 2 | 2.806 | 2.216 | 0 |
| ARX | CNA-only | 3 | 2.816 | 2.223 | 0 |
| ARX | Expanded | 1 | 2.454 | 1.947 | 0 |
| ARX | Expanded | 2 | 2.525 | 2.004 | 0 |
| ARX | Expanded | 3 | 2.549 | 2.025 | 0 |
| MLP | CNA-only | 1 | 2.661 | 2.102 | 0 |
| MLP | CNA-only | 2 | 2.791 | 2.203 | 0 |
| MLP | CNA-only | 3 | 2.805 | 2.214 | 0 |
| MLP | Expanded | 1 | 2.318 | 1.839 | 0 |
| MLP | Expanded | 2 | 2.348 | 1.863 | 0 |
| MLP | Expanded | 3 | 2.399 | 1.902 | 0 |
| Persistence | Baseline | 1 | 2.606 | 2.072 | 0 |
| Persistence | Baseline | 2 | 3.324 | 2.641 | 0 |
| Persistence | Baseline | 3 | 3.520 | 2.801 | 0 |
| RF | CNA-only | 1 | 2.661 | 2.104 | 0 |
| RF | CNA-only | 2 | 2.771 | 2.189 | 0 |
| RF | CNA-only | 3 | 2.797 | 2.208 | 0 |
| RF | Expanded | 1 | 2.421 | 1.911 | 0 |
| RF | Expanded | 2 | 2.502 | 1.976 | 0 |
| RF | Expanded | 3 | 2.524 | 1.993 | 0 |
| Rolling mean 7 | Baseline | 1 | 2.643 | 2.103 | 0 |
| Rolling mean 7 | Baseline | 2 | 2.800 | 2.227 | 0 |
| Rolling mean 7 | Baseline | 3 | 2.846 | 2.263 | 0 |
| SARIMAX | CNA-only | 1 | 2.605 | 2.059 | 0 |
| SARIMAX | CNA-only | 2 | 2.783 | 2.198 | 0 |
| SARIMAX | CNA-only | 3 | 2.785 | 2.199 | 0 |
| SARIMAX | Expanded | 1 | 2.605 | 2.059 | 0 |
| SARIMAX | Expanded | 2 | 2.783 | 2.198 | 0 |
| SARIMAX | Expanded | 3 | 2.785 | 2.199 | 0 |
| Seasonal naive | Baseline | 1 | 3.404 | 2.701 | 0 |
| Seasonal naive | Baseline | 2 | 3.404 | 2.701 | 0 |
| Seasonal naive | Baseline | 3 | 3.404 | 2.701 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 7 | lags_only | 7 | 7 | 2.559 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 14 | ranked12 | 26 | 26 | 2.549 | 0 | {"alpha": 100.0} |
| MLP | CNA-only | 14 | lags_only | 14 | 14 | 2.494 | 25 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | ranked12 | 13 | 13 | 2.331 | 30 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| RF | CNA-only | 7 | lags_only | 7 | 7 | 2.557 | 0 | {"n_estimators": 120, "max_depth": 6, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 1 | ranked12 | 13 | 13 | 2.421 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| SARIMAX | CNA-only | 7 | lags_only | 7 | 7 | 2.546 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 7 | lags_only | 7 | 7 | 2.546 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**ARX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, lpn_lag7, lpn_lag14, rn_don_lag7, rn_don_lag14, rn_admin_lag3, rn_admin_lag7, rn_admin_lag14, rn_admin_std7, rn_admin_range7, lpn_admin_lag2.

**MLP, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**MLP, Expanded:** cna_lag1, cna_mean14, residents_lag7, residents_mean14, rn_lag2, rn_mean14, lpn_lag7, rn_don_lag2, rn_don_lag7, rn_don_lag14, rn_don_mean7, rn_admin_lag7, rn_admin_lag14.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**RF, Expanded:** cna_lag1, cna_mean7, cna_mean14, rn_lag3, rn_mean7, rn_mean14, lpn_lag2, lpn_lag3, lpn_lag7, rn_don_lag7, rn_don_lag14, rn_admin_lag7, rn_admin_mean14.

**SARIMAX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**SARIMAX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

</details>

![105454: statistical approaches](../visualizations/figures/appendix/105454_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105454: nonlinear approaches](../visualizations/figures/appendix/105454_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105631

**ASPIRE AT BIG BEND (large)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 6.81 | 14.80 | 11.02 |
| ARX | Expanded | 6.81 | 14.80 | 11.02 |
| MLP | CNA-only | 6.86 | 15.47 | 9.83 |
| MLP | Expanded | 6.86 | 15.47 | 9.83 |
| RF | CNA-only | 6.94 | 19.09 | 11.42 |
| RF | Expanded | 6.94 | 19.09 | 11.42 |
| SARIMAX | CNA-only | 7.14 | 14.54 | 10.85 |
| SARIMAX | Expanded | 7.14 | 14.54 | 10.85 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 11.019 | 9.573 | 0 |
| ARX | CNA-only | 2 | 13.234 | 11.600 | 0 |
| ARX | CNA-only | 3 | 12.343 | 11.107 | 0 |
| ARX | Expanded | 1 | 11.019 | 9.573 | 0 |
| ARX | Expanded | 2 | 13.234 | 11.600 | 0 |
| ARX | Expanded | 3 | 12.343 | 11.107 | 0 |
| MLP | CNA-only | 1 | 9.826 | 8.175 | 0 |
| MLP | CNA-only | 2 | 12.027 | 10.109 | 0 |
| MLP | CNA-only | 3 | 12.588 | 10.651 | 0 |
| MLP | Expanded | 1 | 9.826 | 8.175 | 0 |
| MLP | Expanded | 2 | 12.027 | 10.109 | 0 |
| MLP | Expanded | 3 | 12.588 | 10.651 | 0 |
| Persistence | Baseline | 1 | 10.196 | 8.470 | 0 |
| Persistence | Baseline | 2 | 13.719 | 11.488 | 0 |
| Persistence | Baseline | 3 | 13.098 | 10.994 | 0 |
| RF | CNA-only | 1 | 11.421 | 10.537 | 0 |
| RF | CNA-only | 2 | 14.239 | 12.945 | 0 |
| RF | CNA-only | 3 | 14.186 | 13.055 | 0 |
| RF | Expanded | 1 | 11.421 | 10.537 | 0 |
| RF | Expanded | 2 | 14.239 | 12.945 | 0 |
| RF | Expanded | 3 | 14.186 | 13.055 | 0 |
| Rolling mean 7 | Baseline | 1 | 9.918 | 8.311 | 0 |
| Rolling mean 7 | Baseline | 2 | 10.517 | 8.837 | 0 |
| Rolling mean 7 | Baseline | 3 | 10.811 | 9.123 | 0 |
| SARIMAX | CNA-only | 1 | 10.850 | 9.400 | 0 |
| SARIMAX | CNA-only | 2 | 12.996 | 11.414 | 0 |
| SARIMAX | CNA-only | 3 | 12.258 | 11.103 | 0 |
| SARIMAX | Expanded | 1 | 10.850 | 9.400 | 0 |
| SARIMAX | Expanded | 2 | 12.996 | 11.414 | 0 |
| SARIMAX | Expanded | 3 | 12.258 | 11.103 | 0 |
| Seasonal naive | Baseline | 1 | 13.945 | 12.068 | 0 |
| Seasonal naive | Baseline | 2 | 13.945 | 12.068 | 0 |
| Seasonal naive | Baseline | 3 | 13.945 | 12.068 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 14 | lags_only | 14 | 14 | 14.802 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 14 | lags_only | 14 | 14 | 14.802 | 0 | {"alpha": 0.1} |
| MLP | CNA-only | 1 | cna_summaries | 5 | 5 | 15.471 | 110 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | cna_summaries | 5 | 5 | 15.471 | 110 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| RF | CNA-only | 1 | lags_only | 1 | 1 | 19.094 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| RF | Expanded | 1 | lags_only | 1 | 1 | 19.094 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| SARIMAX | CNA-only | 7 | lags_only | 7 | 7 | 14.545 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 7 | lags_only | 7 | 7 | 14.545 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**ARX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**MLP, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, Expanded:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**RF, CNA-only:** cna_lag1.

**RF, Expanded:** cna_lag1.

**SARIMAX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**SARIMAX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

</details>

![105631: statistical approaches](../visualizations/figures/appendix/105631_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105631: nonlinear approaches](../visualizations/figures/appendix/105631_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105666

**LANIER REHABILITATION CENTER (large)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 5.71 | 7.05 | 6.60 |
| ARX | Expanded | 5.31 | 6.79 | 6.23 |
| MLP | CNA-only | 4.98 | 6.76 | 6.49 |
| MLP | Expanded | 4.71 | 6.51 | 6.69 |
| RF | CNA-only | 3.47 | 6.82 | 6.80 |
| RF | Expanded | 3.05 | 6.58 | 6.70 |
| SARIMAX | CNA-only | 5.59 | 7.00 | 6.44 |
| SARIMAX | Expanded | 4.98 | 6.77 | 6.34 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 6.602 | 5.075 | 0 |
| ARX | CNA-only | 2 | 6.516 | 5.004 | 0 |
| ARX | CNA-only | 3 | 6.401 | 4.922 | 0 |
| ARX | Expanded | 1 | 6.234 | 4.785 | 0 |
| ARX | Expanded | 2 | 6.482 | 4.960 | 0 |
| ARX | Expanded | 3 | 6.962 | 5.335 | 0 |
| MLP | CNA-only | 1 | 6.495 | 4.972 | 0 |
| MLP | CNA-only | 2 | 6.442 | 4.911 | 0 |
| MLP | CNA-only | 3 | 6.700 | 5.091 | 0 |
| MLP | Expanded | 1 | 6.689 | 5.147 | 0 |
| MLP | Expanded | 2 | 7.042 | 5.396 | 0 |
| MLP | Expanded | 3 | 7.156 | 5.486 | 0 |
| Persistence | Baseline | 1 | 8.664 | 6.667 | 0 |
| Persistence | Baseline | 2 | 8.539 | 6.505 | 0 |
| Persistence | Baseline | 3 | 8.498 | 6.433 | 0 |
| RF | CNA-only | 1 | 6.802 | 5.237 | 0 |
| RF | CNA-only | 2 | 6.689 | 5.131 | 0 |
| RF | CNA-only | 3 | 6.720 | 5.138 | 0 |
| RF | Expanded | 1 | 6.697 | 5.159 | 0 |
| RF | Expanded | 2 | 6.864 | 5.265 | 0 |
| RF | Expanded | 3 | 6.831 | 5.231 | 0 |
| Rolling mean 7 | Baseline | 1 | 6.460 | 4.933 | 0 |
| Rolling mean 7 | Baseline | 2 | 6.459 | 4.925 | 0 |
| Rolling mean 7 | Baseline | 3 | 6.429 | 4.900 | 0 |
| SARIMAX | CNA-only | 1 | 6.445 | 4.930 | 0 |
| SARIMAX | CNA-only | 2 | 6.360 | 4.856 | 0 |
| SARIMAX | CNA-only | 3 | 6.334 | 4.839 | 0 |
| SARIMAX | Expanded | 1 | 6.344 | 4.876 | 0 |
| SARIMAX | Expanded | 2 | 6.500 | 4.973 | 0 |
| SARIMAX | Expanded | 3 | 6.876 | 5.264 | 0 |
| Seasonal naive | Baseline | 1 | 7.751 | 5.918 | 0 |
| Seasonal naive | Baseline | 2 | 7.751 | 5.918 | 0 |
| Seasonal naive | Baseline | 3 | 7.751 | 5.918 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 7 | lags_only | 7 | 7 | 7.051 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 14 | ranked12 | 26 | 26 | 6.793 | 0 | {"alpha": 100.0} |
| MLP | CNA-only | 14 | cna_summaries | 18 | 18 | 6.763 | 60 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| MLP | Expanded | 7 | ranked12 | 19 | 19 | 6.511 | 45 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| RF | CNA-only | 14 | lags_only | 14 | 14 | 6.825 | 0 | {"n_estimators": 120, "max_depth": 6, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 14 | ranked12 | 26 | 26 | 6.583 | 0 | {"n_estimators": 120, "max_depth": 6, "min_samples_leaf": 4, "max_features": 1.0} |
| SARIMAX | CNA-only | 7 | lags_only | 7 | 7 | 7.001 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |
| SARIMAX | Expanded | 7 | ranked12 | 19 | 18 | 6.774 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**ARX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_range7, residents_lag1, residents_lag2, residents_lag3, residents_lag7, residents_mean7, residents_mean14, rn_lag1, rn_mean14, lpn_lag1.

**MLP, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_range7, residents_lag2, residents_lag7, residents_mean7, residents_mean14, rn_mean14, lpn_mean7, lpn_std7, rn_don_mean14, rn_admin_lag1, lpn_admin_lag1, lpn_admin_mean14.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_range7, residents_lag2, residents_mean7, residents_mean14, rn_lag1, rn_lag3, rn_lag14, rn_mean14, lpn_lag1, lpn_range7, rn_admin_lag1.

**SARIMAX, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**SARIMAX, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_mean7, cna_mean14, cna_range7, residents_lag1, residents_lag2, residents_lag3, residents_lag7, residents_mean7, residents_mean14, rn_lag1, rn_mean14, lpn_lag1.

</details>

![105666: statistical approaches](../visualizations/figures/appendix/105666_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105666: nonlinear approaches](../visualizations/figures/appendix/105666_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 105855

**RULEME CENTER (large)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 2.84 | 2.12 | 2.30 |
| ARX | Expanded | 2.66 | 2.10 | 2.21 |
| MLP | CNA-only | 2.85 | 1.93 | 2.15 |
| MLP | Expanded | 2.71 | 1.93 | 2.26 |
| RF | CNA-only | 2.42 | 2.02 | 2.42 |
| RF | Expanded | 2.42 | 2.02 | 2.42 |
| SARIMAX | CNA-only | 2.83 | 2.09 | 2.29 |
| SARIMAX | Expanded | 2.83 | 2.09 | 2.29 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 2.300 | 1.873 | 0 |
| ARX | CNA-only | 2 | 2.318 | 1.889 | 0 |
| ARX | CNA-only | 3 | 2.326 | 1.895 | 0 |
| ARX | Expanded | 1 | 2.213 | 1.796 | 0 |
| ARX | Expanded | 2 | 2.310 | 1.875 | 0 |
| ARX | Expanded | 3 | 2.374 | 1.927 | 0 |
| MLP | CNA-only | 1 | 2.150 | 1.742 | 0 |
| MLP | CNA-only | 2 | 2.174 | 1.761 | 0 |
| MLP | CNA-only | 3 | 2.172 | 1.759 | 0 |
| MLP | Expanded | 1 | 2.263 | 1.840 | 0 |
| MLP | Expanded | 2 | 2.236 | 1.816 | 0 |
| MLP | Expanded | 3 | 2.296 | 1.864 | 0 |
| Persistence | Baseline | 1 | 2.642 | 2.150 | 0 |
| Persistence | Baseline | 2 | 3.020 | 2.458 | 0 |
| Persistence | Baseline | 3 | 3.256 | 2.638 | 0 |
| RF | CNA-only | 1 | 2.419 | 1.970 | 0 |
| RF | CNA-only | 2 | 2.408 | 1.960 | 0 |
| RF | CNA-only | 3 | 2.322 | 1.887 | 0 |
| RF | Expanded | 1 | 2.419 | 1.970 | 0 |
| RF | Expanded | 2 | 2.408 | 1.960 | 0 |
| RF | Expanded | 3 | 2.322 | 1.887 | 0 |
| Rolling mean 7 | Baseline | 1 | 2.419 | 1.960 | 0 |
| Rolling mean 7 | Baseline | 2 | 2.493 | 2.018 | 0 |
| Rolling mean 7 | Baseline | 3 | 2.541 | 2.057 | 0 |
| SARIMAX | CNA-only | 1 | 2.285 | 1.861 | 0 |
| SARIMAX | CNA-only | 2 | 2.299 | 1.873 | 0 |
| SARIMAX | CNA-only | 3 | 2.321 | 1.891 | 0 |
| SARIMAX | Expanded | 1 | 2.285 | 1.861 | 0 |
| SARIMAX | Expanded | 2 | 2.299 | 1.873 | 0 |
| SARIMAX | Expanded | 3 | 2.321 | 1.891 | 0 |
| Seasonal naive | Baseline | 1 | 3.101 | 2.517 | 0 |
| Seasonal naive | Baseline | 2 | 3.101 | 2.517 | 0 |
| Seasonal naive | Baseline | 3 | 3.101 | 2.517 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | lags_only | 1 | 1 | 2.116 | 0 | {"alpha": 0.1} |
| ARX | Expanded | 1 | ranked4 | 5 | 5 | 2.101 | 0 | {"alpha": 10.0} |
| MLP | CNA-only | 14 | lags_only | 14 | 14 | 1.926 | 5 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 7 | ranked12 | 19 | 19 | 1.925 | 15 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| RF | CNA-only | 7 | lags_only | 7 | 7 | 2.025 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| RF | Expanded | 7 | lags_only | 7 | 7 | 2.025 | 0 | {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 4, "max_features": 1.0} |
| SARIMAX | CNA-only | 1 | lags_only | 1 | 1 | 2.093 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |
| SARIMAX | Expanded | 1 | lags_only | 1 | 1 | 2.093 | 0 | {"order": [0, 0, 1], "seasonal_order": [0, 0, 0, 0]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1.

**ARX, Expanded:** cna_lag1, residents_lag1, rn_mean7, lpn_admin_lag1, lpn_admin_lag2.

**MLP, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**MLP, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, residents_lag3, residents_lag14, residents_mean7, residents_mean14, residents_std7, rn_lag7, lpn_lag1, lpn_range7, rn_don_lag7, rn_don_lag14, rn_admin_lag14, lpn_admin_mean14.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7.

**SARIMAX, CNA-only:** cna_lag1.

**SARIMAX, Expanded:** cna_lag1.

</details>

![105855: statistical approaches](../visualizations/figures/appendix/105855_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![105855: nonlinear approaches](../visualizations/figures/appendix/105855_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).



## Facility 106093

**LUXE AT LUTZ REHABILITATION CENTER (THE) (large)**

[Back to facility list](#choose-a-facility).

### Training, validation and Q4 H1 errors

| Approach | Inputs | Training H1 MAE | Validation H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- | --- |
| ARX | CNA-only | 6.92 | 7.24 | 5.07 |
| ARX | Expanded | 6.92 | 7.24 | 5.07 |
| MLP | CNA-only | 6.97 | 7.45 | 7.65 |
| MLP | Expanded | 6.80 | 7.36 | 6.83 |
| RF | CNA-only | 5.02 | 7.73 | 5.78 |
| RF | Expanded | 5.02 | 7.73 | 5.78 |
| SARIMAX | CNA-only | 6.88 | 7.17 | 5.14 |
| SARIMAX | Expanded | 6.88 | 7.17 | 5.14 |

Training is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.

### Q4 point errors

Common Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.

| family | information_set | horizon | mae | mape | mape_excluded |
| --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 5.073 | 4.048 | 0 |
| ARX | CNA-only | 2 | 5.298 | 4.234 | 0 |
| ARX | CNA-only | 3 | 5.437 | 4.344 | 0 |
| ARX | Expanded | 1 | 5.073 | 4.048 | 0 |
| ARX | Expanded | 2 | 5.298 | 4.234 | 0 |
| ARX | Expanded | 3 | 5.437 | 4.344 | 0 |
| MLP | CNA-only | 1 | 7.654 | 6.153 | 0 |
| MLP | CNA-only | 2 | 7.842 | 6.301 | 0 |
| MLP | CNA-only | 3 | 7.896 | 6.343 | 0 |
| MLP | Expanded | 1 | 6.833 | 5.480 | 0 |
| MLP | Expanded | 2 | 6.993 | 5.603 | 0 |
| MLP | Expanded | 3 | 7.158 | 5.726 | 0 |
| Persistence | Baseline | 1 | 5.908 | 4.633 | 0 |
| Persistence | Baseline | 2 | 6.407 | 5.023 | 0 |
| Persistence | Baseline | 3 | 5.949 | 4.670 | 0 |
| RF | CNA-only | 1 | 5.782 | 4.629 | 0 |
| RF | CNA-only | 2 | 6.037 | 4.835 | 0 |
| RF | CNA-only | 3 | 6.108 | 4.891 | 0 |
| RF | Expanded | 1 | 5.782 | 4.629 | 0 |
| RF | Expanded | 2 | 6.037 | 4.835 | 0 |
| RF | Expanded | 3 | 6.108 | 4.891 | 0 |
| Rolling mean 7 | Baseline | 1 | 4.735 | 3.725 | 0 |
| Rolling mean 7 | Baseline | 2 | 4.814 | 3.788 | 0 |
| Rolling mean 7 | Baseline | 3 | 4.870 | 3.832 | 0 |
| SARIMAX | CNA-only | 1 | 5.141 | 4.101 | 0 |
| SARIMAX | CNA-only | 2 | 5.337 | 4.262 | 0 |
| SARIMAX | CNA-only | 3 | 5.471 | 4.367 | 0 |
| SARIMAX | Expanded | 1 | 5.141 | 4.101 | 0 |
| SARIMAX | Expanded | 2 | 5.337 | 4.262 | 0 |
| SARIMAX | Expanded | 3 | 5.471 | 4.367 | 0 |
| Seasonal naive | Baseline | 1 | 6.385 | 5.013 | 0 |
| Seasonal naive | Baseline | 2 | 6.385 | 5.013 | 0 |
| Seasonal naive | Baseline | 3 | 6.385 | 5.013 | 0 |

### Q3-selected inputs and settings

| family | information_set | p | recipe | input_count | effective_rank | validation_mae | epochs | setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | cna_summaries | 5 | 5 | 7.236 | 0 | {"alpha": 10.0} |
| ARX | Expanded | 1 | cna_summaries | 5 | 5 | 7.236 | 0 | {"alpha": 10.0} |
| MLP | CNA-only | 1 | cna_summaries | 5 | 5 | 7.451 | 40 | {"hidden_layer_sizes": [32, 16], "activation": "relu", "alpha": 1.0, "learning_rate_init": 0.001} |
| MLP | Expanded | 1 | ranked4 | 5 | 5 | 7.358 | 70 | {"hidden_layer_sizes": [16], "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001} |
| RF | CNA-only | 14 | lags_only | 14 | 14 | 7.725 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| RF | Expanded | 14 | lags_only | 14 | 14 | 7.725 | 0 | {"n_estimators": 120, "max_depth": null, "min_samples_leaf": 8, "max_features": 0.7} |
| SARIMAX | CNA-only | 1 | cna_summaries | 5 | 5 | 7.174 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |
| SARIMAX | Expanded | 1 | cna_summaries | 5 | 5 | 7.174 | 0 | {"order": [0, 0, 1], "seasonal_order": [1, 0, 0, 7]} |

<details>
<summary>Exact selected feature names</summary>

**ARX, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**ARX, Expanded:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**MLP, Expanded:** cna_lag1, cna_range7, residents_mean7, residents_mean14, rn_lag3.

**RF, CNA-only:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**RF, Expanded:** cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14.

**SARIMAX, CNA-only:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

**SARIMAX, Expanded:** cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7.

</details>

![106093: statistical approaches](../visualizations/figures/appendix/106093_statistical.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

![106093: nonlinear approaches](../visualizations/figures/appendix/106093_nonlinear.png)

*Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.*

[Choose another facility](#choose-a-facility).

## All 90 candidate definitions

| feature | source | source_column | unit | window_days | formula | purpose | maximum_input |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cna_lag1 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 1 | For target t+1, observed source at t-0 | Recent CNA staffing 0 days before origin | origin t |
| cna_lag2 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 2 | For target t+1, observed source at t-1 | Recent CNA staffing 1 days before origin | origin t |
| cna_lag3 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 3 | For target t+1, observed source at t-2 | Recent CNA staffing 2 days before origin | origin t |
| cna_lag4 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 4 | For target t+1, observed source at t-3 | Recent CNA staffing 3 days before origin | origin t |
| cna_lag5 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 5 | For target t+1, observed source at t-4 | Recent CNA staffing 4 days before origin | origin t |
| cna_lag6 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 6 | For target t+1, observed source at t-5 | Recent CNA staffing 5 days before origin | origin t |
| cna_lag7 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 7 | For target t+1, observed source at t-6 | Recent CNA staffing 6 days before origin | origin t |
| cna_lag8 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 8 | For target t+1, observed source at t-7 | Recent CNA staffing 7 days before origin | origin t |
| cna_lag9 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 9 | For target t+1, observed source at t-8 | Recent CNA staffing 8 days before origin | origin t |
| cna_lag10 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 10 | For target t+1, observed source at t-9 | Recent CNA staffing 9 days before origin | origin t |
| cna_lag11 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 11 | For target t+1, observed source at t-10 | Recent CNA staffing 10 days before origin | origin t |
| cna_lag12 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 12 | For target t+1, observed source at t-11 | Recent CNA staffing 11 days before origin | origin t |
| cna_lag13 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 13 | For target t+1, observed source at t-12 | Recent CNA staffing 12 days before origin | origin t |
| cna_lag14 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 14 | For target t+1, observed source at t-13 | Recent CNA staffing 13 days before origin | origin t |
| cna_mean7 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 7 | mean over last 7 observed days through origin | Recent CNA staffing: recent level | origin t |
| cna_mean14 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 14 | mean over last 14 observed days through origin | Recent CNA staffing: recent level | origin t |
| cna_std7 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | Recent CNA staffing: recent variability | origin t |
| cna_range7 | cna | 60 * Hrs_CNA / MDScensus | CNA minutes per resident-day | 7 | maximum minus minimum over last 7 observed days through origin | Recent CNA staffing: recent variability | origin t |
| residents_lag1 | residents | MDScensus | residents | 1 | For target t+1, observed source at t-0 | Recent resident load 0 days before origin | origin t |
| residents_lag2 | residents | MDScensus | residents | 2 | For target t+1, observed source at t-1 | Recent resident load 1 days before origin | origin t |
| residents_lag3 | residents | MDScensus | residents | 3 | For target t+1, observed source at t-2 | Recent resident load 2 days before origin | origin t |
| residents_lag7 | residents | MDScensus | residents | 7 | For target t+1, observed source at t-6 | Recent resident load 6 days before origin | origin t |
| residents_lag14 | residents | MDScensus | residents | 14 | For target t+1, observed source at t-13 | Recent resident load 13 days before origin | origin t |
| residents_mean7 | residents | MDScensus | residents | 7 | mean over last 7 observed days through origin | Recent resident load: recent level | origin t |
| residents_mean14 | residents | MDScensus | residents | 14 | mean over last 14 observed days through origin | Recent resident load: recent level | origin t |
| residents_std7 | residents | MDScensus | residents | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | Recent resident load: recent variability | origin t |
| residents_range7 | residents | MDScensus | residents | 7 | maximum minus minimum over last 7 observed days through origin | Recent resident load: recent variability | origin t |
| rn_lag1 | rn | Hrs_RN | reported hours | 1 | For target t+1, observed source at t-0 | Recent reported RN staffing 0 days before origin | origin t |
| rn_lag2 | rn | Hrs_RN | reported hours | 2 | For target t+1, observed source at t-1 | Recent reported RN staffing 1 days before origin | origin t |
| rn_lag3 | rn | Hrs_RN | reported hours | 3 | For target t+1, observed source at t-2 | Recent reported RN staffing 2 days before origin | origin t |
| rn_lag7 | rn | Hrs_RN | reported hours | 7 | For target t+1, observed source at t-6 | Recent reported RN staffing 6 days before origin | origin t |
| rn_lag14 | rn | Hrs_RN | reported hours | 14 | For target t+1, observed source at t-13 | Recent reported RN staffing 13 days before origin | origin t |
| rn_mean7 | rn | Hrs_RN | reported hours | 7 | mean over last 7 observed days through origin | Recent reported RN staffing: recent level | origin t |
| rn_mean14 | rn | Hrs_RN | reported hours | 14 | mean over last 14 observed days through origin | Recent reported RN staffing: recent level | origin t |
| rn_std7 | rn | Hrs_RN | reported hours | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | Recent reported RN staffing: recent variability | origin t |
| rn_range7 | rn | Hrs_RN | reported hours | 7 | maximum minus minimum over last 7 observed days through origin | Recent reported RN staffing: recent variability | origin t |
| lpn_lag1 | lpn | Hrs_LPN | reported hours | 1 | For target t+1, observed source at t-0 | Recent reported LPN staffing 0 days before origin | origin t |
| lpn_lag2 | lpn | Hrs_LPN | reported hours | 2 | For target t+1, observed source at t-1 | Recent reported LPN staffing 1 days before origin | origin t |
| lpn_lag3 | lpn | Hrs_LPN | reported hours | 3 | For target t+1, observed source at t-2 | Recent reported LPN staffing 2 days before origin | origin t |
| lpn_lag7 | lpn | Hrs_LPN | reported hours | 7 | For target t+1, observed source at t-6 | Recent reported LPN staffing 6 days before origin | origin t |
| lpn_lag14 | lpn | Hrs_LPN | reported hours | 14 | For target t+1, observed source at t-13 | Recent reported LPN staffing 13 days before origin | origin t |
| lpn_mean7 | lpn | Hrs_LPN | reported hours | 7 | mean over last 7 observed days through origin | Recent reported LPN staffing: recent level | origin t |
| lpn_mean14 | lpn | Hrs_LPN | reported hours | 14 | mean over last 14 observed days through origin | Recent reported LPN staffing: recent level | origin t |
| lpn_std7 | lpn | Hrs_LPN | reported hours | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | Recent reported LPN staffing: recent variability | origin t |
| lpn_range7 | lpn | Hrs_LPN | reported hours | 7 | maximum minus minimum over last 7 observed days through origin | Recent reported LPN staffing: recent variability | origin t |
| rn_don_lag1 | rn_don | Hrs_RNDON | reported hours | 1 | For target t+1, observed source at t-0 | History of the reported Hrs_RNDON field 0 days before origin | origin t |
| rn_don_lag2 | rn_don | Hrs_RNDON | reported hours | 2 | For target t+1, observed source at t-1 | History of the reported Hrs_RNDON field 1 days before origin | origin t |
| rn_don_lag3 | rn_don | Hrs_RNDON | reported hours | 3 | For target t+1, observed source at t-2 | History of the reported Hrs_RNDON field 2 days before origin | origin t |
| rn_don_lag7 | rn_don | Hrs_RNDON | reported hours | 7 | For target t+1, observed source at t-6 | History of the reported Hrs_RNDON field 6 days before origin | origin t |
| rn_don_lag14 | rn_don | Hrs_RNDON | reported hours | 14 | For target t+1, observed source at t-13 | History of the reported Hrs_RNDON field 13 days before origin | origin t |
| rn_don_mean7 | rn_don | Hrs_RNDON | reported hours | 7 | mean over last 7 observed days through origin | History of the reported Hrs_RNDON field: recent level | origin t |
| rn_don_mean14 | rn_don | Hrs_RNDON | reported hours | 14 | mean over last 14 observed days through origin | History of the reported Hrs_RNDON field: recent level | origin t |
| rn_don_std7 | rn_don | Hrs_RNDON | reported hours | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | History of the reported Hrs_RNDON field: recent variability | origin t |
| rn_don_range7 | rn_don | Hrs_RNDON | reported hours | 7 | maximum minus minimum over last 7 observed days through origin | History of the reported Hrs_RNDON field: recent variability | origin t |
| rn_admin_lag1 | rn_admin | Hrs_RNadmin | reported hours | 1 | For target t+1, observed source at t-0 | History of the reported Hrs_RNadmin field 0 days before origin | origin t |
| rn_admin_lag2 | rn_admin | Hrs_RNadmin | reported hours | 2 | For target t+1, observed source at t-1 | History of the reported Hrs_RNadmin field 1 days before origin | origin t |
| rn_admin_lag3 | rn_admin | Hrs_RNadmin | reported hours | 3 | For target t+1, observed source at t-2 | History of the reported Hrs_RNadmin field 2 days before origin | origin t |
| rn_admin_lag7 | rn_admin | Hrs_RNadmin | reported hours | 7 | For target t+1, observed source at t-6 | History of the reported Hrs_RNadmin field 6 days before origin | origin t |
| rn_admin_lag14 | rn_admin | Hrs_RNadmin | reported hours | 14 | For target t+1, observed source at t-13 | History of the reported Hrs_RNadmin field 13 days before origin | origin t |
| rn_admin_mean7 | rn_admin | Hrs_RNadmin | reported hours | 7 | mean over last 7 observed days through origin | History of the reported Hrs_RNadmin field: recent level | origin t |
| rn_admin_mean14 | rn_admin | Hrs_RNadmin | reported hours | 14 | mean over last 14 observed days through origin | History of the reported Hrs_RNadmin field: recent level | origin t |
| rn_admin_std7 | rn_admin | Hrs_RNadmin | reported hours | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | History of the reported Hrs_RNadmin field: recent variability | origin t |
| rn_admin_range7 | rn_admin | Hrs_RNadmin | reported hours | 7 | maximum minus minimum over last 7 observed days through origin | History of the reported Hrs_RNadmin field: recent variability | origin t |
| lpn_admin_lag1 | lpn_admin | Hrs_LPNadmin | reported hours | 1 | For target t+1, observed source at t-0 | History of the reported Hrs_LPNadmin field 0 days before origin | origin t |
| lpn_admin_lag2 | lpn_admin | Hrs_LPNadmin | reported hours | 2 | For target t+1, observed source at t-1 | History of the reported Hrs_LPNadmin field 1 days before origin | origin t |
| lpn_admin_lag3 | lpn_admin | Hrs_LPNadmin | reported hours | 3 | For target t+1, observed source at t-2 | History of the reported Hrs_LPNadmin field 2 days before origin | origin t |
| lpn_admin_lag7 | lpn_admin | Hrs_LPNadmin | reported hours | 7 | For target t+1, observed source at t-6 | History of the reported Hrs_LPNadmin field 6 days before origin | origin t |
| lpn_admin_lag14 | lpn_admin | Hrs_LPNadmin | reported hours | 14 | For target t+1, observed source at t-13 | History of the reported Hrs_LPNadmin field 13 days before origin | origin t |
| lpn_admin_mean7 | lpn_admin | Hrs_LPNadmin | reported hours | 7 | mean over last 7 observed days through origin | History of the reported Hrs_LPNadmin field: recent level | origin t |
| lpn_admin_mean14 | lpn_admin | Hrs_LPNadmin | reported hours | 14 | mean over last 14 observed days through origin | History of the reported Hrs_LPNadmin field: recent level | origin t |
| lpn_admin_std7 | lpn_admin | Hrs_LPNadmin | reported hours | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | History of the reported Hrs_LPNadmin field: recent variability | origin t |
| lpn_admin_range7 | lpn_admin | Hrs_LPNadmin | reported hours | 7 | maximum minus minimum over last 7 observed days through origin | History of the reported Hrs_LPNadmin field: recent variability | origin t |
| na_training_lag1 | na_training | Hrs_NAtrn | reported hours | 1 | For target t+1, observed source at t-0 | History of the reported Hrs_NAtrn field 0 days before origin | origin t |
| na_training_lag2 | na_training | Hrs_NAtrn | reported hours | 2 | For target t+1, observed source at t-1 | History of the reported Hrs_NAtrn field 1 days before origin | origin t |
| na_training_lag3 | na_training | Hrs_NAtrn | reported hours | 3 | For target t+1, observed source at t-2 | History of the reported Hrs_NAtrn field 2 days before origin | origin t |
| na_training_lag7 | na_training | Hrs_NAtrn | reported hours | 7 | For target t+1, observed source at t-6 | History of the reported Hrs_NAtrn field 6 days before origin | origin t |
| na_training_lag14 | na_training | Hrs_NAtrn | reported hours | 14 | For target t+1, observed source at t-13 | History of the reported Hrs_NAtrn field 13 days before origin | origin t |
| na_training_mean7 | na_training | Hrs_NAtrn | reported hours | 7 | mean over last 7 observed days through origin | History of the reported Hrs_NAtrn field: recent level | origin t |
| na_training_mean14 | na_training | Hrs_NAtrn | reported hours | 14 | mean over last 14 observed days through origin | History of the reported Hrs_NAtrn field: recent level | origin t |
| na_training_std7 | na_training | Hrs_NAtrn | reported hours | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | History of the reported Hrs_NAtrn field: recent variability | origin t |
| na_training_range7 | na_training | Hrs_NAtrn | reported hours | 7 | maximum minus minimum over last 7 observed days through origin | History of the reported Hrs_NAtrn field: recent variability | origin t |
| med_aide_lag1 | med_aide | Hrs_MedAide | reported hours | 1 | For target t+1, observed source at t-0 | History of the reported Hrs_MedAide field 0 days before origin | origin t |
| med_aide_lag2 | med_aide | Hrs_MedAide | reported hours | 2 | For target t+1, observed source at t-1 | History of the reported Hrs_MedAide field 1 days before origin | origin t |
| med_aide_lag3 | med_aide | Hrs_MedAide | reported hours | 3 | For target t+1, observed source at t-2 | History of the reported Hrs_MedAide field 2 days before origin | origin t |
| med_aide_lag7 | med_aide | Hrs_MedAide | reported hours | 7 | For target t+1, observed source at t-6 | History of the reported Hrs_MedAide field 6 days before origin | origin t |
| med_aide_lag14 | med_aide | Hrs_MedAide | reported hours | 14 | For target t+1, observed source at t-13 | History of the reported Hrs_MedAide field 13 days before origin | origin t |
| med_aide_mean7 | med_aide | Hrs_MedAide | reported hours | 7 | mean over last 7 observed days through origin | History of the reported Hrs_MedAide field: recent level | origin t |
| med_aide_mean14 | med_aide | Hrs_MedAide | reported hours | 14 | mean over last 14 observed days through origin | History of the reported Hrs_MedAide field: recent level | origin t |
| med_aide_std7 | med_aide | Hrs_MedAide | reported hours | 7 | population standard deviation (ddof=0) over last 7 observed days through origin | History of the reported Hrs_MedAide field: recent variability | origin t |
| med_aide_range7 | med_aide | Hrs_MedAide | reported hours | 7 | maximum minus minimum over last 7 observed days through origin | History of the reported Hrs_MedAide field: recent variability | origin t |

## H2 and H3 information gains

![H2 information gain](../visualizations/figures/02_h2_information_gain.png)

*Positive values mean lower error with the expanded search. Colors use this horizon's own symmetric range; compare printed values across horizons.*

![H3 information gain](../visualizations/figures/02_h3_information_gain.png)

*The configurations were selected on H1 validation, not separately on H3.*


## Interval results by horizon

| family | information_set | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ARX | CNA-only | 1 | 0.800 | 855 | 0.816 | 30.531 | 42.428 |
| ARX | CNA-only | 1 | 0.900 | 855 | 0.927 | 51.738 | 62.112 |
| ARX | CNA-only | 1 | 0.950 | 855 | 0.977 | 92.330 | 100.910 |
| ARX | CNA-only | 2 | 0.800 | 855 | 0.839 | 33.491 | 45.143 |
| ARX | CNA-only | 2 | 0.900 | 855 | 0.949 | 58.455 | 67.500 |
| ARX | CNA-only | 2 | 0.950 | 855 | 0.975 | 97.164 | 105.123 |
| ARX | CNA-only | 3 | 0.800 | 855 | 0.844 | 33.760 | 45.158 |
| ARX | CNA-only | 3 | 0.900 | 855 | 0.926 | 57.853 | 67.649 |
| ARX | CNA-only | 3 | 0.950 | 855 | 0.977 | 101.173 | 108.478 |
| ARX | Expanded | 1 | 0.800 | 855 | 0.815 | 31.152 | 44.450 |
| ARX | Expanded | 1 | 0.900 | 855 | 0.915 | 51.798 | 67.396 |
| ARX | Expanded | 1 | 0.950 | 855 | 0.973 | 94.464 | 103.818 |
| ARX | Expanded | 2 | 0.800 | 855 | 0.849 | 35.883 | 48.972 |
| ARX | Expanded | 2 | 0.900 | 855 | 0.937 | 59.909 | 73.283 |
| ARX | Expanded | 2 | 0.950 | 855 | 0.975 | 100.244 | 108.838 |
| ARX | Expanded | 3 | 0.800 | 855 | 0.844 | 37.250 | 50.141 |
| ARX | Expanded | 3 | 0.900 | 855 | 0.922 | 60.470 | 74.836 |
| ARX | Expanded | 3 | 0.950 | 855 | 0.975 | 104.933 | 113.339 |
| MLP | CNA-only | 1 | 0.800 | 855 | 0.840 | 31.835 | 42.749 |
| MLP | CNA-only | 1 | 0.900 | 855 | 0.929 | 52.680 | 64.085 |
| MLP | CNA-only | 1 | 0.950 | 855 | 0.979 | 97.142 | 105.180 |
| MLP | CNA-only | 2 | 0.800 | 855 | 0.839 | 34.555 | 46.632 |
| MLP | CNA-only | 2 | 0.900 | 855 | 0.935 | 60.796 | 70.357 |
| MLP | CNA-only | 2 | 0.950 | 855 | 0.980 | 101.117 | 108.506 |
| MLP | CNA-only | 3 | 0.800 | 855 | 0.847 | 37.135 | 48.297 |
| MLP | CNA-only | 3 | 0.900 | 855 | 0.932 | 60.960 | 71.742 |
| MLP | CNA-only | 3 | 0.950 | 855 | 0.974 | 102.633 | 109.491 |
| MLP | Expanded | 1 | 0.800 | 855 | 0.835 | 32.451 | 45.781 |
| MLP | Expanded | 1 | 0.900 | 855 | 0.913 | 54.361 | 71.193 |
| MLP | Expanded | 1 | 0.950 | 855 | 0.979 | 100.173 | 108.669 |
| MLP | Expanded | 2 | 0.800 | 855 | 0.836 | 35.444 | 49.043 |
| MLP | Expanded | 2 | 0.900 | 855 | 0.930 | 64.244 | 76.499 |
| MLP | Expanded | 2 | 0.950 | 855 | 0.979 | 103.763 | 111.337 |
| MLP | Expanded | 3 | 0.800 | 855 | 0.857 | 39.028 | 50.890 |
| MLP | Expanded | 3 | 0.900 | 855 | 0.930 | 63.464 | 76.497 |
| MLP | Expanded | 3 | 0.950 | 855 | 0.979 | 104.607 | 111.375 |
| RF | CNA-only | 1 | 0.800 | 855 | 0.827 | 31.346 | 42.877 |
| RF | CNA-only | 1 | 0.900 | 855 | 0.927 | 53.779 | 65.301 |
| RF | CNA-only | 1 | 0.950 | 855 | 0.980 | 95.448 | 103.694 |
| RF | CNA-only | 2 | 0.800 | 855 | 0.847 | 36.032 | 46.817 |
| RF | CNA-only | 2 | 0.900 | 855 | 0.932 | 59.762 | 70.199 |
| RF | CNA-only | 2 | 0.950 | 855 | 0.979 | 98.844 | 106.961 |
| RF | CNA-only | 3 | 0.800 | 855 | 0.858 | 38.874 | 49.315 |
| RF | CNA-only | 3 | 0.900 | 855 | 0.930 | 59.641 | 71.523 |
| RF | CNA-only | 3 | 0.950 | 855 | 0.974 | 102.415 | 110.616 |
| RF | Expanded | 1 | 0.800 | 855 | 0.811 | 30.742 | 43.294 |
| RF | Expanded | 1 | 0.900 | 855 | 0.925 | 53.208 | 66.819 |
| RF | Expanded | 1 | 0.950 | 855 | 0.979 | 95.399 | 105.033 |
| RF | Expanded | 2 | 0.800 | 855 | 0.841 | 35.586 | 47.115 |
| RF | Expanded | 2 | 0.900 | 855 | 0.935 | 59.841 | 70.961 |
| RF | Expanded | 2 | 0.950 | 855 | 0.978 | 98.931 | 108.360 |
| RF | Expanded | 3 | 0.800 | 855 | 0.837 | 38.125 | 49.677 |
| RF | Expanded | 3 | 0.900 | 855 | 0.929 | 59.839 | 72.111 |
| RF | Expanded | 3 | 0.950 | 855 | 0.973 | 102.596 | 112.109 |
| SARIMAX | CNA-only | 1 | 0.800 | 855 | 0.834 | 31.292 | 42.265 |
| SARIMAX | CNA-only | 1 | 0.900 | 855 | 0.924 | 51.057 | 61.913 |
| SARIMAX | CNA-only | 1 | 0.950 | 855 | 0.979 | 93.845 | 102.438 |
| SARIMAX | CNA-only | 2 | 0.800 | 855 | 0.844 | 34.880 | 45.733 |
| SARIMAX | CNA-only | 2 | 0.900 | 855 | 0.942 | 59.128 | 68.275 |
| SARIMAX | CNA-only | 2 | 0.950 | 855 | 0.973 | 97.289 | 106.252 |
| SARIMAX | CNA-only | 3 | 0.800 | 855 | 0.841 | 34.272 | 45.583 |
| SARIMAX | CNA-only | 3 | 0.900 | 855 | 0.927 | 60.037 | 69.680 |
| SARIMAX | CNA-only | 3 | 0.950 | 855 | 0.971 | 102.242 | 110.249 |
| SARIMAX | Expanded | 1 | 0.800 | 855 | 0.826 | 32.319 | 46.034 |
| SARIMAX | Expanded | 1 | 0.900 | 855 | 0.911 | 51.678 | 67.721 |
| SARIMAX | Expanded | 1 | 0.950 | 855 | 0.970 | 94.917 | 107.754 |
| SARIMAX | Expanded | 2 | 0.800 | 855 | 0.834 | 36.476 | 51.097 |
| SARIMAX | Expanded | 2 | 0.900 | 855 | 0.926 | 59.871 | 74.833 |
| SARIMAX | Expanded | 2 | 0.950 | 855 | 0.970 | 99.790 | 112.744 |
| SARIMAX | Expanded | 3 | 0.800 | 855 | 0.830 | 37.501 | 52.789 |
| SARIMAX | Expanded | 3 | 0.900 | 855 | 0.929 | 62.935 | 77.119 |
| SARIMAX | Expanded | 3 | 0.950 | 855 | 0.972 | 104.687 | 117.610 |

