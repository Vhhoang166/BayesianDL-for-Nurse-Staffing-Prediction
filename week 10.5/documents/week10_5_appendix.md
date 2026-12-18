# Week 10.5 facility appendix

Start with the [main report](week10_5_main_report.html). Here you can check any facility from the heatmaps or case studies. Each facility has four plot groups, so all 11 models are available without putting 11 lines on one panel.

## Choose a facility

- **Small:** [105149](#facility-105149), [105875](#facility-105875), [105886](#facility-105886), [106055](#facility-106055), [106113](#facility-106113)
- **Medium:** [105250](#facility-105250), [105379](#facility-105379), [105578](#facility-105578), [105634](#facility-105634), [105937](#facility-105937)
- **Large:** [105454](#facility-105454), [105631](#facility-105631), [105666](#facility-105666), [105855](#facility-105855), [106093](#facility-106093)


Training shows Jan-Jun fitted H1 values. Validation shows Jul-Sep predictions from that same Jan-Jun fit. Q4 shows saved H1 predictions from the final Jan-Sep refit. The Q4 plots cover Oct 1-Dec 22; their error tables use Oct 10-Dec 22. Vertical scales stay the same across periods within each plot group.

Remember: training is in-sample, validation was used for tuning, and Q4 winners are retrospective.

## Facility 105149

**NORTH HEALTHCARE AND REHABILITATION CENTER (small)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 12.35 | 8.49 | 11.02 |
| Seasonal naive | 21.86 | 8.84 | 12.24 |
| AR(p) | 11.99 | 7.91 | 10.30 |
| SARIMA | 11.81 | 7.49 | 9.85 |
| Ridge | 12.95 | 7.53 | 9.13 |
| Lasso | 12.09 | 7.45 | 9.65 |
| Decision Tree | 8.78 | 7.47 | 11.17 |
| Random Forest | 8.00 | 6.72 | 10.50 |
| Gradient Boosting | 5.66 | 8.95 | 11.09 |
| SVR | 8.96 | 6.23 | 11.10 |
| MLP | 9.08 | 6.55 | 10.86 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=1 | 7.9102 | Not applicable | 203510 |
| Ridge | alpha=100.0 | 7.5263 | Not applicable | 203511 |
| Random Forest | trees=150,depth=4 | 6.7177 | Not applicable | 203512 |
| Gradient Boosting | depth=3,l2=1 | 8.9457 | Not applicable | 203513 |
| SVR | C=1.0,epsilon=0.1 | 6.2273 | Not applicable | 203514 |
| Lasso | alpha=0.1 | 7.4454 | Not applicable | 203515 |
| Decision Tree | depth=3 | 7.4700 | Not applicable | 203516 |
| MLP | hidden=(32,),alpha=0.001,lr=0.001 | 6.5454 | 64.0000 | 203560 |
| SARIMA | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) | 7.4922 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105149: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105149_statistical.png)

*Figure 105149: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105149: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105149_linear_and_kernel.png)

*Figure 105149: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105149: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105149_trees.png)

*Figure 105149: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105149: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105149_neural.png)

*Figure 105149: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105875

**COLONIAL SKILLED NURSING FACILITY LLC (small)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 18.27 | 24.86 | 22.94 |
| Seasonal naive | 20.97 | 24.72 | 23.41 |
| AR(p) | 13.60 | 16.27 | 14.39 |
| SARIMA | 14.43 | 17.14 | 15.26 |
| Ridge | 13.37 | 16.33 | 14.29 |
| Lasso | 13.32 | 16.37 | 14.26 |
| Decision Tree | 13.34 | 18.70 | 16.10 |
| Random Forest | 10.37 | 16.38 | 13.71 |
| Gradient Boosting | 7.22 | 17.86 | 14.50 |
| SVR | 8.00 | 16.16 | 14.66 |
| MLP | 12.09 | 17.17 | 15.15 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=14 | 16.2676 | Not applicable | 203610 |
| Ridge | alpha=10.0 | 16.3293 | Not applicable | 203611 |
| Random Forest | trees=150,depth=4 | 16.3840 | Not applicable | 203612 |
| Gradient Boosting | depth=2,l2=1 | 17.8617 | Not applicable | 203613 |
| SVR | C=1.0,epsilon=0.1 | 16.1603 | Not applicable | 203614 |
| Lasso | alpha=0.001 | 16.3689 | Not applicable | 203615 |
| Decision Tree | depth=3 | 18.7013 | Not applicable | 203616 |
| MLP | hidden=(32, 16),alpha=0.0001,lr=0.001 | 17.1668 | 27.0000 | 203660 |
| SARIMA | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) | 17.1367 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105875: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105875_statistical.png)

*Figure 105875: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105875: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105875_linear_and_kernel.png)

*Figure 105875: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105875: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105875_trees.png)

*Figure 105875: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105875: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105875_neural.png)

*Figure 105875: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105886

**SAVANNAH COVE (small)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 14.49 | 14.58 | 15.30 |
| Seasonal naive | 17.81 | 22.33 | 25.54 |
| AR(p) | 12.44 | 13.78 | 14.86 |
| SARIMA | 12.44 | 13.60 | 15.01 |
| Ridge | 11.36 | 14.36 | 15.08 |
| Lasso | 12.02 | 14.27 | 14.77 |
| Decision Tree | 10.62 | 15.86 | 15.93 |
| Random Forest | 8.56 | 14.33 | 14.98 |
| Gradient Boosting | 6.66 | 14.51 | 15.27 |
| SVR | 7.23 | 15.96 | 16.15 |
| MLP | 11.76 | 14.63 | 16.37 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=1 | 13.7757 | Not applicable | 203710 |
| Ridge | alpha=0.1 | 14.3618 | Not applicable | 203711 |
| Random Forest | trees=150,depth=4 | 14.3310 | Not applicable | 203712 |
| Gradient Boosting | depth=2,l2=1 | 14.5087 | Not applicable | 203713 |
| SVR | C=1.0,epsilon=0.1 | 15.9617 | Not applicable | 203714 |
| Lasso | alpha=0.1 | 14.2737 | Not applicable | 203715 |
| Decision Tree | depth=3 | 15.8618 | Not applicable | 203716 |
| MLP | hidden=(32, 16),alpha=0.0001,lr=0.001 | 14.6339 | 15.0000 | 203760 |
| SARIMA | order=(1, 0, 0);seasonal_order=(1, 0, 0, 7) | 13.6007 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105886: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105886_statistical.png)

*Figure 105886: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105886: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105886_linear_and_kernel.png)

*Figure 105886: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105886: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105886_trees.png)

*Figure 105886: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105886: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105886_neural.png)

*Figure 105886: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 106055

**NORTHWEST FLORIDA COMMUNITY HOSPITAL (SNU) (small)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 30.34 | 23.45 | 24.48 |
| Seasonal naive | 26.22 | 21.90 | 26.29 |
| AR(p) | 15.56 | 16.31 | 19.10 |
| SARIMA | 22.78 | 19.12 | 20.68 |
| Ridge | 17.12 | 15.93 | 18.62 |
| Lasso | 16.80 | 15.91 | 19.40 |
| Decision Tree | 15.60 | 16.64 | 18.84 |
| Random Forest | 8.79 | 17.19 | 18.56 |
| Gradient Boosting | 6.20 | 17.38 | 18.39 |
| SVR | 9.83 | 17.00 | 18.11 |
| MLP | 13.15 | 17.50 | 19.43 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=14 | 16.3059 | Not applicable | 203810 |
| Ridge | alpha=100.0 | 15.9309 | Not applicable | 203811 |
| Random Forest | trees=200,depth=None | 17.1853 | Not applicable | 203812 |
| Gradient Boosting | depth=3,l2=1 | 17.3844 | Not applicable | 203813 |
| SVR | C=1.0,epsilon=0.1 | 17.0010 | Not applicable | 203814 |
| Lasso | alpha=0.1 | 15.9122 | Not applicable | 203815 |
| Decision Tree | depth=3 | 16.6359 | Not applicable | 203816 |
| MLP | hidden=(32, 16),alpha=0.0001,lr=0.001 | 17.4976 | 34.0000 | 203860 |
| SARIMA | order=(1, 0, 0);seasonal_order=(1, 0, 0, 7) | 19.1225 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![106055: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/106055_statistical.png)

*Figure 106055: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106055: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/106055_linear_and_kernel.png)

*Figure 106055: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106055: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/106055_trees.png)

*Figure 106055: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106055: AR(p), Random Forest, MLP](../visualizations/figures/appendix/106055_neural.png)

*Figure 106055: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 106113

**LEE MEMORIAL HOSPITAL SKILLED NURSING UNIT (small)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 15.82 | 17.02 | 15.82 |
| Seasonal naive | 18.05 | 29.08 | 29.76 |
| AR(p) | 12.50 | 16.35 | 12.42 |
| SARIMA | 12.49 | 16.26 | 12.42 |
| Ridge | 12.36 | 16.85 | 15.43 |
| Lasso | 12.32 | 16.78 | 15.14 |
| Decision Tree | 11.47 | 19.50 | 15.50 |
| Random Forest | 6.81 | 17.96 | 15.25 |
| Gradient Boosting | 8.02 | 18.10 | 17.65 |
| SVR | 7.87 | 18.34 | 16.23 |
| MLP | 12.42 | 19.11 | 19.23 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=1 | 16.3487 | Not applicable | 203910 |
| Ridge | alpha=0.1 | 16.8457 | Not applicable | 203911 |
| Random Forest | trees=200,depth=None | 17.9638 | Not applicable | 203912 |
| Gradient Boosting | depth=2,l2=1 | 18.1025 | Not applicable | 203913 |
| SVR | C=1.0,epsilon=0.1 | 18.3416 | Not applicable | 203914 |
| Lasso | alpha=0.01 | 16.7812 | Not applicable | 203915 |
| Decision Tree | depth=3 | 19.5011 | Not applicable | 203916 |
| MLP | hidden=(32,),alpha=0.001,lr=0.001 | 19.1144 | 17.0000 | 203960 |
| SARIMA | order=(1, 0, 0);seasonal_order=(0, 0, 0, 0) | 16.2554 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![106113: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/106113_statistical.png)

*Figure 106113: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106113: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/106113_linear_and_kernel.png)

*Figure 106113: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106113: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/106113_trees.png)

*Figure 106113: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106113: AR(p), Random Forest, MLP](../visualizations/figures/appendix/106113_neural.png)

*Figure 106113: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105250

**SUNRISE POINT HEALTH AND REHABILITATION CENTER (medium)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 8.42 | 9.94 | 8.74 |
| Seasonal naive | 9.38 | 13.85 | 10.58 |
| AR(p) | 6.70 | 9.32 | 6.87 |
| SARIMA | 6.78 | 8.97 | 7.89 |
| Ridge | 6.69 | 9.35 | 6.93 |
| Lasso | 6.69 | 9.36 | 6.93 |
| Decision Tree | 4.24 | 16.69 | 8.28 |
| Random Forest | 4.83 | 15.52 | 7.57 |
| Gradient Boosting | 3.80 | 15.39 | 7.56 |
| SVR | 4.40 | 21.93 | 6.72 |
| MLP | 6.00 | 9.37 | 7.44 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=14 | 9.3186 | Not applicable | 203010 |
| Ridge | alpha=0.1 | 9.3507 | Not applicable | 203011 |
| Random Forest | trees=150,depth=4 | 15.5226 | Not applicable | 203012 |
| Gradient Boosting | depth=2,l2=1 | 15.3930 | Not applicable | 203013 |
| SVR | C=1.0,epsilon=0.1 | 21.9266 | Not applicable | 203014 |
| Lasso | alpha=0.001 | 9.3592 | Not applicable | 203015 |
| Decision Tree | depth=5 | 16.6914 | Not applicable | 203016 |
| MLP | hidden=(32,),alpha=0.001,lr=0.001 | 9.3686 | 50.0000 | 203060 |
| SARIMA | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) | 8.9742 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105250: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105250_statistical.png)

*Figure 105250: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105250: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105250_linear_and_kernel.png)

*Figure 105250: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105250: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105250_trees.png)

*Figure 105250: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105250: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105250_neural.png)

*Figure 105250: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105379

**KISSIMMEE HEALTH AND REHABILITATION CENTER (medium)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 2.53 | 3.96 | 3.84 |
| Seasonal naive | 3.40 | 3.94 | 3.91 |
| AR(p) | 2.20 | 3.17 | 3.64 |
| SARIMA | 2.17 | 3.16 | 3.63 |
| Ridge | 2.22 | 3.00 | 3.91 |
| Lasso | 2.48 | 2.87 | 4.11 |
| Decision Tree | 1.98 | 3.24 | 4.32 |
| Random Forest | 1.72 | 3.02 | 3.97 |
| Gradient Boosting | 1.32 | 3.24 | 4.08 |
| SVR | 1.45 | 2.91 | 4.08 |
| MLP | 2.37 | 3.32 | 4.04 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=1 | 3.1685 | Not applicable | 203110 |
| Ridge | alpha=100.0 | 2.9972 | Not applicable | 203111 |
| Random Forest | trees=150,depth=4 | 3.0222 | Not applicable | 203112 |
| Gradient Boosting | depth=2,l2=1 | 3.2439 | Not applicable | 203113 |
| SVR | C=1.0,epsilon=0.1 | 2.9058 | Not applicable | 203114 |
| Lasso | alpha=1.0 | 2.8675 | Not applicable | 203115 |
| Decision Tree | depth=3 | 3.2433 | Not applicable | 203116 |
| MLP | hidden=(32, 16),alpha=0.0001,lr=0.001 | 3.3174 | 10.0000 | 203160 |
| SARIMA | order=(1, 0, 0);seasonal_order=(0, 0, 0, 0) | 3.1560 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105379: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105379_statistical.png)

*Figure 105379: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105379: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105379_linear_and_kernel.png)

*Figure 105379: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105379: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105379_trees.png)

*Figure 105379: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105379: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105379_neural.png)

*Figure 105379: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105578

**ASPIRE AT THE SEA - HARBOR BEACH (medium)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 7.52 | 5.29 | 7.01 |
| Seasonal naive | 7.52 | 6.16 | 7.67 |
| AR(p) | 5.57 | 4.24 | 5.64 |
| SARIMA | 5.53 | 4.19 | 5.49 |
| Ridge | 5.21 | 4.07 | 5.92 |
| Lasso | 5.21 | 4.07 | 5.92 |
| Decision Tree | 4.44 | 4.33 | 7.07 |
| Random Forest | 4.03 | 4.44 | 5.65 |
| Gradient Boosting | 1.75 | 4.57 | 5.80 |
| SVR | 3.13 | 4.23 | 6.03 |
| MLP | 4.93 | 4.08 | 6.04 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=7 | 4.2362 | Not applicable | 203210 |
| Ridge | alpha=0.1 | 4.0705 | Not applicable | 203211 |
| Random Forest | trees=150,depth=4 | 4.4449 | Not applicable | 203212 |
| Gradient Boosting | depth=3,l2=1 | 4.5739 | Not applicable | 203213 |
| SVR | C=1.0,epsilon=0.1 | 4.2343 | Not applicable | 203214 |
| Lasso | alpha=0.001 | 4.0727 | Not applicable | 203215 |
| Decision Tree | depth=3 | 4.3347 | Not applicable | 203216 |
| MLP | hidden=(32,),alpha=0.001,lr=0.001 | 4.0821 | 40.0000 | 203260 |
| SARIMA | order=(1, 0, 0);seasonal_order=(1, 0, 0, 7) | 4.1931 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105578: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105578_statistical.png)

*Figure 105578: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105578: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105578_linear_and_kernel.png)

*Figure 105578: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105578: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105578_trees.png)

*Figure 105578: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105578: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105578_neural.png)

*Figure 105578: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105634

**GULFSIDE HEALTH AND REHABILITATION CENTER (medium)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 6.94 | 8.39 | 8.17 |
| Seasonal naive | 8.34 | 8.91 | 12.56 |
| AR(p) | 5.60 | 6.99 | 6.52 |
| SARIMA | 5.57 | 6.84 | 7.12 |
| Ridge | 5.45 | 7.23 | 7.49 |
| Lasso | 5.63 | 7.07 | 7.06 |
| Decision Tree | 4.79 | 8.67 | 8.04 |
| Random Forest | 2.81 | 7.26 | 7.36 |
| Gradient Boosting | 3.17 | 7.79 | 7.03 |
| SVR | 3.48 | 7.82 | 7.46 |
| MLP | 5.02 | 7.32 | 7.44 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=1 | 6.9923 | Not applicable | 203310 |
| Ridge | alpha=100.0 | 7.2293 | Not applicable | 203311 |
| Random Forest | trees=200,depth=None | 7.2560 | Not applicable | 203312 |
| Gradient Boosting | depth=2,l2=1 | 7.7880 | Not applicable | 203313 |
| SVR | C=1.0,epsilon=0.1 | 7.8201 | Not applicable | 203314 |
| Lasso | alpha=0.1 | 7.0724 | Not applicable | 203315 |
| Decision Tree | depth=3 | 8.6739 | Not applicable | 203316 |
| MLP | hidden=(32, 16),alpha=0.0001,lr=0.001 | 7.3174 | 18.0000 | 203360 |
| SARIMA | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) | 6.8385 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105634: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105634_statistical.png)

*Figure 105634: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105634: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105634_linear_and_kernel.png)

*Figure 105634: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105634: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105634_trees.png)

*Figure 105634: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105634: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105634_neural.png)

*Figure 105634: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105937

**BLUE PALMS HEALTH AND REHABILITATION CENTER OF DEL (medium)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 12.02 | 9.35 | 11.22 |
| Seasonal naive | 15.43 | 10.66 | 11.22 |
| AR(p) | 9.87 | 9.36 | 8.82 |
| SARIMA | 10.05 | 9.79 | 9.06 |
| Ridge | 9.70 | 9.71 | 8.41 |
| Lasso | 9.69 | 9.72 | 8.42 |
| Decision Tree | 7.03 | 15.89 | 10.59 |
| Random Forest | 7.46 | 13.01 | 8.98 |
| Gradient Boosting | 6.07 | 11.70 | 9.10 |
| SVR | 1.55 | 11.21 | 13.28 |
| MLP | 17.13 | 10.23 | 8.79 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=7 | 9.3551 | Not applicable | 203410 |
| Ridge | alpha=0.1 | 9.7120 | Not applicable | 203411 |
| Random Forest | trees=150,depth=4 | 13.0082 | Not applicable | 203412 |
| Gradient Boosting | depth=2,l2=1 | 11.6963 | Not applicable | 203413 |
| SVR | C=100.0,epsilon=0.1 | 11.2136 | Not applicable | 203414 |
| Lasso | alpha=0.001 | 9.7194 | Not applicable | 203415 |
| Decision Tree | depth=5 | 15.8856 | Not applicable | 203416 |
| MLP | hidden=(32, 16),alpha=0.0001,lr=0.001 | 10.2299 | 1.0000 | 203460 |
| SARIMA | order=(1, 0, 1);seasonal_order=(0, 0, 0, 0) | 9.7862 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105937: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105937_statistical.png)

*Figure 105937: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105937: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105937_linear_and_kernel.png)

*Figure 105937: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105937: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105937_trees.png)

*Figure 105937: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105937: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105937_neural.png)

*Figure 105937: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105454

**CREEKSIDE HEALTH AND REHABILITATION CENTER (large)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 3.44 | 3.38 | 2.37 |
| Seasonal naive | 3.35 | 3.13 | 3.43 |
| AR(p) | 2.55 | 2.56 | 2.54 |
| SARIMA | 2.67 | 2.57 | 2.59 |
| Ridge | 2.48 | 2.57 | 2.44 |
| Lasso | 2.44 | 2.60 | 2.42 |
| Decision Tree | 2.28 | 3.13 | 2.56 |
| Random Forest | 1.76 | 2.67 | 2.49 |
| Gradient Boosting | 1.30 | 2.90 | 2.56 |
| SVR | 1.48 | 2.68 | 2.60 |
| MLP | 2.53 | 2.64 | 2.60 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=7 | 2.5590 | Not applicable | 202510 |
| Ridge | alpha=100.0 | 2.5701 | Not applicable | 202511 |
| Random Forest | trees=150,depth=4 | 2.6709 | Not applicable | 202512 |
| Gradient Boosting | depth=2,l2=1 | 2.9015 | Not applicable | 202513 |
| SVR | C=1.0,epsilon=0.1 | 2.6781 | Not applicable | 202514 |
| Lasso | alpha=0.01 | 2.5954 | Not applicable | 202515 |
| Decision Tree | depth=3 | 3.1292 | Not applicable | 202516 |
| MLP | hidden=(32,),alpha=0.001,lr=0.001 | 2.6437 | 16.0000 | 202560 |
| SARIMA | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) | 2.5681 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105454: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105454_statistical.png)

*Figure 105454: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105454: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105454_linear_and_kernel.png)

*Figure 105454: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105454: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105454_trees.png)

*Figure 105454: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105454: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105454_neural.png)

*Figure 105454: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105631

**ASPIRE AT BIG BEND (large)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 8.54 | 17.75 | 8.83 |
| Seasonal naive | 10.90 | 23.21 | 11.55 |
| AR(p) | 6.81 | 14.80 | 9.33 |
| SARIMA | 7.18 | 15.48 | 7.91 |
| Ridge | 6.73 | 15.18 | 9.37 |
| Lasso | 6.71 | 15.24 | 9.49 |
| Decision Tree | 5.93 | 21.62 | 11.57 |
| Random Forest | 3.67 | 22.86 | 9.58 |
| Gradient Boosting | 3.99 | 21.58 | 10.55 |
| SVR | 4.43 | 22.89 | 7.16 |
| MLP | 6.71 | 15.27 | 11.10 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=14 | 14.8006 | Not applicable | 202610 |
| Ridge | alpha=10.0 | 15.1833 | Not applicable | 202611 |
| Random Forest | trees=200,depth=None | 22.8613 | Not applicable | 202612 |
| Gradient Boosting | depth=2,l2=1 | 21.5764 | Not applicable | 202613 |
| SVR | C=1.0,epsilon=0.1 | 22.8897 | Not applicable | 202614 |
| Lasso | alpha=0.001 | 15.2438 | Not applicable | 202615 |
| Decision Tree | depth=3 | 21.6182 | Not applicable | 202616 |
| MLP | hidden=(32,),alpha=0.001,lr=0.001 | 15.2714 | 24.0000 | 202660 |
| SARIMA | order=(1, 0, 1);seasonal_order=(1, 0, 1, 7) | 15.4833 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105631: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105631_statistical.png)

*Figure 105631: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105631: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105631_linear_and_kernel.png)

*Figure 105631: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105631: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105631_trees.png)

*Figure 105631: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105631: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105631_neural.png)

*Figure 105631: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105666

**LANIER REHABILITATION CENTER (large)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 7.32 | 9.10 | 8.40 |
| Seasonal naive | 7.90 | 8.60 | 7.81 |
| AR(p) | 5.71 | 7.05 | 6.36 |
| SARIMA | 5.73 | 7.13 | 6.52 |
| Ridge | 5.62 | 7.09 | 6.17 |
| Lasso | 5.72 | 7.14 | 6.41 |
| Decision Tree | 5.01 | 7.00 | 6.21 |
| Random Forest | 2.76 | 6.90 | 6.32 |
| Gradient Boosting | 1.88 | 7.07 | 6.74 |
| SVR | 3.12 | 6.97 | 6.44 |
| MLP | 4.08 | 7.14 | 6.96 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=7 | 7.0512 | Not applicable | 202710 |
| Ridge | alpha=100.0 | 7.0886 | Not applicable | 202711 |
| Random Forest | trees=200,depth=None | 6.9043 | Not applicable | 202712 |
| Gradient Boosting | depth=3,l2=1 | 7.0708 | Not applicable | 202713 |
| SVR | C=1.0,epsilon=0.1 | 6.9688 | Not applicable | 202714 |
| Lasso | alpha=0.1 | 7.1381 | Not applicable | 202715 |
| Decision Tree | depth=3 | 6.9969 | Not applicable | 202716 |
| MLP | hidden=(32, 16),alpha=0.0001,lr=0.001 | 7.1379 | 38.0000 | 202760 |
| SARIMA | order=(1, 0, 1);seasonal_order=(0, 0, 0, 0) | 7.1252 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105666: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105666_statistical.png)

*Figure 105666: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105666: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105666_linear_and_kernel.png)

*Figure 105666: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105666: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105666_trees.png)

*Figure 105666: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105666: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105666_neural.png)

*Figure 105666: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 105855

**RULEME CENTER (large)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 3.81 | 2.26 | 2.70 |
| Seasonal naive | 4.01 | 2.64 | 3.20 |
| AR(p) | 2.84 | 2.12 | 2.34 |
| SARIMA | 2.83 | 2.09 | 2.33 |
| Ridge | 2.71 | 2.22 | 2.32 |
| Lasso | 2.70 | 2.22 | 2.32 |
| Decision Tree | 2.56 | 2.48 | 2.59 |
| Random Forest | 2.08 | 2.30 | 2.40 |
| Gradient Boosting | 1.44 | 2.39 | 2.76 |
| SVR | 1.70 | 2.25 | 2.37 |
| MLP | 3.38 | 2.21 | 2.53 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=1 | 2.1155 | Not applicable | 202810 |
| Ridge | alpha=10.0 | 2.2224 | Not applicable | 202811 |
| Random Forest | trees=150,depth=4 | 2.3012 | Not applicable | 202812 |
| Gradient Boosting | depth=2,l2=1 | 2.3938 | Not applicable | 202813 |
| SVR | C=1.0,epsilon=0.1 | 2.2498 | Not applicable | 202814 |
| Lasso | alpha=0.01 | 2.2215 | Not applicable | 202815 |
| Decision Tree | depth=3 | 2.4809 | Not applicable | 202816 |
| MLP | hidden=(32,),alpha=0.001,lr=0.001 | 2.2081 | 4.0000 | 202860 |
| SARIMA | order=(2, 0, 0);seasonal_order=(0, 0, 0, 0) | 2.0909 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![105855: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/105855_statistical.png)

*Figure 105855: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105855: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/105855_linear_and_kernel.png)

*Figure 105855: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105855: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/105855_trees.png)

*Figure 105855: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![105855: AR(p), Random Forest, MLP](../visualizations/figures/appendix/105855_neural.png)

*Figure 105855: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

## Facility 106093

**LUXE AT LUTZ REHABILITATION CENTER (THE) (large)**

[Back to the facility list](#choose-a-facility).

### H1 errors

MAE in CNA minutes per resident-day.

| Model | Training | Validation | Q4 |
| --- | --- | --- | --- |
| Persistence | 8.69 | 9.48 | 6.31 |
| Seasonal naive | 8.72 | 10.60 | 6.44 |
| AR(p) | 6.56 | 7.54 | 5.68 |
| SARIMA | 6.93 | 7.38 | 6.95 |
| Ridge | 6.42 | 7.53 | 5.62 |
| Lasso | 6.62 | 7.67 | 6.15 |
| Decision Tree | 5.69 | 9.09 | 5.68 |
| Random Forest | 3.35 | 7.85 | 6.05 |
| Gradient Boosting | 2.43 | 8.28 | 6.26 |
| SVR | 3.71 | 8.39 | 5.51 |
| MLP | 6.22 | 7.77 | 5.76 |

### Chosen settings

| Model | Chosen setting | Validation MAE | MLP epochs | Seed |
| --- | --- | --- | --- | --- |
| AR(p) | lags=7 | 7.5384 | Not applicable | 202910 |
| Ridge | alpha=100.0 | 7.5271 | Not applicable | 202911 |
| Random Forest | trees=200,depth=None | 7.8507 | Not applicable | 202912 |
| Gradient Boosting | depth=3,l2=1 | 8.2828 | Not applicable | 202913 |
| SVR | C=1.0,epsilon=0.1 | 8.3913 | Not applicable | 202914 |
| Lasso | alpha=0.1 | 7.6687 | Not applicable | 202915 |
| Decision Tree | depth=3 | 9.0929 | Not applicable | 202916 |
| MLP | hidden=(32,),alpha=0.001,lr=0.001 | 7.7667 | 16.0000 | 202960 |
| SARIMA | order=(1, 0, 0);seasonal_order=(1, 0, 0, 7) | 7.3772 | Not applicable | 202410 |

Persistence and seasonal naive have no fitted parameters or tuning.

![106093: Persistence, Seasonal naive, AR(p), SARIMA](../visualizations/figures/appendix/106093_statistical.png)

*Figure 106093: Persistence, Seasonal naive, AR(p), SARIMA. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106093: AR(p), Ridge, Lasso, SVR](../visualizations/figures/appendix/106093_linear_and_kernel.png)

*Figure 106093: AR(p), Ridge, Lasso, SVR. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106093: AR(p), Decision Tree, Random Forest, Gradient Boosting](../visualizations/figures/appendix/106093_trees.png)

*Figure 106093: AR(p), Decision Tree, Random Forest, Gradient Boosting. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

![106093: AR(p), Random Forest, MLP](../visualizations/figures/appendix/106093_neural.png)

*Figure 106093: AR(p), Random Forest, MLP. Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.*

[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).

