# Target-level details

All results below use the same 15 targets. Navigation stays within this document.

## Targets

[105149](#target-105149); [105875](#target-105875); [105886](#target-105886); [106055](#target-106055); [106113](#target-106113); [105250](#target-105250); [105379](#target-105379); [105578](#target-105578); [105634](#target-105634); [105937](#target-105937); [105454](#target-105454); [105631](#target-105631); [105666](#target-105666); [105855](#target-105855); [106093](#target-106093)

## Target and peer map

| Target | Size group | Cluster | Eligible peers | Used peers |
| --- | --- | --- | --- | --- |
| 105149 | small | 22 | 22 | 105426 |
| 105875 | small | 5 | 7 | 105433; 105317 |
| 105886 | small | 11 | 19 | 105377; 105725 |
| 106055 | small | 23 | 58 | 105237 |
| 106113 | small | 10 | 2 | 106013 |
| 105250 | medium | 18 | 85 | 105613; 105812 |
| 105379 | medium | 7 | 27 | 105762 |
| 105578 | medium | 20 | 86 | 105728; 105269 |
| 105634 | medium | 19 | 82 | 105588; 105710 |
| 105937 | medium | 23 | 58 | 106139; 105852 |
| 105454 | large | 19 | 82 | 105328; 105302 |
| 105631 | large | 15 | 17 | 106028; 106080 |
| 105666 | large | 18 | 85 | 105577; 105555 |
| 105855 | large | 20 | 86 | 105299; 105132 |
| 106093 | large | 24 | 44 | 105581 |

## All target gains at H1, H2 and H3

![Positive cells favor Sharing; negative cells favor Local. Zero is zero gain, not perfect forecasting. Each row is an evaluation target; C is its training-based cluster label.](../visualizations/figures/02_target_horizon_gains.png)

*Positive cells favor Sharing; negative cells favor Local. Zero is zero gain, not perfect forecasting. Each row is an evaluation target; C is its training-based cluster label.*
## A peer-history example chosen on Q3

Target 105886 had the largest Q3 gain. This is a development-selected illustration, not the best Q4 case.

| Peer | Facility name | Cluster | Training distance |
| --- | --- | --- | --- |
| 105377 | LONGWOOD HEALTH AND REHABILITATION CENTER | 11 | 0.1070 |
| 105725 | ELON MANOR NURSING AND REHABILITATION CENTER | 11 | 0.1094 |

![January-June target and peer histories, smoothed over seven days for display. Clustering uses daily observations, not these smoothed curves.](../visualizations/figures/04_target_and_peers.png)

*January-June target and peer histories, smoothed over seven days for display. Clustering uses daily observations, not these smoothed curves.*
## Validation gate: all target decisions

| target | q3_decision | local_q3_mae | sharing_q3_mae | q3_gain | q4_h1_gain | q4_outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 105149 | Keep local | 7.0244 | 7.2048 | -0.1804 | -0.6185 | Sharing worse |
| 105875 | Use sharing | 16.2548 | 16.0993 | 0.1554 | -0.2270 | Sharing worse |
| 105886 | Use sharing | 13.7768 | 13.4547 | 0.3222 | -0.1181 | Sharing worse |
| 106055 | Use sharing | 15.6890 | 15.5368 | 0.1522 | 0.9880 | Sharing better |
| 106113 | Use sharing | 16.3499 | 16.3249 | 0.0251 | 0.1877 | Sharing better |
| 105250 | Keep local | 9.3198 | 9.6674 | -0.3476 | 0.2730 | Sharing better |
| 105379 | Use sharing | 3.0007 | 2.9497 | 0.0509 | -0.0491 | Sharing worse |
| 105578 | Keep local | 4.0714 | 4.1978 | -0.1264 | 0.0279 | Sharing better |
| 105634 | Use sharing | 6.9892 | 6.9854 | 0.0039 | -0.0032 | Sharing worse |
| 105937 | Keep local | 9.3562 | 9.8171 | -0.4608 | 0.0963 | Sharing better |
| 105454 | Use sharing | 2.5590 | 2.5131 | 0.0459 | -0.0225 | Sharing worse |
| 105631 | Use sharing | 14.8019 | 14.7639 | 0.0380 | -0.5161 | Sharing worse |
| 105666 | Keep local | 7.0512 | 7.5051 | -0.4539 | 0.0925 | Sharing better |
| 105855 | Use sharing | 2.1156 | 2.0514 | 0.0641 | -0.0302 | Sharing worse |
| 106093 | Keep local | 7.2362 | 7.4047 | -0.1685 | -0.3146 | Sharing worse |

## Individual 90% intervals at H2 and H3

![All 15 targets at H2, using the same 90% level and 57 assessment days. The coverage line marks 90%; width and MIS are in CNA minutes per resident-day.](../visualizations/figures/07_interval_targets_h2.png)

*All 15 targets at H2, using the same 90% level and 57 assessment days. The coverage line marks 90%; width and MIS are in CNA minutes per resident-day.*
![All 15 targets at H3, using the same 90% level and 57 assessment days. The coverage line marks 90%; width and MIS are in CNA minutes per resident-day.](../visualizations/figures/07_interval_targets_h3.png)

*All 15 targets at H3, using the same 90% level and 57 assessment days. The coverage line marks 90%; width and MIS are in CNA minutes per resident-day.*
## Formulas behind the comparison

$$z_{i,t}=\frac{y_{i,t}-\bar y_i}{s_i},\quad N(d_{ij})=\frac{d_{ij}-d_{min}}{d_{max}-d_{min}}$$

$$\bar y^{(w)}_{i,t}=\frac{1}{w}\sum_{a=0}^{w-1}y_{i,t-a},\quad w\in\{7,14\}$$

$$s^{(7)}_{i,t}=\sqrt{\frac{1}{7}\sum_{a=0}^{6}(y_{i,t-a}-\bar y^{(7)}_{i,t})^2}$$

$$r^{(7)}_{i,t}=\max_{0\leq a<7}y_{i,t-a}-\min_{0\leq a<7}y_{i,t-a}$$

$$X_d^*=\frac{X_d-\mu_X}{\sigma_X},\quad y_d^*=\frac{y_d-\mu_y}{\sigma_y}$$

$$(\hat b,\hat\beta)=\mathrm{arg\,min}_{b,\beta}\left\{\sum_{d\in\mathcal{F}}(y_d^*-b-\beta^T X_d^*)^2+\lambda_i\Vert\beta\Vert_2^2\right\}$$

$$\mathrm{MAE}^{m}_{i,h}=\frac{1}{88}\sum_{d\in\mathcal{T}}|y_{i,d}-\hat y^m_{i,d\mid d-h}|,\quad \mathrm{MAE}^{m}_{h}=\frac{1}{15}\sum_{i=1}^{15}\mathrm{MAE}^{m}_{i,h}$$

$$\mathrm{MAPE}^{m}_{i,h}=\frac{100}{|\mathcal{T}_i^+|}\sum_{d\in\mathcal{T}_i^+}\frac{|y_{i,d}-\hat y^m_{i,d\mid d-h}|}{y_{i,d}},\quad \mathcal{T}_i^+=\{d:y_{i,d}>1\}$$

$$r^m_{i,h,d}=|y_{i,d}-\hat y^m_{i,d\mid d-h}|,\quad d\in\mathcal{C}=\{\mathrm{Oct\ 3},\ldots,\mathrm{Oct\ 31}\}$$

$$q^m_{i,h}(1-\alpha)=r^m_{i,h,(\lceil30(1-\alpha)\rceil)},\quad q(0.90)=r_{(27)}$$

$$\mathrm{Coverage}=\frac{1}{n}\sum_{d=1}^{n}\mathbf{1}\{L_d\leq y_d\leq U_d\},\quad \mathrm{Width}=\frac{1}{n}\sum_{d=1}^{n}(U_d-L_d)$$

$$\mathrm{IS}_{\alpha,d}=U_d-L_d+\frac{2}{\alpha}(L_d-y_d)\mathbf{1}\{y_d<L_d\}+\frac{2}{\alpha}(y_d-U_d)\mathbf{1}\{y_d>U_d\}$$

$$\mathrm{MIS}_{\alpha}=\frac{1}{n}\sum_{d=1}^{n}\mathrm{IS}_{\alpha,d}$$


All distance scaling and model standardization use the declared fitting period only. Metric comparisons use matched target dates; October calibrates intervals, not model settings.

## Target 105149

Size group: small. Training cluster: 22. Eligible peers: 22.

Target inputs held fixed: cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7. Ridge alpha: 100.0. Selected peers: 105426. Peer recipe: lag1. Validation gate uses sharing: False.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 13.520 | 7.024 | 8.993 |
| Sharing | 12.184 | 7.205 | 9.611 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.9925 | 9.6110 | 8.9925 | -0.6185 | -6.8779 |
| 2 | 9.6345 | 10.8257 | 9.6345 | -1.1913 | -12.3645 |
| 3 | 9.7490 | 11.2473 | 9.7490 | -1.4983 | -15.3687 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105149_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105149 | Local | 1 | 0.800 | 57 | 0.912 | 38.665 | 42.513 |
| 105149 | Local | 1 | 0.900 | 57 | 0.982 | 55.804 | 55.816 |
| 105149 | Local | 1 | 0.950 | 57 | 1.000 | 75.635 | 75.635 |
| 105149 | Local | 2 | 0.800 | 57 | 0.912 | 38.379 | 43.350 |
| 105149 | Local | 2 | 0.900 | 57 | 0.982 | 58.604 | 61.009 |
| 105149 | Local | 2 | 0.950 | 57 | 0.982 | 71.049 | 71.493 |
| 105149 | Local | 3 | 0.800 | 57 | 0.930 | 38.183 | 42.695 |
| 105149 | Local | 3 | 0.900 | 57 | 0.982 | 64.676 | 64.840 |
| 105149 | Local | 3 | 0.950 | 57 | 1.000 | 88.542 | 88.542 |
| 105149 | Sharing | 1 | 0.800 | 57 | 0.912 | 33.345 | 39.376 |
| 105149 | Sharing | 1 | 0.900 | 57 | 1.000 | 55.467 | 55.467 |
| 105149 | Sharing | 1 | 0.950 | 57 | 1.000 | 98.946 | 98.946 |
| 105149 | Sharing | 2 | 0.800 | 57 | 0.965 | 47.008 | 49.740 |
| 105149 | Sharing | 2 | 0.900 | 57 | 1.000 | 81.498 | 81.498 |
| 105149 | Sharing | 2 | 0.950 | 57 | 1.000 | 110.766 | 110.766 |
| 105149 | Sharing | 3 | 0.800 | 57 | 0.965 | 45.407 | 48.920 |
| 105149 | Sharing | 3 | 0.900 | 57 | 1.000 | 80.471 | 80.471 |
| 105149 | Sharing | 3 | 0.950 | 57 | 1.000 | 124.063 | 124.063 |
| 105149 | Validation gate | 1 | 0.800 | 57 | 0.912 | 38.665 | 42.513 |
| 105149 | Validation gate | 1 | 0.900 | 57 | 0.982 | 55.804 | 55.816 |
| 105149 | Validation gate | 1 | 0.950 | 57 | 1.000 | 75.635 | 75.635 |
| 105149 | Validation gate | 2 | 0.800 | 57 | 0.912 | 38.379 | 43.350 |
| 105149 | Validation gate | 2 | 0.900 | 57 | 0.982 | 58.604 | 61.009 |
| 105149 | Validation gate | 2 | 0.950 | 57 | 0.982 | 71.049 | 71.493 |
| 105149 | Validation gate | 3 | 0.800 | 57 | 0.930 | 38.183 | 42.695 |
| 105149 | Validation gate | 3 | 0.900 | 57 | 0.982 | 64.676 | 64.840 |
| 105149 | Validation gate | 3 | 0.950 | 57 | 1.000 | 88.542 | 88.542 |

[Back to target list](#targets)

## Target 105875

Size group: small. Training cluster: 5. Eligible peers: 7.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7. Ridge alpha: 10.0. Selected peers: 105433, 105317. Peer recipe: lag1. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 13.347 | 16.255 | 14.439 |
| Sharing | 13.059 | 16.099 | 14.666 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 14.4387 | 14.6657 | 14.6657 | -0.2270 | -1.5725 |
| 2 | 14.5205 | 15.3294 | 15.3294 | -0.8090 | -5.5713 |
| 3 | 14.8129 | 15.7757 | 15.7757 | -0.9628 | -6.4996 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105875_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105875 | Local | 1 | 0.800 | 57 | 0.877 | 58.190 | 65.086 |
| 105875 | Local | 1 | 0.900 | 57 | 0.947 | 69.429 | 75.523 |
| 105875 | Local | 1 | 0.950 | 57 | 0.947 | 71.844 | 81.491 |
| 105875 | Local | 2 | 0.800 | 57 | 0.930 | 61.576 | 65.711 |
| 105875 | Local | 2 | 0.900 | 57 | 0.982 | 70.270 | 74.841 |
| 105875 | Local | 2 | 0.950 | 57 | 0.982 | 81.603 | 86.769 |
| 105875 | Local | 3 | 0.800 | 57 | 0.860 | 54.789 | 63.511 |
| 105875 | Local | 3 | 0.900 | 57 | 0.982 | 71.497 | 76.752 |
| 105875 | Local | 3 | 0.950 | 57 | 0.982 | 81.606 | 88.568 |
| 105875 | Sharing | 1 | 0.800 | 57 | 0.895 | 57.831 | 63.567 |
| 105875 | Sharing | 1 | 0.900 | 57 | 0.947 | 67.049 | 71.715 |
| 105875 | Sharing | 1 | 0.950 | 57 | 0.982 | 78.669 | 83.682 |
| 105875 | Sharing | 2 | 0.800 | 57 | 0.860 | 51.272 | 63.374 |
| 105875 | Sharing | 2 | 0.900 | 57 | 0.982 | 83.419 | 86.058 |
| 105875 | Sharing | 2 | 0.950 | 57 | 0.982 | 93.894 | 95.496 |
| 105875 | Sharing | 3 | 0.800 | 57 | 0.912 | 59.604 | 65.626 |
| 105875 | Sharing | 3 | 0.900 | 57 | 0.982 | 71.083 | 76.564 |
| 105875 | Sharing | 3 | 0.950 | 57 | 0.982 | 98.196 | 99.645 |
| 105875 | Validation gate | 1 | 0.800 | 57 | 0.895 | 57.831 | 63.567 |
| 105875 | Validation gate | 1 | 0.900 | 57 | 0.947 | 67.049 | 71.715 |
| 105875 | Validation gate | 1 | 0.950 | 57 | 0.982 | 78.669 | 83.682 |
| 105875 | Validation gate | 2 | 0.800 | 57 | 0.860 | 51.272 | 63.374 |
| 105875 | Validation gate | 2 | 0.900 | 57 | 0.982 | 83.419 | 86.058 |
| 105875 | Validation gate | 2 | 0.950 | 57 | 0.982 | 93.894 | 95.496 |
| 105875 | Validation gate | 3 | 0.800 | 57 | 0.912 | 59.604 | 65.626 |
| 105875 | Validation gate | 3 | 0.900 | 57 | 0.982 | 71.083 | 76.564 |
| 105875 | Validation gate | 3 | 0.950 | 57 | 0.982 | 98.196 | 99.645 |

[Back to target list](#targets)

## Target 105886

Size group: small. Training cluster: 11. Eligible peers: 19.

Target inputs held fixed: cna_lag1. Ridge alpha: 0.1. Selected peers: 105377, 105725. Peer recipe: lag1_mean7. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 12.438 | 13.777 | 16.072 |
| Sharing | 12.153 | 13.455 | 16.190 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 16.0716 | 16.1897 | 16.1897 | -0.1181 | -0.7346 |
| 2 | 18.5920 | 18.7359 | 18.7359 | -0.1439 | -0.7739 |
| 3 | 19.1946 | 19.3741 | 19.3741 | -0.1795 | -0.9352 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105886_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105886 | Local | 1 | 0.800 | 57 | 0.842 | 50.669 | 85.353 |
| 105886 | Local | 1 | 0.900 | 57 | 0.930 | 70.928 | 118.795 |
| 105886 | Local | 1 | 0.950 | 57 | 0.947 | 81.877 | 163.469 |
| 105886 | Local | 2 | 0.800 | 57 | 0.877 | 63.110 | 92.121 |
| 105886 | Local | 2 | 0.900 | 57 | 0.930 | 89.345 | 122.787 |
| 105886 | Local | 2 | 0.950 | 57 | 0.965 | 97.782 | 156.830 |
| 105886 | Local | 3 | 0.800 | 57 | 0.895 | 61.722 | 90.189 |
| 105886 | Local | 3 | 0.900 | 57 | 0.947 | 85.340 | 124.995 |
| 105886 | Local | 3 | 0.950 | 57 | 0.965 | 119.879 | 169.738 |
| 105886 | Sharing | 1 | 0.800 | 57 | 0.842 | 49.299 | 83.214 |
| 105886 | Sharing | 1 | 0.900 | 57 | 0.947 | 76.709 | 119.490 |
| 105886 | Sharing | 1 | 0.950 | 57 | 0.947 | 84.773 | 161.847 |
| 105886 | Sharing | 2 | 0.800 | 57 | 0.912 | 66.201 | 91.368 |
| 105886 | Sharing | 2 | 0.900 | 57 | 0.947 | 94.767 | 123.661 |
| 105886 | Sharing | 2 | 0.950 | 57 | 0.965 | 105.409 | 155.247 |
| 105886 | Sharing | 3 | 0.800 | 57 | 0.895 | 65.955 | 90.153 |
| 105886 | Sharing | 3 | 0.900 | 57 | 0.947 | 87.309 | 123.733 |
| 105886 | Sharing | 3 | 0.950 | 57 | 0.965 | 124.942 | 169.198 |
| 105886 | Validation gate | 1 | 0.800 | 57 | 0.842 | 49.299 | 83.214 |
| 105886 | Validation gate | 1 | 0.900 | 57 | 0.947 | 76.709 | 119.490 |
| 105886 | Validation gate | 1 | 0.950 | 57 | 0.947 | 84.773 | 161.847 |
| 105886 | Validation gate | 2 | 0.800 | 57 | 0.912 | 66.201 | 91.368 |
| 105886 | Validation gate | 2 | 0.900 | 57 | 0.947 | 94.767 | 123.661 |
| 105886 | Validation gate | 2 | 0.950 | 57 | 0.965 | 105.409 | 155.247 |
| 105886 | Validation gate | 3 | 0.800 | 57 | 0.895 | 65.955 | 90.153 |
| 105886 | Validation gate | 3 | 0.900 | 57 | 0.947 | 87.309 | 123.733 |
| 105886 | Validation gate | 3 | 0.950 | 57 | 0.965 | 124.942 | 169.198 |

[Back to target list](#targets)

## Target 106055

Size group: small. Training cluster: 23. Eligible peers: 58.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14. Ridge alpha: 100.0. Selected peers: 105237. Peer recipe: lag1. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 17.114 | 15.689 | 18.564 |
| Sharing | 16.938 | 15.537 | 17.576 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 18.5643 | 17.5763 | 17.5763 | 0.9880 | 5.3219 |
| 2 | 18.8983 | 18.2012 | 18.2012 | 0.6971 | 3.6888 |
| 3 | 18.7329 | 18.4900 | 18.4900 | 0.2429 | 1.2968 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/106055_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 106055 | Local | 1 | 0.800 | 57 | 0.579 | 44.706 | 97.493 |
| 106055 | Local | 1 | 0.900 | 57 | 0.789 | 62.307 | 110.646 |
| 106055 | Local | 1 | 0.950 | 57 | 0.965 | 101.653 | 110.748 |
| 106055 | Local | 2 | 0.800 | 57 | 0.632 | 47.396 | 97.956 |
| 106055 | Local | 2 | 0.900 | 57 | 0.807 | 67.556 | 112.343 |
| 106055 | Local | 2 | 0.950 | 57 | 0.947 | 108.422 | 118.574 |
| 106055 | Local | 3 | 0.800 | 57 | 0.614 | 44.269 | 99.598 |
| 106055 | Local | 3 | 0.900 | 57 | 0.789 | 65.269 | 110.625 |
| 106055 | Local | 3 | 0.950 | 57 | 0.965 | 110.844 | 119.541 |
| 106055 | Sharing | 1 | 0.800 | 57 | 0.614 | 42.161 | 98.092 |
| 106055 | Sharing | 1 | 0.900 | 57 | 0.719 | 54.835 | 123.885 |
| 106055 | Sharing | 1 | 0.950 | 57 | 0.947 | 96.886 | 109.573 |
| 106055 | Sharing | 2 | 0.800 | 57 | 0.684 | 50.638 | 94.014 |
| 106055 | Sharing | 2 | 0.900 | 57 | 0.737 | 60.162 | 118.090 |
| 106055 | Sharing | 2 | 0.950 | 57 | 0.947 | 104.886 | 116.274 |
| 106055 | Sharing | 3 | 0.800 | 57 | 0.649 | 51.526 | 90.536 |
| 106055 | Sharing | 3 | 0.900 | 57 | 0.719 | 59.421 | 112.235 |
| 106055 | Sharing | 3 | 0.950 | 57 | 0.982 | 105.646 | 112.412 |
| 106055 | Validation gate | 1 | 0.800 | 57 | 0.614 | 42.161 | 98.092 |
| 106055 | Validation gate | 1 | 0.900 | 57 | 0.719 | 54.835 | 123.885 |
| 106055 | Validation gate | 1 | 0.950 | 57 | 0.947 | 96.886 | 109.573 |
| 106055 | Validation gate | 2 | 0.800 | 57 | 0.684 | 50.638 | 94.014 |
| 106055 | Validation gate | 2 | 0.900 | 57 | 0.737 | 60.162 | 118.090 |
| 106055 | Validation gate | 2 | 0.950 | 57 | 0.947 | 104.886 | 116.274 |
| 106055 | Validation gate | 3 | 0.800 | 57 | 0.649 | 51.526 | 90.536 |
| 106055 | Validation gate | 3 | 0.900 | 57 | 0.719 | 59.421 | 112.235 |
| 106055 | Validation gate | 3 | 0.950 | 57 | 0.982 | 105.646 | 112.412 |

[Back to target list](#targets)

## Target 106113

Size group: small. Training cluster: 10. Eligible peers: 2.

Target inputs held fixed: cna_lag1. Ridge alpha: 0.1. Selected peers: 106013. Peer recipe: lag1. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 12.504 | 16.350 | 16.869 |
| Sharing | 12.519 | 16.325 | 16.682 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 16.8694 | 16.6817 | 16.6817 | 0.1877 | 1.1127 |
| 2 | 19.9454 | 19.6231 | 19.6231 | 0.3223 | 1.6158 |
| 3 | 20.4859 | 20.3638 | 20.3638 | 0.1221 | 0.5960 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/106113_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 106113 | Local | 1 | 0.800 | 57 | 0.825 | 45.842 | 65.127 |
| 106113 | Local | 1 | 0.900 | 57 | 1.000 | 217.457 | 217.457 |
| 106113 | Local | 1 | 0.950 | 57 | 1.000 | 485.167 | 485.167 |
| 106113 | Local | 2 | 0.800 | 57 | 0.772 | 42.892 | 74.039 |
| 106113 | Local | 2 | 0.900 | 57 | 1.000 | 261.228 | 261.228 |
| 106113 | Local | 2 | 0.950 | 57 | 1.000 | 533.404 | 533.404 |
| 106113 | Local | 3 | 0.800 | 57 | 0.895 | 58.067 | 76.570 |
| 106113 | Local | 3 | 0.900 | 57 | 1.000 | 262.705 | 262.705 |
| 106113 | Local | 3 | 0.950 | 57 | 1.000 | 543.394 | 543.394 |
| 106113 | Sharing | 1 | 0.800 | 57 | 0.877 | 49.074 | 64.735 |
| 106113 | Sharing | 1 | 0.900 | 57 | 1.000 | 220.402 | 220.402 |
| 106113 | Sharing | 1 | 0.950 | 57 | 1.000 | 484.814 | 484.814 |
| 106113 | Sharing | 2 | 0.800 | 57 | 0.772 | 38.287 | 69.937 |
| 106113 | Sharing | 2 | 0.900 | 57 | 1.000 | 260.867 | 260.867 |
| 106113 | Sharing | 2 | 0.950 | 57 | 1.000 | 531.933 | 531.933 |
| 106113 | Sharing | 3 | 0.800 | 57 | 0.930 | 64.001 | 77.029 |
| 106113 | Sharing | 3 | 0.900 | 57 | 1.000 | 266.818 | 266.818 |
| 106113 | Sharing | 3 | 0.950 | 57 | 1.000 | 539.204 | 539.204 |
| 106113 | Validation gate | 1 | 0.800 | 57 | 0.877 | 49.074 | 64.735 |
| 106113 | Validation gate | 1 | 0.900 | 57 | 1.000 | 220.402 | 220.402 |
| 106113 | Validation gate | 1 | 0.950 | 57 | 1.000 | 484.814 | 484.814 |
| 106113 | Validation gate | 2 | 0.800 | 57 | 0.772 | 38.287 | 69.937 |
| 106113 | Validation gate | 2 | 0.900 | 57 | 1.000 | 260.867 | 260.867 |
| 106113 | Validation gate | 2 | 0.950 | 57 | 1.000 | 531.933 | 531.933 |
| 106113 | Validation gate | 3 | 0.800 | 57 | 0.930 | 64.001 | 77.029 |
| 106113 | Validation gate | 3 | 0.900 | 57 | 1.000 | 266.818 | 266.818 |
| 106113 | Validation gate | 3 | 0.950 | 57 | 1.000 | 539.204 | 539.204 |

[Back to target list](#targets)

## Target 105250

Size group: medium. Training cluster: 18. Eligible peers: 85.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14. Ridge alpha: 0.1. Selected peers: 105613, 105812. Peer recipe: lag1_mean7. Validation gate uses sharing: False.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 6.703 | 9.320 | 7.388 |
| Sharing | 6.416 | 9.667 | 7.115 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 7.3876 | 7.1146 | 7.3876 | 0.2730 | 3.6950 |
| 2 | 8.2079 | 7.5615 | 8.2079 | 0.6463 | 7.8743 |
| 3 | 8.1935 | 7.7061 | 8.1935 | 0.4874 | 5.9482 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105250_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105250 | Local | 1 | 0.800 | 57 | 0.789 | 25.184 | 33.516 |
| 105250 | Local | 1 | 0.900 | 57 | 0.842 | 29.790 | 37.932 |
| 105250 | Local | 1 | 0.950 | 57 | 1.000 | 80.201 | 80.201 |
| 105250 | Local | 2 | 0.800 | 57 | 0.789 | 26.136 | 34.596 |
| 105250 | Local | 2 | 0.900 | 57 | 0.965 | 35.077 | 39.948 |
| 105250 | Local | 2 | 0.950 | 57 | 1.000 | 75.834 | 75.834 |
| 105250 | Local | 3 | 0.800 | 57 | 0.807 | 27.854 | 36.250 |
| 105250 | Local | 3 | 0.900 | 57 | 0.860 | 33.264 | 41.697 |
| 105250 | Local | 3 | 0.950 | 57 | 1.000 | 96.177 | 96.177 |
| 105250 | Sharing | 1 | 0.800 | 57 | 0.825 | 24.654 | 30.979 |
| 105250 | Sharing | 1 | 0.900 | 57 | 0.877 | 28.244 | 35.575 |
| 105250 | Sharing | 1 | 0.950 | 57 | 1.000 | 77.036 | 77.036 |
| 105250 | Sharing | 2 | 0.800 | 57 | 0.772 | 24.533 | 32.710 |
| 105250 | Sharing | 2 | 0.900 | 57 | 0.895 | 29.994 | 36.836 |
| 105250 | Sharing | 2 | 0.950 | 57 | 1.000 | 65.325 | 65.325 |
| 105250 | Sharing | 3 | 0.800 | 57 | 0.807 | 25.724 | 33.091 |
| 105250 | Sharing | 3 | 0.900 | 57 | 0.930 | 34.101 | 39.530 |
| 105250 | Sharing | 3 | 0.950 | 57 | 1.000 | 76.943 | 76.943 |
| 105250 | Validation gate | 1 | 0.800 | 57 | 0.789 | 25.184 | 33.516 |
| 105250 | Validation gate | 1 | 0.900 | 57 | 0.842 | 29.790 | 37.932 |
| 105250 | Validation gate | 1 | 0.950 | 57 | 1.000 | 80.201 | 80.201 |
| 105250 | Validation gate | 2 | 0.800 | 57 | 0.789 | 26.136 | 34.596 |
| 105250 | Validation gate | 2 | 0.900 | 57 | 0.965 | 35.077 | 39.948 |
| 105250 | Validation gate | 2 | 0.950 | 57 | 1.000 | 75.834 | 75.834 |
| 105250 | Validation gate | 3 | 0.800 | 57 | 0.807 | 27.854 | 36.250 |
| 105250 | Validation gate | 3 | 0.900 | 57 | 0.860 | 33.264 | 41.697 |
| 105250 | Validation gate | 3 | 0.950 | 57 | 1.000 | 96.177 | 96.177 |

[Back to target list](#targets)

## Target 105379

Size group: medium. Training cluster: 7. Eligible peers: 27.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7. Ridge alpha: 100.0. Selected peers: 105762. Peer recipe: lag1. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 2.208 | 3.001 | 3.939 |
| Sharing | 2.150 | 2.950 | 3.988 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.9392 | 3.9883 | 3.9883 | -0.0491 | -1.2457 |
| 2 | 4.2600 | 4.3250 | 4.3250 | -0.0650 | -1.5258 |
| 3 | 4.2897 | 4.3285 | 4.3285 | -0.0388 | -0.9042 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105379_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105379 | Local | 1 | 0.800 | 57 | 0.632 | 8.707 | 21.491 |
| 105379 | Local | 1 | 0.900 | 57 | 0.825 | 13.309 | 28.250 |
| 105379 | Local | 1 | 0.950 | 57 | 0.965 | 22.717 | 35.864 |
| 105379 | Local | 2 | 0.800 | 57 | 0.789 | 12.145 | 22.124 |
| 105379 | Local | 2 | 0.900 | 57 | 0.895 | 15.107 | 29.831 |
| 105379 | Local | 2 | 0.950 | 57 | 0.947 | 22.004 | 39.068 |
| 105379 | Local | 3 | 0.800 | 57 | 0.789 | 12.120 | 22.431 |
| 105379 | Local | 3 | 0.900 | 57 | 0.860 | 15.081 | 30.364 |
| 105379 | Local | 3 | 0.950 | 57 | 0.930 | 21.985 | 39.308 |
| 105379 | Sharing | 1 | 0.800 | 57 | 0.667 | 8.879 | 21.326 |
| 105379 | Sharing | 1 | 0.900 | 57 | 0.877 | 14.258 | 27.878 |
| 105379 | Sharing | 1 | 0.950 | 57 | 0.965 | 22.580 | 35.865 |
| 105379 | Sharing | 2 | 0.800 | 57 | 0.772 | 11.793 | 22.133 |
| 105379 | Sharing | 2 | 0.900 | 57 | 0.895 | 15.742 | 29.739 |
| 105379 | Sharing | 2 | 0.950 | 57 | 0.930 | 21.747 | 39.352 |
| 105379 | Sharing | 3 | 0.800 | 57 | 0.754 | 11.697 | 22.373 |
| 105379 | Sharing | 3 | 0.900 | 57 | 0.860 | 15.072 | 30.296 |
| 105379 | Sharing | 3 | 0.950 | 57 | 0.930 | 21.859 | 39.291 |
| 105379 | Validation gate | 1 | 0.800 | 57 | 0.667 | 8.879 | 21.326 |
| 105379 | Validation gate | 1 | 0.900 | 57 | 0.877 | 14.258 | 27.878 |
| 105379 | Validation gate | 1 | 0.950 | 57 | 0.965 | 22.580 | 35.865 |
| 105379 | Validation gate | 2 | 0.800 | 57 | 0.772 | 11.793 | 22.133 |
| 105379 | Validation gate | 2 | 0.900 | 57 | 0.895 | 15.742 | 29.739 |
| 105379 | Validation gate | 2 | 0.950 | 57 | 0.930 | 21.747 | 39.352 |
| 105379 | Validation gate | 3 | 0.800 | 57 | 0.754 | 11.697 | 22.373 |
| 105379 | Validation gate | 3 | 0.900 | 57 | 0.860 | 15.072 | 30.296 |
| 105379 | Validation gate | 3 | 0.950 | 57 | 0.930 | 21.859 | 39.291 |

[Back to target list](#targets)

## Target 105578

Size group: medium. Training cluster: 20. Eligible peers: 86.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14, cna_mean7, cna_mean14, cna_std7, cna_range7. Ridge alpha: 0.1. Selected peers: 105728, 105269. Peer recipe: lag1_mean7. Validation gate uses sharing: False.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 5.223 | 4.071 | 5.967 |
| Sharing | 5.251 | 4.198 | 5.939 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 5.9670 | 5.9391 | 5.9670 | 0.0279 | 0.4672 |
| 2 | 5.8458 | 5.7945 | 5.8458 | 0.0513 | 0.8781 |
| 3 | 5.8589 | 5.8198 | 5.8589 | 0.0391 | 0.6680 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105578_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105578 | Local | 1 | 0.800 | 57 | 0.772 | 17.126 | 26.249 |
| 105578 | Local | 1 | 0.900 | 57 | 0.895 | 21.565 | 32.308 |
| 105578 | Local | 1 | 0.950 | 57 | 0.947 | 35.061 | 41.012 |
| 105578 | Local | 2 | 0.800 | 57 | 0.754 | 16.625 | 26.712 |
| 105578 | Local | 2 | 0.900 | 57 | 0.930 | 23.013 | 33.059 |
| 105578 | Local | 2 | 0.950 | 57 | 0.965 | 36.191 | 42.632 |
| 105578 | Local | 3 | 0.800 | 57 | 0.772 | 17.363 | 26.854 |
| 105578 | Local | 3 | 0.900 | 57 | 0.877 | 20.918 | 33.569 |
| 105578 | Local | 3 | 0.950 | 57 | 0.965 | 36.098 | 43.328 |
| 105578 | Sharing | 1 | 0.800 | 57 | 0.754 | 16.269 | 26.377 |
| 105578 | Sharing | 1 | 0.900 | 57 | 0.842 | 19.585 | 32.865 |
| 105578 | Sharing | 1 | 0.950 | 57 | 0.947 | 34.991 | 40.579 |
| 105578 | Sharing | 2 | 0.800 | 57 | 0.772 | 17.008 | 26.528 |
| 105578 | Sharing | 2 | 0.900 | 57 | 0.877 | 20.801 | 32.456 |
| 105578 | Sharing | 2 | 0.950 | 57 | 0.965 | 36.203 | 42.304 |
| 105578 | Sharing | 3 | 0.800 | 57 | 0.807 | 18.063 | 26.690 |
| 105578 | Sharing | 3 | 0.900 | 57 | 0.860 | 20.718 | 33.273 |
| 105578 | Sharing | 3 | 0.950 | 57 | 0.965 | 36.085 | 42.798 |
| 105578 | Validation gate | 1 | 0.800 | 57 | 0.772 | 17.126 | 26.249 |
| 105578 | Validation gate | 1 | 0.900 | 57 | 0.895 | 21.565 | 32.308 |
| 105578 | Validation gate | 1 | 0.950 | 57 | 0.947 | 35.061 | 41.012 |
| 105578 | Validation gate | 2 | 0.800 | 57 | 0.754 | 16.625 | 26.712 |
| 105578 | Validation gate | 2 | 0.900 | 57 | 0.930 | 23.013 | 33.059 |
| 105578 | Validation gate | 2 | 0.950 | 57 | 0.965 | 36.191 | 42.632 |
| 105578 | Validation gate | 3 | 0.800 | 57 | 0.772 | 17.363 | 26.854 |
| 105578 | Validation gate | 3 | 0.900 | 57 | 0.877 | 20.918 | 33.569 |
| 105578 | Validation gate | 3 | 0.950 | 57 | 0.965 | 36.098 | 43.328 |

[Back to target list](#targets)

## Target 105634

Size group: medium. Training cluster: 19. Eligible peers: 82.

Target inputs held fixed: cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7. Ridge alpha: 10.0. Selected peers: 105588, 105710. Peer recipe: lag1. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 5.599 | 6.989 | 7.862 |
| Sharing | 5.598 | 6.985 | 7.865 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 7.8616 | 7.8648 | 7.8648 | -0.0032 | -0.0401 |
| 2 | 9.0058 | 9.0046 | 9.0046 | 0.0012 | 0.0135 |
| 3 | 9.0257 | 9.0944 | 9.0944 | -0.0686 | -0.7606 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105634_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105634 | Local | 1 | 0.800 | 57 | 1.000 | 38.466 | 38.466 |
| 105634 | Local | 1 | 0.900 | 57 | 1.000 | 43.817 | 43.817 |
| 105634 | Local | 1 | 0.950 | 57 | 1.000 | 166.033 | 166.033 |
| 105634 | Local | 2 | 0.800 | 57 | 0.982 | 38.628 | 39.471 |
| 105634 | Local | 2 | 0.900 | 57 | 1.000 | 59.719 | 59.719 |
| 105634 | Local | 2 | 0.950 | 57 | 1.000 | 179.920 | 179.920 |
| 105634 | Local | 3 | 0.800 | 57 | 0.982 | 37.188 | 37.828 |
| 105634 | Local | 3 | 0.900 | 57 | 1.000 | 63.125 | 63.125 |
| 105634 | Local | 3 | 0.950 | 57 | 1.000 | 173.871 | 173.871 |
| 105634 | Sharing | 1 | 0.800 | 57 | 1.000 | 38.584 | 38.584 |
| 105634 | Sharing | 1 | 0.900 | 57 | 1.000 | 43.488 | 43.488 |
| 105634 | Sharing | 1 | 0.950 | 57 | 1.000 | 164.386 | 164.386 |
| 105634 | Sharing | 2 | 0.800 | 57 | 0.982 | 37.329 | 38.155 |
| 105634 | Sharing | 2 | 0.900 | 57 | 1.000 | 59.326 | 59.326 |
| 105634 | Sharing | 2 | 0.950 | 57 | 1.000 | 179.643 | 179.643 |
| 105634 | Sharing | 3 | 0.800 | 57 | 0.982 | 35.817 | 36.688 |
| 105634 | Sharing | 3 | 0.900 | 57 | 1.000 | 64.281 | 64.281 |
| 105634 | Sharing | 3 | 0.950 | 57 | 1.000 | 174.853 | 174.853 |
| 105634 | Validation gate | 1 | 0.800 | 57 | 1.000 | 38.584 | 38.584 |
| 105634 | Validation gate | 1 | 0.900 | 57 | 1.000 | 43.488 | 43.488 |
| 105634 | Validation gate | 1 | 0.950 | 57 | 1.000 | 164.386 | 164.386 |
| 105634 | Validation gate | 2 | 0.800 | 57 | 0.982 | 37.329 | 38.155 |
| 105634 | Validation gate | 2 | 0.900 | 57 | 1.000 | 59.326 | 59.326 |
| 105634 | Validation gate | 2 | 0.950 | 57 | 1.000 | 179.643 | 179.643 |
| 105634 | Validation gate | 3 | 0.800 | 57 | 0.982 | 35.817 | 36.688 |
| 105634 | Validation gate | 3 | 0.900 | 57 | 1.000 | 64.281 | 64.281 |
| 105634 | Validation gate | 3 | 0.950 | 57 | 1.000 | 174.853 | 174.853 |

[Back to target list](#targets)

## Target 105937

Size group: medium. Training cluster: 23. Eligible peers: 58.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7. Ridge alpha: 0.1. Selected peers: 106139, 105852. Peer recipe: lag1. Validation gate uses sharing: False.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 9.872 | 9.356 | 8.908 |
| Sharing | 9.827 | 9.817 | 8.812 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.9081 | 8.8118 | 8.9081 | 0.0963 | 1.0815 |
| 2 | 8.9510 | 8.8004 | 8.9510 | 0.1506 | 1.6822 |
| 3 | 8.9241 | 8.6001 | 8.9241 | 0.3240 | 3.6302 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105937_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105937 | Local | 1 | 0.800 | 57 | 0.877 | 30.696 | 38.379 |
| 105937 | Local | 1 | 0.900 | 57 | 0.930 | 40.763 | 47.433 |
| 105937 | Local | 1 | 0.950 | 57 | 0.982 | 55.102 | 56.461 |
| 105937 | Local | 2 | 0.800 | 57 | 0.860 | 35.054 | 41.831 |
| 105937 | Local | 2 | 0.900 | 57 | 0.930 | 38.374 | 47.985 |
| 105937 | Local | 2 | 0.950 | 57 | 0.947 | 45.785 | 56.317 |
| 105937 | Local | 3 | 0.800 | 57 | 0.842 | 33.631 | 40.294 |
| 105937 | Local | 3 | 0.900 | 57 | 0.877 | 37.019 | 45.291 |
| 105937 | Local | 3 | 0.950 | 57 | 0.947 | 40.205 | 50.594 |
| 105937 | Sharing | 1 | 0.800 | 57 | 0.877 | 28.501 | 37.644 |
| 105937 | Sharing | 1 | 0.900 | 57 | 0.930 | 36.804 | 47.147 |
| 105937 | Sharing | 1 | 0.950 | 57 | 0.965 | 53.668 | 55.286 |
| 105937 | Sharing | 2 | 0.800 | 57 | 0.860 | 32.562 | 41.312 |
| 105937 | Sharing | 2 | 0.900 | 57 | 0.947 | 44.844 | 51.154 |
| 105937 | Sharing | 2 | 0.950 | 57 | 0.947 | 46.638 | 57.369 |
| 105937 | Sharing | 3 | 0.800 | 57 | 0.825 | 31.039 | 40.076 |
| 105937 | Sharing | 3 | 0.900 | 57 | 0.860 | 35.143 | 46.798 |
| 105937 | Sharing | 3 | 0.950 | 57 | 0.877 | 36.315 | 56.560 |
| 105937 | Validation gate | 1 | 0.800 | 57 | 0.877 | 30.696 | 38.379 |
| 105937 | Validation gate | 1 | 0.900 | 57 | 0.930 | 40.763 | 47.433 |
| 105937 | Validation gate | 1 | 0.950 | 57 | 0.982 | 55.102 | 56.461 |
| 105937 | Validation gate | 2 | 0.800 | 57 | 0.860 | 35.054 | 41.831 |
| 105937 | Validation gate | 2 | 0.900 | 57 | 0.930 | 38.374 | 47.985 |
| 105937 | Validation gate | 2 | 0.950 | 57 | 0.947 | 45.785 | 56.317 |
| 105937 | Validation gate | 3 | 0.800 | 57 | 0.842 | 33.631 | 40.294 |
| 105937 | Validation gate | 3 | 0.900 | 57 | 0.877 | 37.019 | 45.291 |
| 105937 | Validation gate | 3 | 0.950 | 57 | 0.947 | 40.205 | 50.594 |

[Back to target list](#targets)

## Target 105454

Size group: large. Training cluster: 19. Eligible peers: 82.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7. Ridge alpha: 0.1. Selected peers: 105328, 105302. Peer recipe: lag1. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 2.545 | 2.559 | 2.612 |
| Sharing | 2.504 | 2.513 | 2.635 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.6125 | 2.6350 | 2.6350 | -0.0225 | -0.8630 |
| 2 | 2.8064 | 2.7136 | 2.7136 | 0.0928 | 3.3064 |
| 3 | 2.8162 | 2.6889 | 2.6889 | 0.1274 | 4.5221 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105454_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105454 | Local | 1 | 0.800 | 57 | 0.947 | 10.833 | 11.076 |
| 105454 | Local | 1 | 0.900 | 57 | 0.965 | 12.003 | 12.050 |
| 105454 | Local | 1 | 0.950 | 57 | 1.000 | 16.057 | 16.057 |
| 105454 | Local | 2 | 0.800 | 57 | 0.982 | 11.491 | 11.529 |
| 105454 | Local | 2 | 0.900 | 57 | 1.000 | 12.544 | 12.544 |
| 105454 | Local | 2 | 0.950 | 57 | 1.000 | 15.901 | 15.901 |
| 105454 | Local | 3 | 0.800 | 57 | 0.982 | 11.753 | 11.785 |
| 105454 | Local | 3 | 0.900 | 57 | 1.000 | 12.756 | 12.756 |
| 105454 | Local | 3 | 0.950 | 57 | 1.000 | 15.816 | 15.816 |
| 105454 | Sharing | 1 | 0.800 | 57 | 0.930 | 10.264 | 10.716 |
| 105454 | Sharing | 1 | 0.900 | 57 | 1.000 | 14.160 | 14.160 |
| 105454 | Sharing | 1 | 0.950 | 57 | 1.000 | 17.525 | 17.525 |
| 105454 | Sharing | 2 | 0.800 | 57 | 0.842 | 9.163 | 10.182 |
| 105454 | Sharing | 2 | 0.900 | 57 | 1.000 | 12.065 | 12.065 |
| 105454 | Sharing | 2 | 0.950 | 57 | 1.000 | 18.791 | 18.791 |
| 105454 | Sharing | 3 | 0.800 | 57 | 0.807 | 8.699 | 10.113 |
| 105454 | Sharing | 3 | 0.900 | 57 | 0.982 | 12.347 | 12.438 |
| 105454 | Sharing | 3 | 0.950 | 57 | 1.000 | 15.996 | 15.996 |
| 105454 | Validation gate | 1 | 0.800 | 57 | 0.930 | 10.264 | 10.716 |
| 105454 | Validation gate | 1 | 0.900 | 57 | 1.000 | 14.160 | 14.160 |
| 105454 | Validation gate | 1 | 0.950 | 57 | 1.000 | 17.525 | 17.525 |
| 105454 | Validation gate | 2 | 0.800 | 57 | 0.842 | 9.163 | 10.182 |
| 105454 | Validation gate | 2 | 0.900 | 57 | 1.000 | 12.065 | 12.065 |
| 105454 | Validation gate | 2 | 0.950 | 57 | 1.000 | 18.791 | 18.791 |
| 105454 | Validation gate | 3 | 0.800 | 57 | 0.807 | 8.699 | 10.113 |
| 105454 | Validation gate | 3 | 0.900 | 57 | 0.982 | 12.347 | 12.438 |
| 105454 | Validation gate | 3 | 0.950 | 57 | 1.000 | 15.996 | 15.996 |

[Back to target list](#targets)

## Target 105631

Size group: large. Training cluster: 15. Eligible peers: 17.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7, cna_lag8, cna_lag9, cna_lag10, cna_lag11, cna_lag12, cna_lag13, cna_lag14. Ridge alpha: 0.1. Selected peers: 106028, 106080. Peer recipe: lag1. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 6.814 | 14.802 | 11.019 |
| Sharing | 6.623 | 14.764 | 11.535 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 11.0194 | 11.5355 | 11.5355 | -0.5161 | -4.6835 |
| 2 | 13.2340 | 13.2444 | 13.2444 | -0.0104 | -0.0788 |
| 3 | 12.3434 | 12.1837 | 12.1837 | 0.1597 | 1.2937 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105631_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105631 | Local | 1 | 0.800 | 57 | 0.947 | 48.196 | 51.846 |
| 105631 | Local | 1 | 0.900 | 57 | 1.000 | 76.109 | 76.109 |
| 105631 | Local | 1 | 0.950 | 57 | 1.000 | 112.982 | 112.982 |
| 105631 | Local | 2 | 0.800 | 57 | 0.965 | 65.889 | 66.689 |
| 105631 | Local | 2 | 0.900 | 57 | 1.000 | 81.584 | 81.584 |
| 105631 | Local | 2 | 0.950 | 57 | 1.000 | 106.126 | 106.126 |
| 105631 | Local | 3 | 0.800 | 57 | 0.982 | 65.895 | 66.675 |
| 105631 | Local | 3 | 0.900 | 57 | 0.982 | 70.855 | 71.544 |
| 105631 | Local | 3 | 0.950 | 57 | 1.000 | 106.607 | 106.607 |
| 105631 | Sharing | 1 | 0.800 | 57 | 0.947 | 46.116 | 50.479 |
| 105631 | Sharing | 1 | 0.900 | 57 | 1.000 | 85.512 | 85.512 |
| 105631 | Sharing | 1 | 0.950 | 57 | 1.000 | 105.065 | 105.065 |
| 105631 | Sharing | 2 | 0.800 | 57 | 0.982 | 71.363 | 71.484 |
| 105631 | Sharing | 2 | 0.900 | 57 | 1.000 | 83.629 | 83.629 |
| 105631 | Sharing | 2 | 0.950 | 57 | 1.000 | 104.887 | 104.887 |
| 105631 | Sharing | 3 | 0.800 | 57 | 0.982 | 64.878 | 66.448 |
| 105631 | Sharing | 3 | 0.900 | 57 | 1.000 | 85.356 | 85.356 |
| 105631 | Sharing | 3 | 0.950 | 57 | 1.000 | 110.122 | 110.122 |
| 105631 | Validation gate | 1 | 0.800 | 57 | 0.947 | 46.116 | 50.479 |
| 105631 | Validation gate | 1 | 0.900 | 57 | 1.000 | 85.512 | 85.512 |
| 105631 | Validation gate | 1 | 0.950 | 57 | 1.000 | 105.065 | 105.065 |
| 105631 | Validation gate | 2 | 0.800 | 57 | 0.982 | 71.363 | 71.484 |
| 105631 | Validation gate | 2 | 0.900 | 57 | 1.000 | 83.629 | 83.629 |
| 105631 | Validation gate | 2 | 0.950 | 57 | 1.000 | 104.887 | 104.887 |
| 105631 | Validation gate | 3 | 0.800 | 57 | 0.982 | 64.878 | 66.448 |
| 105631 | Validation gate | 3 | 0.900 | 57 | 1.000 | 85.356 | 85.356 |
| 105631 | Validation gate | 3 | 0.950 | 57 | 1.000 | 110.122 | 110.122 |

[Back to target list](#targets)

## Target 105666

Size group: large. Training cluster: 18. Eligible peers: 85.

Target inputs held fixed: cna_lag1, cna_lag2, cna_lag3, cna_lag4, cna_lag5, cna_lag6, cna_lag7. Ridge alpha: 0.1. Selected peers: 105577, 105555. Peer recipe: lag1_mean7. Validation gate uses sharing: False.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 5.711 | 7.051 | 6.602 |
| Sharing | 5.433 | 7.505 | 6.509 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 6.6019 | 6.5094 | 6.6019 | 0.0925 | 1.4007 |
| 2 | 6.5160 | 6.5179 | 6.5160 | -0.0019 | -0.0286 |
| 3 | 6.4011 | 6.7747 | 6.4011 | -0.3737 | -5.8379 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105666_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105666 | Local | 1 | 0.800 | 57 | 0.754 | 19.957 | 26.821 |
| 105666 | Local | 1 | 0.900 | 57 | 0.912 | 26.240 | 30.186 |
| 105666 | Local | 1 | 0.950 | 57 | 1.000 | 34.551 | 34.551 |
| 105666 | Local | 2 | 0.800 | 57 | 0.807 | 20.945 | 26.832 |
| 105666 | Local | 2 | 0.900 | 57 | 0.912 | 25.221 | 29.961 |
| 105666 | Local | 2 | 0.950 | 57 | 1.000 | 36.461 | 36.461 |
| 105666 | Local | 3 | 0.800 | 57 | 0.807 | 21.076 | 28.107 |
| 105666 | Local | 3 | 0.900 | 57 | 0.842 | 25.946 | 31.468 |
| 105666 | Local | 3 | 0.950 | 57 | 0.982 | 34.503 | 34.954 |
| 105666 | Sharing | 1 | 0.800 | 57 | 0.737 | 19.194 | 27.808 |
| 105666 | Sharing | 1 | 0.900 | 57 | 0.912 | 25.444 | 31.305 |
| 105666 | Sharing | 1 | 0.950 | 57 | 0.965 | 32.386 | 34.482 |
| 105666 | Sharing | 2 | 0.800 | 57 | 0.754 | 18.604 | 27.157 |
| 105666 | Sharing | 2 | 0.900 | 57 | 0.947 | 28.482 | 32.756 |
| 105666 | Sharing | 2 | 0.950 | 57 | 1.000 | 39.009 | 39.009 |
| 105666 | Sharing | 3 | 0.800 | 57 | 0.807 | 21.540 | 29.093 |
| 105666 | Sharing | 3 | 0.900 | 57 | 0.860 | 25.310 | 34.607 |
| 105666 | Sharing | 3 | 0.950 | 57 | 0.982 | 40.537 | 41.840 |
| 105666 | Validation gate | 1 | 0.800 | 57 | 0.754 | 19.957 | 26.821 |
| 105666 | Validation gate | 1 | 0.900 | 57 | 0.912 | 26.240 | 30.186 |
| 105666 | Validation gate | 1 | 0.950 | 57 | 1.000 | 34.551 | 34.551 |
| 105666 | Validation gate | 2 | 0.800 | 57 | 0.807 | 20.945 | 26.832 |
| 105666 | Validation gate | 2 | 0.900 | 57 | 0.912 | 25.221 | 29.961 |
| 105666 | Validation gate | 2 | 0.950 | 57 | 1.000 | 36.461 | 36.461 |
| 105666 | Validation gate | 3 | 0.800 | 57 | 0.807 | 21.076 | 28.107 |
| 105666 | Validation gate | 3 | 0.900 | 57 | 0.842 | 25.946 | 31.468 |
| 105666 | Validation gate | 3 | 0.950 | 57 | 0.982 | 34.503 | 34.954 |

[Back to target list](#targets)

## Target 105855

Size group: large. Training cluster: 20. Eligible peers: 86.

Target inputs held fixed: cna_lag1. Ridge alpha: 0.1. Selected peers: 105299, 105132. Peer recipe: lag1_mean7. Validation gate uses sharing: True.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 2.835 | 2.116 | 2.300 |
| Sharing | 2.761 | 2.051 | 2.330 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.2999 | 2.3301 | 2.3301 | -0.0302 | -1.3114 |
| 2 | 2.3180 | 2.3562 | 2.3562 | -0.0382 | -1.6494 |
| 3 | 2.3260 | 2.3715 | 2.3715 | -0.0455 | -1.9545 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/105855_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105855 | Local | 1 | 0.800 | 57 | 0.789 | 6.724 | 8.682 |
| 105855 | Local | 1 | 0.900 | 57 | 1.000 | 15.880 | 15.880 |
| 105855 | Local | 1 | 0.950 | 57 | 1.000 | 20.789 | 20.789 |
| 105855 | Local | 2 | 0.800 | 57 | 0.754 | 6.182 | 9.296 |
| 105855 | Local | 2 | 0.900 | 57 | 1.000 | 16.031 | 16.031 |
| 105855 | Local | 2 | 0.950 | 57 | 1.000 | 22.680 | 22.680 |
| 105855 | Local | 3 | 0.800 | 57 | 0.754 | 6.139 | 9.319 |
| 105855 | Local | 3 | 0.900 | 57 | 1.000 | 15.904 | 15.904 |
| 105855 | Local | 3 | 0.950 | 57 | 1.000 | 23.154 | 23.154 |
| 105855 | Sharing | 1 | 0.800 | 57 | 0.895 | 8.258 | 8.895 |
| 105855 | Sharing | 1 | 0.900 | 57 | 1.000 | 14.025 | 14.025 |
| 105855 | Sharing | 1 | 0.950 | 57 | 1.000 | 20.649 | 20.649 |
| 105855 | Sharing | 2 | 0.800 | 57 | 0.912 | 8.320 | 9.017 |
| 105855 | Sharing | 2 | 0.900 | 57 | 1.000 | 13.755 | 13.755 |
| 105855 | Sharing | 2 | 0.950 | 57 | 1.000 | 22.413 | 22.413 |
| 105855 | Sharing | 3 | 0.800 | 57 | 0.825 | 7.799 | 8.876 |
| 105855 | Sharing | 3 | 0.900 | 57 | 1.000 | 13.691 | 13.691 |
| 105855 | Sharing | 3 | 0.950 | 57 | 1.000 | 22.803 | 22.803 |
| 105855 | Validation gate | 1 | 0.800 | 57 | 0.895 | 8.258 | 8.895 |
| 105855 | Validation gate | 1 | 0.900 | 57 | 1.000 | 14.025 | 14.025 |
| 105855 | Validation gate | 1 | 0.950 | 57 | 1.000 | 20.649 | 20.649 |
| 105855 | Validation gate | 2 | 0.800 | 57 | 0.912 | 8.320 | 9.017 |
| 105855 | Validation gate | 2 | 0.900 | 57 | 1.000 | 13.755 | 13.755 |
| 105855 | Validation gate | 2 | 0.950 | 57 | 1.000 | 22.413 | 22.413 |
| 105855 | Validation gate | 3 | 0.800 | 57 | 0.825 | 7.799 | 8.876 |
| 105855 | Validation gate | 3 | 0.900 | 57 | 1.000 | 13.691 | 13.691 |
| 105855 | Validation gate | 3 | 0.950 | 57 | 1.000 | 22.803 | 22.803 |

[Back to target list](#targets)

## Target 106093

Size group: large. Training cluster: 24. Eligible peers: 44.

Target inputs held fixed: cna_lag1, cna_mean7, cna_mean14, cna_std7, cna_range7. Ridge alpha: 10.0. Selected peers: 105581. Peer recipe: lag1_mean7. Validation gate uses sharing: False.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 6.919 | 7.236 | 5.073 |
| Sharing | 6.643 | 7.405 | 5.387 |

| horizon | Local | Sharing | Validation gate | gain | gain_percent |
| --- | --- | --- | --- | --- | --- |
| 1 | 5.0727 | 5.3874 | 5.0727 | -0.3146 | -6.2028 |
| 2 | 5.2979 | 5.5845 | 5.2979 | -0.2867 | -5.4113 |
| 3 | 5.4367 | 5.9273 | 5.4367 | -0.4906 | -9.0229 |

![Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.](../visualizations/figures/appendix/106093_periods.png)

*Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.*


### Interval metrics

| target | method | horizon | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 106093 | Local | 1 | 0.800 | 57 | 0.702 | 14.000 | 24.324 |
| 106093 | Local | 1 | 0.900 | 57 | 0.895 | 20.675 | 29.472 |
| 106093 | Local | 1 | 0.950 | 57 | 0.895 | 25.275 | 33.185 |
| 106093 | Local | 2 | 0.800 | 57 | 0.772 | 15.913 | 24.882 |
| 106093 | Local | 2 | 0.900 | 57 | 0.895 | 23.154 | 29.628 |
| 106093 | Local | 2 | 0.950 | 57 | 0.895 | 24.296 | 34.839 |
| 106093 | Local | 3 | 0.800 | 57 | 0.754 | 16.349 | 25.267 |
| 106093 | Local | 3 | 0.900 | 57 | 0.895 | 23.438 | 29.101 |
| 106093 | Local | 3 | 0.950 | 57 | 0.912 | 24.907 | 33.585 |
| 106093 | Sharing | 1 | 0.800 | 57 | 0.754 | 15.461 | 24.931 |
| 106093 | Sharing | 1 | 0.900 | 57 | 0.860 | 19.970 | 29.926 |
| 106093 | Sharing | 1 | 0.950 | 57 | 0.930 | 25.944 | 33.339 |
| 106093 | Sharing | 2 | 0.800 | 57 | 0.877 | 23.502 | 26.885 |
| 106093 | Sharing | 2 | 0.900 | 57 | 0.930 | 26.981 | 30.459 |
| 106093 | Sharing | 2 | 0.950 | 57 | 0.982 | 39.026 | 39.173 |
| 106093 | Sharing | 3 | 0.800 | 57 | 0.860 | 22.022 | 26.532 |
| 106093 | Sharing | 3 | 0.900 | 57 | 0.965 | 28.675 | 31.624 |
| 106093 | Sharing | 3 | 0.950 | 57 | 1.000 | 45.603 | 45.603 |
| 106093 | Validation gate | 1 | 0.800 | 57 | 0.702 | 14.000 | 24.324 |
| 106093 | Validation gate | 1 | 0.900 | 57 | 0.895 | 20.675 | 29.472 |
| 106093 | Validation gate | 1 | 0.950 | 57 | 0.895 | 25.275 | 33.185 |
| 106093 | Validation gate | 2 | 0.800 | 57 | 0.772 | 15.913 | 24.882 |
| 106093 | Validation gate | 2 | 0.900 | 57 | 0.895 | 23.154 | 29.628 |
| 106093 | Validation gate | 2 | 0.950 | 57 | 0.895 | 24.296 | 34.839 |
| 106093 | Validation gate | 3 | 0.800 | 57 | 0.754 | 16.349 | 25.267 |
| 106093 | Validation gate | 3 | 0.900 | 57 | 0.895 | 23.438 | 29.101 |
| 106093 | Validation gate | 3 | 0.950 | 57 | 0.912 | 24.907 | 33.585 |

[Back to target list](#targets)

## All pooled interval levels

| method | level | n | coverage | mean_width | mis |
| --- | --- | --- | --- | --- | --- |
| Local | 0.8000 | 2565 | 0.8331 | 32.5938 | 44.2430 |
| Local | 0.9000 | 2565 | 0.9341 | 56.0155 | 65.7535 |
| Local | 0.9500 | 2565 | 0.9762 | 96.8887 | 104.8371 |
| Sharing | 0.8000 | 2565 | 0.8456 | 33.0943 | 43.8436 |
| Sharing | 0.9000 | 2565 | 0.9341 | 57.6017 | 67.9312 |
| Sharing | 0.9500 | 2565 | 0.9789 | 99.8234 | 106.9419 |
| Validation gate | 0.8000 | 2565 | 0.8386 | 32.8432 | 43.7019 |
| Validation gate | 0.9000 | 2565 | 0.9322 | 56.7353 | 66.9747 |
| Validation gate | 0.9500 | 2565 | 0.9766 | 97.5209 | 104.8170 |

## Cluster summaries

| cluster | horizon | targets | mean_gain | median_gain | minimum_gain | maximum_gain | benefit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 1 | 1 | -0.2270 | -0.2270 | -0.2270 | -0.2270 | 0 |
| 5 | 2 | 1 | -0.8090 | -0.8090 | -0.8090 | -0.8090 | 0 |
| 5 | 3 | 1 | -0.9628 | -0.9628 | -0.9628 | -0.9628 | 0 |
| 7 | 1 | 1 | -0.0491 | -0.0491 | -0.0491 | -0.0491 | 0 |
| 7 | 2 | 1 | -0.0650 | -0.0650 | -0.0650 | -0.0650 | 0 |
| 7 | 3 | 1 | -0.0388 | -0.0388 | -0.0388 | -0.0388 | 0 |
| 10 | 1 | 1 | 0.1877 | 0.1877 | 0.1877 | 0.1877 | 1 |
| 10 | 2 | 1 | 0.3223 | 0.3223 | 0.3223 | 0.3223 | 1 |
| 10 | 3 | 1 | 0.1221 | 0.1221 | 0.1221 | 0.1221 | 1 |
| 11 | 1 | 1 | -0.1181 | -0.1181 | -0.1181 | -0.1181 | 0 |
| 11 | 2 | 1 | -0.1439 | -0.1439 | -0.1439 | -0.1439 | 0 |
| 11 | 3 | 1 | -0.1795 | -0.1795 | -0.1795 | -0.1795 | 0 |
| 15 | 1 | 1 | -0.5161 | -0.5161 | -0.5161 | -0.5161 | 0 |
| 15 | 2 | 1 | -0.0104 | -0.0104 | -0.0104 | -0.0104 | 0 |
| 15 | 3 | 1 | 0.1597 | 0.1597 | 0.1597 | 0.1597 | 1 |
| 18 | 1 | 2 | 0.1827 | 0.1827 | 0.0925 | 0.2730 | 2 |
| 18 | 2 | 2 | 0.3222 | 0.3222 | -0.0019 | 0.6463 | 1 |
| 18 | 3 | 2 | 0.0568 | 0.0568 | -0.3737 | 0.4874 | 1 |
| 19 | 1 | 2 | -0.0128 | -0.0128 | -0.0225 | -0.0032 | 0 |
| 19 | 2 | 2 | 0.0470 | 0.0470 | 0.0012 | 0.0928 | 2 |
| 19 | 3 | 2 | 0.0294 | 0.0294 | -0.0686 | 0.1274 | 1 |
| 20 | 1 | 2 | -0.0011 | -0.0011 | -0.0302 | 0.0279 | 1 |
| 20 | 2 | 2 | 0.0066 | 0.0066 | -0.0382 | 0.0513 | 1 |
| 20 | 3 | 2 | -0.0032 | -0.0032 | -0.0455 | 0.0391 | 1 |
| 22 | 1 | 1 | -0.6185 | -0.6185 | -0.6185 | -0.6185 | 0 |
| 22 | 2 | 1 | -1.1913 | -1.1913 | -1.1913 | -1.1913 | 0 |
| 22 | 3 | 1 | -1.4983 | -1.4983 | -1.4983 | -1.4983 | 0 |
| 23 | 1 | 2 | 0.5422 | 0.5422 | 0.0963 | 0.9880 | 2 |
| 23 | 2 | 2 | 0.4238 | 0.4238 | 0.1506 | 0.6971 | 2 |
| 23 | 3 | 2 | 0.2834 | 0.2834 | 0.2429 | 0.3240 | 2 |
| 24 | 1 | 1 | -0.3146 | -0.3146 | -0.3146 | -0.3146 | 0 |
| 24 | 2 | 1 | -0.2867 | -0.2867 | -0.2867 | -0.2867 | 0 |
| 24 | 3 | 1 | -0.4906 | -0.4906 | -0.4906 | -0.4906 | 0 |

