# Do same-cluster peer histories improve CNA forecasts?

## 1. What I tested and what I found

This week, I added CNA histories from similar facilities to the existing local ARX model. The question is whether those histories improve forecasts for the same 15 target facilities. The peers are extra data sources, not extra evaluation targets.

The result is mixed. Sharing lowers next-day MAE at 6 of 15 targets, but the average error rises slightly: 9.107 to 9.123 CNA minutes per resident-day. The average loss is larger at H3. This first test does not show a consistent benefit from adding one or two same-cluster peers.

| Horizon | Local MAE | Sharing MAE | Gain | Targets better | Targets worse |
| --- | --- | --- | --- | --- | --- |
| H1 | 9.107 | 9.123 | -0.016 | 6 | 9 |
| H2 | 9.869 | 9.908 | -0.039 | 7 | 8 |
| H3 | 9.906 | 10.050 | -0.144 | 7 | 8 |

$$\Delta_{i,h}=\mathrm{MAE}_{i,h}^{Local}-\mathrm{MAE}_{i,h}^{Sharing}$$


Positive gain means lower error with sharing.

![All methods predict the same Oct 3-Dec 29 target dates. Local and Sharing are the main comparison. The dashed validation gate uses Sharing only where it had lower Q3 H1 error.](../visualizations/figures/01_horizon_comparison.png)

*All methods predict the same Oct 3-Dec 29 target dates. Local and Sharing are the main comparison. The dashed validation gate uses Sharing only where it had lower Q3 H1 error.*


The largest H1 gain is at 106055; the largest loss is at 105149. These are examples of differences between the two ARX versions, not winners from a comparison of model families.

## 2. What information is being added?

The earlier expanded model used other histories from the target itself. Here the new inputs come from other facilities.

| Version | Inputs available |
| --- | --- |
| Earlier CNA-only model | Target CNA history; 18 candidates before selection |
| Earlier expanded model | Target CNA, residents and other staffing histories; 90 candidates before selection |
| This Local model | The previously selected CNA-only ARX inputs and Ridge setting |
| This Sharing model | Exactly those target inputs and the same Ridge setting, plus selected peers' CNA histories |

$$y_{i,t}=\frac{60\,H^{CNA}_{i,t}}{R_{i,t}}$$


Here i is the target, t is the day, H is reported CNA hours and R is resident count. Each model still learns to predict the target only. Peer observations are inputs, not additional training labels. This is information sharing through extra predictors, not federated learning.

### A model you can read input by input: target 106055

| Version | Exact inputs | Number of inputs | Ridge penalty |
| --- | --- | --- | --- |
| Local | The target's 14 most recent CNA observations | 14 | 100 |
| Sharing | Those same 14 observations, plus the most recent CNA observation from peer 105237 | 15 | 100 |

$$X^{Local}_{106055,t}=[y_{106055,t},\ldots,y_{106055,t-13}],\quad X^{Sharing}_{106055,t}=[X^{Local}_{106055,t},y_{105237,t}]$$


Here the change is just one extra input from another facility. Q4 H1 MAE falls from 18.564 to 17.576, a 5.32% improvement. This is the largest observed H1 gain, shown to make the inputs concrete, not because the models were tuned to this Q4 result. Both versions still predict 106055 only.

## 3. Which facilities can share information?

I kept the earlier similarity idea, but rebuilt the groups. The old matrix used July-September 2024; its facility screening also checked Q4 availability, and its final count of 20 clusters was chosen using Q4 scores. Reusing that partition would carry Q4 information into the choice of sharing sources. The new partition uses January-June data and the earlier fixed default of 25 clusters, not a count chosen from Q4 results. New cluster IDs are labels for these new groups; they do not correspond directly to old IDs.

$$D_{ij}=0.25\,N(d^{DTW}_{ij})+0.10\,N(1-\rho_{ij})+0.65\,N(|\bar y_i-\bar y_j|)$$


The distance gives 65% weight to average CNA level, 25% to DTW and 10% to correlation. DTW compares the shape of daily histories with a 14-day alignment window; correlation measures how the series move together. Each component is rescaled before combining it. Complete-linkage clustering gives each facility a label C.

Two facilities can therefore share a cluster partly because their staffing levels are similar. That does not mean one history will add useful forecasting information to the other. This may help explain the mixed results, but this test does not establish the cause.

$$\mathcal{P}^{(k)}_i=\mathrm{nearest}\ k\ \{j:\ C_j=C_i,\ j\ne i,\ j\ \mathrm{eligible}\},\qquad k\in\{1,2\}$$


There are 686 facilities in the training-based clustering universe. Peer eligibility additionally requires complete, valid January-September histories, with at most 1% zero-CNA days. No Q4 observation is used to admit or reject a peer. The selected models use 25 distinct peers, of which 25 are outside the 15 targets.

**Size group is not cluster membership.** The 15 targets occupy 11 clusters. For example, small target 106055 and medium target 105937 both belong to cluster 23. The size groups use later Q2 2025 bed records, not verified 2024 capacity, and are not model inputs.

## 4. The local and sharing models

The target has 18 CNA candidates: 14 daily lags and four summaries. Each target keeps the subset selected in the previous analysis.

$$x_{i,t}=\left[y_{i,t},\ldots,y_{i,t-13},\bar y^{(7)}_{i,t},\bar y^{(14)}_{i,t},s^{(7)}_{i,t},r^{(7)}_{i,t}\right]_{S_i}$$


The summaries are the recent mean, standard deviation and range. S is the fixed selected target subset. For each of the nearest one or two eligible peers, validation chooses one of two input recipes:

$$v^{(1)}_{j,t}=[y_{j,t}],\qquad v^{(2)}_{j,t}=[y_{j,t},\bar y^{(7)}_{j,t}]$$


$$X^{Local}_{i,t}=x_{i,t},\qquad X^{Sharing}_{i,t}=[x_{i,t},v_{j_1,t},\ldots,v_{j_k,t}]$$


Both versions use Ridge regression. Inputs and the target are standardized using the fitting sample only. The fitted prediction is returned to its original units and cannot fall below zero:

$$\hat y_{i,t+1}=\max\{0,\mu_{y,i}+\sigma_{y,i}(\hat b+\hat\beta^T X^*_{i,t})\}$$


The target subset S and Ridge penalty lambda are identical in each local-sharing pair. Coefficients and fitting-period scaling are learned separately because the input vectors differ. Validation selects only the peer count and recipe from up to four choices. This is a controlled extension of the existing ARX baseline, not a new search over model families.

## 5. Dates, selection and the multi-day path

| Stage | Dates | What happens |
| --- | --- | --- |
| Initial fitting | Jan 15-Jun 30, 2024; 168 target days | Fit both versions; preceding 14 days build the first input |
| Validation | Jul 1-Sep 30; 92 target days | Select the sharing recipe by H1 MAE |
| Final refit | Jan 15-Sep 30; 260 target days | Keep inputs/settings fixed and refit |
| Point evaluation | Oct 3-Dec 29; 88 common target days per horizon | Evaluate H1, H2 and H3 on the same dates |
| Interval calibration | Oct 3-31; 29 errors per model/facility/horizon | Set residual quantiles |
| Interval assessment | Nov 3-Dec 29; 57 common target days | Measure coverage, width and MIS |

$$c_i^*=\mathrm{arg\,min}_{c\in\mathcal{C}_i}\frac{1}{92}\sum_{d\in Q3}|y_{i,d}-\hat y^{Sharing,c}_{i,d}|$$


Q3 means **July-September**, not Q2. October is interval calibration, not model validation. Q4 has already been examined in this project, so this is a retrospective comparison, not untouched confirmation. All peer and model choices were saved before the new Q4 forecasts were generated.

Q3 was used to choose the earlier local settings and the new sharing recipe. Its selected error is therefore not an independent accuracy estimate.

Inside a path, target predictions replace unknown future target values. Unknown peer values stay at their last observed origin value:

$$\widetilde y_{i,u}=y_{i,u}\ (u\leq t),\quad \widetilde y_{i,t+s}=\hat y_{i,t+s},\quad \widetilde y_{j,t+s}=y_{j,t}\ (j\in\mathcal{P}_i,\ s>0)$$


$$\hat y_{i,t+h}=f_i\!\left(\widetilde x_{i,t+h-1},\widetilde v_{j_1,t+h-1},\ldots\right),\qquad h=1,2,3$$


Rolling means are updated on these mixed histories. At the next daily origin, actual observations update the histories and a fresh path starts. Model parameters do not refit in Q4. Missing Q4 peer observations, if any, are carried forward causally; peers are not replaced after seeing their Q4 data.

### A secondary validation-only rule

The main Sharing comparison always adds a peer. A separate rule allows no sharing when Q3 prefers Local:

$$g_i=\mathbf{1}\{\mathrm{MAE}^{Sharing}_{i,Q3}<\mathrm{MAE}^{Local}_{i,Q3}\},\quad \hat y^{Gate}_{i,t+h}=g_i\hat y^{Sharing}_{i,t+h}+(1-g_i)\hat y^{Local}_{i,t+h}$$


The gate chooses sharing at 9 of 15 targets. Its H1 MAE is 9.093, compared with 9.107 for Local. But the small average gain does not mean that the gate usually chose the better option:

| Q3 decision | Sharing better | Sharing worse |
| --- | --- | --- |
| Use sharing | 2 | 7 |
| Keep local | 4 | 2 |

Of the nine targets sent to Sharing, only two improve on Q4 and seven become worse. The gate also keeps Local for four targets where Sharing would have helped. It picks the lower-error Q4 option at 4 of 15 targets: the two successful sharing decisions and two successful local decisions. Gains and losses differ in size, so this count and the small average improvement answer different questions.

The Q3 benefit did not carry over consistently to Q4. That is a limitation of this rule on these periods, not proof that validation is useless. This comparison does not tell us whether the mismatch comes from overfitting, changing patterns or another cause. Its H3 error is still higher than Local. The table is a retrospective diagnostic; none of the gate decisions uses Q4 scores.

## 6. Where sharing helps and where it hurts

![Sharing helps where the gain is positive and hurts where it is negative. Each row is one target; the three columns show H1, H2 and H3. Values are Local MAE minus Sharing MAE, in CNA minutes per resident-day. Zero means no difference, not perfect forecasting. C is the training-based cluster label.](../visualizations/figures/02_target_horizon_gains.png)

*Sharing helps where the gain is positive and hurts where it is negative. Each row is one target; the three columns show H1, H2 and H3. Values are Local MAE minus Sharing MAE, in CNA minutes per resident-day. Zero means no difference, not perfect forecasting. C is the training-based cluster label.*


MAE averages absolute errors over the same 88 target days at each horizon, then over the 15 targets. It includes zero observations. MAPE excludes actual values at or below 1 CNA minute per resident-day; no days are excluded by that rule in this run. This cutoff is not a staffing threshold. Full metric formulas and settings are in the appendix.

![Absolute H1 MAE on a common color scale. Training is in-sample Jan-Jun fit; validation is Q3 prediction from that fit; Q4 uses the Jan-Sep refit. The different fitting samples matter when reading period gaps.](../visualizations/figures/03_training_validation_q4.png)

*Absolute H1 MAE on a common color scale. Training is in-sample Jan-Jun fit; validation is Q3 prediction from that fit; Q4 uses the Jan-Sep refit. The different fitting samples matter when reading period gaps.*


### Case 1. Largest H1 gain: target 106055

Selected peers: 105237. Recipe: lag1. These cases were chosen after Q4 because they have the largest and smallest H1 MAE gains. They were not used to tune the models, and ARX was not chosen because it won at these targets.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 17.114 | 15.689 | 18.564 |
| Sharing | 16.938 | 15.537 | 17.576 |

![Top: training fitted values. Middle: Q3 one-step predictions. Bottom: Q4 one-step forecasts. The same vertical scale is used across periods; the Q4 models have been refit on Jan-Sep.](../visualizations/figures/appendix/106055_periods.png)

*Top: training fitted values. Middle: Q3 one-step predictions. Bottom: Q4 one-step forecasts. The same vertical scale is used across periods; the Q4 models have been refit on Jan-Sep.*


At 106055, the Q3 gain is modest: 15.689 to 15.537. The Q4 H1 gain is larger, 0.988 minutes (5.32%). At H3 the gain is 0.243. This is a useful individual result, but it does not carry the average comparison: several other targets lose accuracy.

### Case 2. Largest H1 loss: target 105149

Selected peers: 105426. Recipe: lag1. These cases were chosen after Q4 because they have the largest and smallest H1 MAE gains. They were not used to tune the models, and ARX was not chosen because it won at these targets.

| ARX version | Training H1 MAE | Q3 H1 MAE | Q4 H1 MAE |
| --- | --- | --- | --- |
| Local | 13.520 | 7.024 | 8.993 |
| Sharing | 12.184 | 7.205 | 9.611 |

![Top: training fitted values. Middle: Q3 one-step predictions. Bottom: Q4 one-step forecasts. The same vertical scale is used across periods; the Q4 models have been refit on Jan-Sep.](../visualizations/figures/appendix/105149_periods.png)

*Top: training fitted values. Middle: Q3 one-step predictions. Bottom: Q4 one-step forecasts. The same vertical scale is used across periods; the Q4 models have been refit on Jan-Sep.*


At 105149, sharing was already worse in Q3: 7.205 versus 7.024 for Local. Forced sharing then raises Q4 H1 error by 0.618 minutes (6.88%), and H3 error by 1.498. The validation gate keeps Local here. Same-cluster membership alone was not enough to justify using this peer.

### Is the benefit concentrated in a size group or cluster?

| Size group | Targets | H1 better | Mean H1 gain | Minimum gain | Maximum gain |
| --- | --- | --- | --- | --- | --- |
| large | 5 | 1 | -0.158 | -0.516 | 0.092 |
| medium | 5 | 3 | 0.069 | -0.049 | 0.273 |
| small | 5 | 2 | 0.042 | -0.618 | 0.988 |

These are descriptive groups of five targets. The 11 clusters contain only one or two targets each, so cluster-level differences are especially uncertain. The sample does not establish that facility size or cluster membership explains the gains. A selected peer feature also does not identify a causal staffing relationship.

## 7. Prediction intervals: same method, same assessment dates

Intervals use quantiles of absolute October errors. No normal distribution or fitted sigma is used.

$$[L,U]^m_{i,d,h}=\left[\max\{0,\hat y^m_{i,d\mid d-h}-q^m_{i,h}\},\hat y^m_{i,d\mid d-h}+q^m_{i,h}\right]$$


The 80%, 90% and 95% intervals use ranks 24, 27 and 29. Assessment begins on November 3 so that all calibration actuals are known even at the H3 origin. It runs for 57 matched target days per horizon.

Coverage is the fraction of actual values inside the band; width is the average distance between its bounds. MIS adds a penalty when the actual value falls outside. Lower MIS is better; it is not coverage divided by width. Comparisons below use the same 90% level.

| Method | 90% coverage (%) | Mean width | MIS |
| --- | --- | --- | --- |
| Local | 93.411 | 56.015 | 65.754 |
| Sharing | 93.411 | 57.602 | 67.931 |

![Ninety-percent intervals, Nov 3-Dec 29. Coverage, width and MIS are calculated from the same assessment dates; the dashed line marks the intended 90% coverage.](../visualizations/figures/05_interval_comparison.png)

*Ninety-percent intervals, Nov 3-Dec 29. Coverage, width and MIS are calculated from the same assessment dates; the dashed line marks the intended 90% coverage.*


Pooled coverage is similar, but Sharing has wider intervals and higher MIS here. The facility-level check is less reassuring: Local: 15/45 facility-horizon results below 90%; Sharing: 14/45 facility-horizon results below 90%. Those local coverage values are not replaced by the pooled average.

### H1 intervals for all 15 targets

![Each row is one of the 15 targets at H1. Local and Sharing use the same 57 assessment dates and 90% nominal level. The dashed coverage line marks 90%; narrower bands are not automatically better if they miss more actual values. H2 and H3 views are in the appendix.](../visualizations/figures/08_interval_targets_h1_readable.png)

*Each row is one of the 15 targets at H1. Local and Sharing use the same 57 assessment dates and 90% nominal level. The dashed coverage line marks 90%; narrower bands are not automatically better if they miss more actual values. H2 and H3 views are in the appendix.*


![Local and Sharing bands for the largest H1-loss case, selected for the point comparison rather than interval performance. Both panels show H1 on the same dates and scale.](../visualizations/figures/06_local_sharing_prediction_bands.png)

*Local and Sharing bands for the largest H1-loss case, selected for the point comparison rather than interval performance. Both panels show H1 on the same dates and scale.*


Residuals can reflect noise, bias, changing patterns and estimation error. This method does not model parameter uncertainty separately. With only 29 calibration days and dependent daily errors, nominal coverage is not guaranteed. Bayesian models remain a later direction, not part of this comparison.

## 8. What this test tells us

Keeping the target inputs and Ridge penalty fixed makes the comparison easier to interpret: the added information is peer CNA history. Even with similar facilities, that information does not consistently improve the forecasts. Q3 also does not reliably identify the targets that benefit on Q4. Local ARX remains a strong baseline for these 15 targets.

The next discussion should focus on whether a different sharing design is justified, rather than expanding the target cohort immediately. This run tests only one or two nearest same-cluster peers as extra ARX inputs. It does not settle whether pooling training examples, other model families or other peer rules would work better. Any later choice needs a new validation plan; these Q4 cases should not be used to tune the current results.

This is a retrospective study assuming daily staffing histories are available at each forecast origin. Operational use would require timely access to those records. No real-time system, larger target cohort or untouched confirmation result is claimed.
