# Week 13 | Local versus Global CNA forecasts

## Does pooling improve CNA forecasts?

1. Pooling helped Random Forest (RF) most. History-only H1 MAE fell from 9.59 to 8.99, with lower error at 14/15 facilities. Mean MAE also fell at H2 and H3 versus Local RF. Across families, 4/5 improved at H1.

2. Against the tuned Week 12 Local ARX baseline, the gains were smaller. History-only Global RF was slightly better at H1 and H2, while Local ARX remained slightly better at H3. See the matched reference table on page 3.

3. LSTM and CNN were tested in both Local and Global settings. Neither beat Global RF on mean MAE. The H1 gain from pooling for LSTM changed sign across seeds (-0.03 to +0.31).

![Local and Global use the same input and label definitions. The difference is which facilities contribute examples and whether the parameters are shared.](../visualizations/figures/01_local_global.png)

Local and Global use the same input and label definitions. The difference is which facilities contribute examples and whether the parameters are shared.

| Approach | Information at forecast time | Training labels per initial fit |
| --- | --- | --- |
| Local | Target CNA history | 168 outcomes from that target |
| Week 12 peer features | Target history and one or two same-cluster peer histories | 168 outcomes from that target |
| Global history only | Target CNA history | 2,520 outcomes from all 15 targets |

$$
N_{\mathrm{global,\ initial}}=15(182-14)=2{,}520,\qquad N_{\mathrm{global,\ refit}}=15(274-14)=3{,}900
$$

Each pooled row keeps its own facility and label. Overlapping windows are not independent. These are retrospective Q4 results for facilities already seen in training.

## One window, one label

![Facility 106055: Jan 1–14 are the input. The Jan 15 CNA value (232.47) is the label. Moving forward one day makes the next example.](../visualizations/figures/02_window_example.png)

Facility 106055: Jan 1–14 are the input. The Jan 15 CNA value (232.47) is the label. Moving forward one day makes the next example.

$$
y_{i,t}=60\,\frac{\mathrm{CNA\ hours}_{i,t}}{\mathrm{resident\ census}_{i,t}},\qquad x_{i,t}=[y_{i,t-13},\ldots,y_{i,t}]\ \longrightarrow\ y_{i,t+1}
$$

Ridge and RF use 14 ordered lag columns; MLP sees the same values as a vector. LSTM sees [batch, 14 days, 1 channel]; CNN sees [batch, 1 channel, 14 days]. The last two preserve a time axis in the network.

| Stage | 2024 dates and rule |
| --- | --- |
| Initial fit | Jan–Jun. 168 windows per Local model; 2,520 pooled. |
| Selection | Jul 3–Sep 30. Shared setting per family minimizes paired Q3 MAE, averaged across horizons, facilities, scopes and seeds. |
| Final refit | Jan–Sep. 260 windows per Local model; 3,900 pooled. |
| Retrospective test | Oct 3–Dec 29: 88 common target dates at each horizon, matching Week 12. |

$$
\widehat y_{i,t+1\mid t}=f_\theta(y_{i,t-13},\ldots,y_{i,t}),\qquad \widehat y_{i,t+2\mid t}=f_\theta(y_{i,t-12},\ldots,y_{i,t},\widehat y_{i,t+1\mid t})
$$

H3 repeats the shift using the H2 prediction. Within one origin, no future actuals enter. Scaling is fitted on training rows only. Q4 was loaded after settings and final model hashes were saved.

## Local and Global accuracy by family

Each cell reports Local / Global. Both scopes use the same chosen setting within a family. Neural entries average metrics from three fits (seeds 17, 41 and 73); they are not errors from averaging predictions.

| Family | H1 MAE | H2 MAE | H3 MAE | H1 MAPE | H2 MAPE | H3 MAPE |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge AR | 9.41 / 9.42 | 10.22 / 10.41 | 10.27 / 10.56 | 7.33 / 7.30 | 7.86 / 7.95 | 7.90 / 8.04 |
| Random forest | 9.59 / 8.99 | 10.09 / 9.77 | 10.24 / 9.96 | 7.43 / 7.00 | 7.81 / 7.53 | 7.88 / 7.63 |
| MLP | 9.69 / 9.39 | 10.42 / 10.49 | 10.60 / 10.61 | 7.46 / 7.30 | 8.00 / 7.97 | 8.11 / 8.02 |
| LSTM | 9.37 / 9.19 | 9.93 / 10.00 | 10.00 / 10.17 | 7.36 / 7.19 | 7.75 / 7.74 | 7.77 / 7.81 |
| CNN | 9.55 / 9.38 | 10.32 / 10.40 | 10.44 / 10.55 | 7.38 / 7.29 | 7.86 / 7.87 | 7.93 / 7.93 |

### Matched reference: Week 12 Local ARX

| Model | H1 MAE | H2 MAE | H3 MAE |
| --- | --- | --- | --- |
| Week 12 Local ARX (tuned) | 9.107 | 9.869 | 9.906 |
| Week 13 Global RF - CNA history only | 8.99 | 9.77 | 9.96 |
| Week 13 Global RF - CNA history + Jan 1 census (exploratory) | 8.93 | 9.67 | 9.83 |

All three rows use the same 15 facilities, 88 target dates per horizon (Oct 3–Dec 29, 2024), origins, actuals, and MAE calculation. History-only RF is slightly better at H1–H2 and slightly worse at H3 versus ARX. RF with census has lower MAE at all three, but adds a feature and is exploratory on the same already examined Q4. This cross-model reference does not isolate the effect of pooling.

$$
\mathrm{MAE}_{h}=\frac{1}{15\cdot88}\sum_{i=1}^{15}\sum_{d\in\mathcal{D}}\left|y_{i,d}-\widehat y_{i,d\mid d-h}\right|
$$

MAE is in CNA minutes per resident-day. MAPE is mean absolute percentage error, excluding actuals at or below 1. For neural models, metrics are averaged across seeds.

| Family | Tuned on Q3 | Candidates | Chosen | H1 gain range across seeds |
| --- | --- | --- | --- | --- |
| Ridge AR | Ridge penalty | 1 / 100 | 1 | One fixed run |
| Random forest | Min. samples per leaf | 3 / 8 | 8 | One fixed run |
| MLP | Hidden width | 8 / 16 | 16 | +0.11 to +0.45 |
| LSTM | Hidden width | 8 / 16 | 16 | -0.03 to +0.31 |
| CNN | Number of filters | 8 / 16 | 8 | +0.07 to +0.23 |

RF uses 80 trees. Neural models use 30 epochs of AdamW, batch size 64, and MSE on standardized labels. Equal epochs give Global more optimizer steps, so the contrast is not a pure sample-size effect.

## Where pooling helped and where it hurt

![Each cell is Local minus Global MAE, in CNA minutes per resident-day. Positive (blue) means Global helped; negative (red) means it hurt. Gains are averaged over paired seeds and rounded here to one decimal.](../visualizations/figures/03_all_target_gains.png)

Each cell is Local minus Global MAE, in CNA minutes per resident-day. Positive (blue) means Global helped; negative (red) means it hurt. Gains are averaged over paired seeds and rounded here to one decimal.

$$
\Delta_{i,h}=\mathrm{MAE}^{\mathrm{Local}}_{i,h}-\mathrm{MAE}^{\mathrm{Global}}_{i,h},\qquad \Delta_{i,h}>0\ \Longleftrightarrow\ \mathrm{Global\ has\ lower\ error}
$$

Start with the Random Forest row in each panel: Global has lower MAE at 14/15 facilities at H1, 11/15 at H2, and 13/15 at H3. Use the facility IDs to see which cells reverse sign across horizons.

## Two Ridge AR facility examples

![Largest and smallest retrospective H1 gain within Ridge AR, not cases from the best-performing RF model. Both panels show all 88 paired Q4 dates. They illustrate why mean MAE should be read alongside facility-level results.](../visualizations/figures/04_observed_vs_forecast.png)

Largest and smallest retrospective H1 gain within Ridge AR, not cases from the best-performing RF model. Both panels show all 88 paired Q4 dates. They illustrate why mean MAE should be read alongside facility-level results.

Largest Ridge AR gain: 105631, 11.01 Local versus 9.25 Global MAE (+1.76).

Smallest Ridge AR gain: 106113, 19.37 Local versus 22.81 Global MAE (-3.44).

$$
\widehat y_{i,t+1}=\max(0,\ b+\sum_{k=0}^{13}w_k y_{i,t-k})
$$

This is the Ridge predictor written on the original scale. The Local fit has its own coefficients for each facility; the Global fit shares coefficients. This is not an ARMA fit.

## History representation and facility characteristics

The tested 1D CNN has one CNA channel and a 14-day window. A length-3 filter moves along ordered days. Multiple signals or multiple windows were discussed but not tested. MLP, LSTM, and CNN all receive the same 14 observations in the primary comparison.

$$
z_{k,j}=\mathrm{ReLU}(b_k+\sum_{r=-1}^{1}w_{k,r}\,\widetilde x_{j+r}),\qquad j=1,\ldots,14
$$

Here j indexes days, k indexes filters, and the standardized input is zero-padded by one position at each edge.

| MLP scope | Raw H1/H2/H3 MAE | Raw + summaries H1/H2/H3 MAE |
| --- | --- | --- |
| Local | 9.69 / 10.42 / 10.60 | 9.65 / 10.35 / 10.52 |
| Global | 9.39 / 10.49 / 10.61 | 9.45 / 10.55 / 10.69 |

$$
e_{i,t}=[\mathrm{mean}_{7},\mathrm{mean}_{14},\mathrm{SD}_{7},\max_{7}-\min_{7}],\qquad s_i=\mathrm{resident\ census}_{i,\ \mathrm{Jan\ 1}}
$$

The four window summaries enter the MLP output head. The raw-selected width and seeds stay fixed.

In this run, the summaries lowered Local MLP MAE at all three horizons but raised Global MLP MAE at all three. The sequence models did not displace Global Random Forest on mean MAE.

| Global family | History only H1/H2/H3 MAE | + Jan 1 census H1/H2/H3 MAE |
| --- | --- | --- |
| Ridge AR | 9.42 / 10.41 / 10.56 | 9.42 / 10.41 / 10.54 |
| Random forest | 8.99 / 9.77 / 9.96 | 8.93 / 9.67 / 9.83 |
| MLP | 9.39 / 10.49 / 10.61 | 9.40 / 10.47 / 10.59 |
| LSTM | 9.19 / 10.00 / 10.17 | 9.13 / 9.94 / 10.13 |
| CNN | 9.38 / 10.40 / 10.55 | 9.40 / 10.42 / 10.58 |

The only static facility characteristic tested was Jan 1 resident census, fixed per facility. It measures occupancy, not bed capacity. Bed capacity, ownership, and quality were not tested because their availability at forecast time was not verified. The census results are exploratory on the same Q4 and use the history-only Q3 settings. The study does not reproduce public release delays.

## Week 12 follow-up: similarity versus gain

![One point per target. Distance is averaged across the peers that Week 12 actually selected. Week 12 forecasting gain is Local MAE minus peer-feature Sharing MAE.](../visualizations/figures/05_week12_similarity.png)

One point per target. Distance is averaged across the peers that Week 12 actually selected. Week 12 forecasting gain is Local MAE minus peer-feature Sharing MAE.

| Distance component | Composite | Level | DTW | Correlation |
| --- | --- | --- | --- | --- |
| Spearman rho (H1) | -0.01 | -0.34 | +0.21 | -0.02 |

$$
d_{\mathrm{composite}}=0.65d_{\mathrm{level}}+0.25d_{\mathrm{DTW}}+0.10d_{\mathrm{corr}}
$$

The distance components are normalized. A negative rho would mean lower distance tends to go with higher gain. This is descriptive, not a test of causation.

The composite association is near zero (-0.01). The level component points in the hypothesized direction (-0.34), but DTW points the other way. These results do not give a consistent “closer is better” pattern.

## Peer distances and interpretation

![Observed CNA for the requested gain and loss cases and their selected peers. Both panels use Jan–Jun and the same display scale.](../visualizations/figures/06_week12_peer_histories.png)

Observed CNA for the requested gain and loss cases and their selected peers. Both panels use Jan–Jun and the same display scale.

| Target | Peer | Composite | Level | DTW | Correlation |
| --- | --- | --- | --- | --- | --- |
| 105149 | 105426 | 0.0236 | 0.0232 | 0.0228 | 0.0286 |
| 106055 | 105237 | 0.0796 | 0.0029 | 0.2305 | 0.2010 |

The component columns are normalized and unweighted; the composite applies the stated weights. Exact distances for all selected peer pairs and all 15 target means are saved with the results. The two cases were selected for their Week 12 gain and loss, not as a controlled test of distance.

Facility 105149 had the closer peer by composite distance, yet its forecasts worsened. Facility 106055 improved despite a larger composite distance. Across 15 targets there was no consistent relationship. These cases do not establish why the effects differed.

The main comparison tests pooling among facilities already present in training. Q4 is retrospective and these results do not establish performance in later quarters or unseen facilities. The small Q3 grid and three neural seeds are useful checks, not an exhaustive architecture search or a confidence interval.

No new interval, statewide, fine-tuning, adaptation or Bayesian experiments were run. A next experiment should be chosen using the facility-level results and repeated on a new assessment period, rather than tuning to this Q4 ranking.
