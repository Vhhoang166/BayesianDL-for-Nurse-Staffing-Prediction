# Master Report: Composite Metric Time-Series Clustering for Nursing Home Staffing

## Executive Summary

This report develops an unsupervised clustering framework for Florida Q2 2025 nursing home staffing trajectories. The goal is to create interpretable facility groups that are similar in both temporal staffing behavior and staffing intensity, so that downstream predictive models can later share information within operationally meaningful groups rather than across dissimilar facilities.

The main finding is that single distance metrics are insufficient. Shape-oriented metrics capture daily movement but can ignore staffing magnitude; level-oriented metrics create level-tight groups but ignore temporal behavior. The recommended primary approach is a clean three-component composite distance using DTW, correlation distance, and mean level difference with complete linkage. The selected CNA weights are 25% DTW, 10% correlation, and 65% level difference. The selected RN weights are 10% DTW, 10% correlation, and 80% level difference.

These selected weights should be interpreted as representative choices from a stable level-heavy composite region rather than universal constants.

The analysis first defines the staffing trajectories and individual distance metrics, then evaluates single-metric limitations, composite specifications, Euclidean redundancy, optimized weight sensitivity, baseline comparisons, and healthcare interpretability.

## 1. Purpose and Scope

This project studies daily staffing-quality trajectories for Florida nursing home facilities in Q2 2025. The two staffing outcomes are Certified Nursing Assistant (CNA) minutes per resident and Registered Nurse (RN) minutes per resident. Each facility is represented as a time series, and the goal is to group facilities with similar staffing behavior.

The analysis is an unsupervised exploratory clustering study. It does not train predictive, deep learning, transfer learning, or Bayesian models. The purpose is to make the clustering method clear and defensible so that facility groups are meaningful before they are used in any downstream modeling.

The downstream motivation is information sharing. If future predictive models borrow information across facilities, the groups should contain facilities that are genuinely similar in both day-to-day staffing behavior and actual staffing intensity. Poorly defined clusters can create negative transfer, where information from dissimilar facilities harms rather than helps prediction.

The central research idea is that no single distance metric fully describes a staffing trajectory. Some metrics capture temporal shape, some capture absolute staffing level, and some capture synchronized day-to-day movement. The composite metric is designed to combine complementary information while avoiding redundant components.

## 2. Data and Staffing Outcomes

For each facility and day, staffing hours are converted to minutes per resident using the resident census. The resulting daily series is interpreted as a staffing-output trajectory. CNA and RN are analyzed separately because they represent different staffing roles and may show different facility-level behavior.

This exploratory pipeline keeps the observed daily staffing values rather than smoothing or winsorizing them before clustering. This choice preserves potential reporting-quality signals, including zero-day observations, but it also means that extreme values can affect standardized distances, correlation distances, and raw Euclidean distances. Zero-day fractions, facility-level maxima, and facility-level ranges are therefore reported as diagnostics rather than hidden during preprocessing.

The clustering task asks: which facilities have similar staffing patterns over time? A useful cluster should be interpretable in both shape and level. In other words, facilities in one cluster should not only move similarly over time, but should also have comparable staffing intensity when level is important.

The table below summarizes the main outlier and reporting-anomaly checks available from the selected cluster outputs. These diagnostics do not replace a full cleaning sensitivity analysis, but they make the current treatment transparent.

| Outcome | Facilities | Facilities with any zero day | Maximum zero-day fraction | 99th pct. facility max | Facilities above 99th pct. max | 99th pct. facility range | Facilities above 99th pct. range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNA | 687 | 4 | 0.319 | 291.35 | 7 | 166.98 | 7 |
| RN | 687 | 79 | 0.857 | 151.05 | 7 | 113.60 | 7 |

A formal confirmatory analysis should rerun the full distance-matrix pipeline after prespecified outlier rules, such as winsorizing extreme daily values and separately excluding likely reporting-error zero days. That sensitivity run is needed before treating the selected clusters as final operational strata.

## 3. Individual Distance Metrics

Let $x_i=(x_{i1},\ldots,x_{iT})$ be the raw staffing trajectory for facility $i$, and let $z_i$ be the standardized version of that trajectory. The individual metrics are:

| Metric | Formula | Interpretation | Main limitation |
| --- | --- | --- | --- |
| DTW on standardized trajectories | `d_DTW(z_i,z_j) = min_path sum abs(z_i[a] - z_j[b])` | Captures similar temporal shape even when peaks or dips are shifted in time. | Can over-align trajectories and may ignore absolute staffing level. |
| Correlation distance | `d_corr(z_i,z_j) = 1 - corr(z_i, z_j)` | Captures co-movement or similar up-and-down pattern. | Can treat facilities as similar even if one has much higher staffing level. |
| Standardized Euclidean | `d_E,z(z_i,z_j) = sqrt(sum_t (z_i[t] - z_j[t])^2)` | Measures pointwise distance after removing facility-specific mean and scale. | Mostly shape-oriented; raw staffing intensity is removed. |
| Raw Euclidean | `d_E,raw(x_i,x_j) = sqrt(sum_t (x_i[t] - x_j[t])^2)` | Measures pointwise absolute staffing difference. | Can be dominated by level and may be sensitive to timing mismatch. |
| Mean level difference | `d_level(x_i,x_j) = abs(mean(x_i) - mean(x_j))` | Measures difference in average staffing intensity. | Ignores temporal volatility and daily trajectory shape. |

The composite distance is defined as:

$$D_w(i,j)=\sum_{m=1}^{M} w_m \widetilde{d}_m(i,j), \qquad \sum_{m=1}^{M}w_m=1,\quad w_m\ge 0,$$

where $\widetilde{d}_m$ is a normalized distance matrix for component metric $m$. Each component distance matrix is normalized to a common 0-to-1 scale before weighting using min-max scaling over the off-diagonal facility-pair distances, so no component dominates only because of its numerical magnitude.

## 4. Clustering Criteria and Linkage

The clustering solution is selected using practical criteria rather than a single abstract score. The target is approximately 20 to 30 clusters, with reasonable median and mean cluster size, few singleton clusters, no overwhelmingly dominant cluster, and limited within-cluster staffing-level range. These criteria are designed to make the clusters useful for interpretation and for later information sharing.

Hierarchical clustering was evaluated with single, average, and complete linkage. Complete linkage is preferred for the selected solutions because it is stricter about within-cluster similarity:

$$D_{complete}(A,B)=\max_{i\in A,\,j\in B}D_w(i,j).$$

Single linkage can create chain effects, where a large cluster forms through a sequence of weak pairwise connections. Average linkage can still produce a dominant cluster when many facilities are moderately close. Complete linkage reduces this risk by requiring every facility in a merged group to remain reasonably close to the others, which better matches the goal of compact and interpretable facility groups.

The objective score used to rank candidate thresholds is:

```text
O = 1.5*abs(K - 25)
  + 1.25*abs(median_cluster_size - 25)
  + 55*singleton_fraction
  + 12*cluster_size_CV
  + max(largest_cluster_size - 90, 0)/1.5
  + 45*(median_level_range / level_spread)
  + 18*(max_level_range / level_spread)
```

where $K$ is the number of clusters, $\tilde{n}$ is median cluster size, $s$ is singleton-cluster fraction, $CV_n$ is the coefficient of variation of cluster sizes, $n_{\max}$ is largest cluster size, $\tilde{R}_{level}$ is median within-cluster level range, $R_{\max,level}$ is maximum within-cluster level range, and $S_{level}$ is the 90th-to-10th percentile spread of facility mean staffing levels. The largest-cluster penalty begins above 90 facilities because 30 facilities per cluster is the upper target size and three times that size represents a potentially dominant cluster.

The 20-to-30 cluster target is a practical exploratory choice rather than a fixed healthcare rule. Florida has roughly 687 usable facilities in this analysis, so 25 clusters gives an average size near 27 facilities per cluster. This is large enough to estimate cluster-level summaries and potential priors for later information sharing, while still small enough to avoid mixing facilities with very different staffing behavior. Fewer clusters would risk over-broad groups; many more clusters would create small or singleton groups that are hard to interpret and less useful for downstream model training.

The penalty coefficients are intentionally practical rather than theoretically unique. They encode the working preference for roughly 25 compact clusters, limited singleton formation, and tight within-cluster staffing levels. Because these coefficients are partly subjective, they should be interpreted as a transparent selection rule rather than a universal statistical optimum.

## 5. Metric Redundancy Check

Raw Euclidean and standardized Euclidean come from the same Euclidean formula, so they may partly duplicate information. A distance-matrix correlation analysis checks whether these components behave similarly across all facility pairs. If two distance matrices are highly correlated, including both may double-count one idea in the composite metric.

![CNA distance-matrix correlation heatmap](figures/metric_distance_correlation_heatmap_cna.png)

*Figure 1. CNA distance-matrix correlation heatmap. The heatmap shows nuanced redundancy: standardized Euclidean largely follows shape/co-movement information, while raw Euclidean is closer to level-oriented information, supporting the cleaner DTW-correlation-level composite.*

![RN distance-matrix correlation heatmap](figures/metric_distance_correlation_heatmap_rn.png)

*Figure 2. RN distance-matrix correlation heatmap. RN metric relationships are evaluated separately because RN trajectories have different level and volatility behavior; the same redundancy logic supports a cleaner final composite.*

Raw-versus-standardized Euclidean correlations are near zero in both outcomes: CNA = -0.001 and RN = 0.062.

The observed raw-versus-standardized Euclidean correlations are near zero, so those two Euclidean variants are not direct duplicates of each other. However, the full heatmaps show that standardized Euclidean overlaps strongly with correlation-style shape information, while raw Euclidean overlaps with level-oriented information. The cleaner primary composite therefore uses DTW, correlation distance, and mean level difference, while Euclidean variants remain useful as sensitivity comparisons.

## 6. Single Metrics Versus Composite Metrics

The key comparison figure contrasts single metrics, fixed pre-grid composite candidates, and Euclidean ablation candidates. Lower objective is better. The objective summarizes the practical selection criteria used in this exploratory clustering stage: target cluster count, reasonable cluster size, low singleton fraction, no dominant cluster, and within-cluster level tightness.

![CNA single metrics versus composite metrics](figures/single_vs_composite_story_cna.png)

*Figure 3. CNA single-metric versus pre-grid composite comparison. Shape-only metrics have weaker level tightness, while level-only metrics ignore daily temporal behavior; composite candidates provide a more balanced trade-off before final weight optimization.*

![RN single metrics versus composite metrics](figures/single_vs_composite_story_rn.png)

*Figure 4. RN single-metric versus pre-grid composite comparison. Shape-only metrics have weaker level tightness, while level-only metrics ignore daily temporal behavior; composite candidates provide a more balanced trade-off before final weight optimization.*

| Outcome | Best single metric | Single objective | Single clusters | Single largest cluster | Single median level range | Best pre-grid composite candidate | Pre-grid composite objective | Pre-grid composite clusters | Pre-grid composite largest cluster | Pre-grid composite median level range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNA | Mean level difference | 78.18 | 42 | 81 | 2.07 | Pre-grid clean composite candidate | 65.77 | 25 | 71 | 30.37 |
| RN | Mean level difference | 55.10 | 34 | 60 | 2.06 | Pre-grid level-heavy composite candidate | 45.36 | 25 | 96 | 17.82 |

The main interpretation is not only which objective is smallest. Mean level difference performs well on level tightness because it is optimized for level only. However, this is not a fair full-trajectory solution: it ignores daily movement and produces more clusters than the target range. It should therefore be treated as a level-only benchmark, not as the preferred time-series clustering method.

The purpose of the composite metric is not to win every individual diagnostic. Rather, it is to avoid the major failure mode of each single metric: shape-only metrics can ignore staffing magnitude, while level-only metrics can ignore daily temporal behavior.

The pre-grid composite objectives in this section are not the final selected objectives. They are fixed baseline composite specifications used to test the story that combining shape and level can improve the practical trade-off. The final selected clean composites are chosen later through the 5% weight-grid search, so their objective values are expected to differ.

## 7. Euclidean Ablation Results

The ablation analysis tests whether adding raw Euclidean, standardized Euclidean, or both improves the fixed pre-grid clean composite candidate. This step is important because each composite component should represent a distinct type of information.

![CNA Euclidean redundancy ablation](figures/euclidean_redundancy_ablation_cna.png)

*Figure 5. CNA Euclidean ablation. This fixed pre-grid ablation tests whether adding Euclidean variants improves the clean composite enough to justify extra complexity.*

![RN Euclidean redundancy ablation](figures/euclidean_redundancy_ablation_rn.png)

*Figure 6. RN Euclidean ablation. This is a fixed pre-grid diagnostic rather than final model selection; after clean-grid optimization, the selected RN clean composite reaches a lower objective than the fixed Euclidean-ablation candidates shown here.*

| Outcome | Candidate | Objective | Clusters | Largest cluster | Median level range | Singleton fraction |
| --- | --- | --- | --- | --- | --- | --- |
| CNA | Pre-grid clean composite candidate | 65.77 | 25 | 71 | 30.37 | 0.040 |
| CNA | Raw-Euclidean ablation composite | 66.11 | 25 | 96 | 23.66 | 0.080 |
| CNA | Both-Euclidean ablation composite | 81.41 | 25 | 76 | 30.49 | 0.040 |
| CNA | Standardized-Euclidean ablation composite | 87.14 | 25 | 66 | 45.23 | 0.040 |
| RN | Raw-Euclidean ablation composite | 61.04 | 25 | 91 | 23.93 | 0.040 |
| RN | Both-Euclidean ablation composite | 71.16 | 25 | 81 | 30.04 | 0.040 |
| RN | Standardized-Euclidean ablation composite | 80.51 | 25 | 101 | 33.26 | 0.000 |
| RN | Pre-grid clean composite candidate | 86.36 | 25 | 106 | 34.26 | 0.040 |

The ablation results in this section compare fixed pre-grid candidates only; they should not be interpreted as outperforming the final optimized clean composite selected in Section 8.

A cleaner composite is preferable when it performs similarly to or better than a larger composite, because it is easier to explain scientifically. A larger composite is justified only if it produces a clearly better clustering trade-off.

## 8. Weight Sensitivity

The earlier clean-composite candidates are fixed baseline specifications. The final selected clean composites are chosen after the 5% weight-grid search below, so their objective values differ from the pre-grid candidates in Sections 6 and 7.

An optimized clean three-component composite is evaluated using a 5% weight grid over DTW, correlation distance, and mean level difference. This creates 171 candidate weight combinations for each outcome. The sensitivity analysis asks how clustering changes when more weight is assigned to temporal shape versus staffing level.

The final selected weights are taken from the optimized clean-composite grid, not from the earlier fixed pre-grid comparisons. The pre-grid results are used only to motivate the composite idea, while the grid-search results provide the recommended operational clustering specifications.

The defensible conclusion is a level-heavy composite region, not a uniquely optimal ratio. For this staffing application, level coherence is operationally central, but nonzero temporal-shape weights remain necessary to avoid grouping facilities with similar averages but different daily behavior.

![CNA clean-composite weight sensitivity](figures/composite_weight_sensitivity_cna.png)

*Figure 7. CNA optimized clean-composite weight sensitivity. The figure shows that the strongest CNA solutions come from a level-heavy region while still retaining temporal-shape information through DTW and correlation distance.*

![RN clean-composite weight sensitivity](figures/composite_weight_sensitivity_rn.png)

*Figure 8. RN optimized clean-composite weight sensitivity. RN clustering favors an even stronger level component, supporting the interpretation that staffing intensity is central for operationally coherent RN groups.*

| Outcome | DTW weight | Correlation weight | Level weight | Objective | Clusters | Largest cluster | Median level range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNA | 0.25 | 0.10 | 0.65 | 39.79 | 25 | 73 | 14.80 |
| CNA | 0.05 | 0.15 | 0.80 | 41.50 | 25 | 79 | 10.95 |
| CNA | 0.20 | 0.05 | 0.75 | 45.18 | 25 | 85 | 9.66 |
| CNA | 0.20 | 0.10 | 0.70 | 46.03 | 25 | 86 | 13.42 |
| CNA | 0.15 | 0.10 | 0.75 | 47.48 | 25 | 92 | 11.67 |
| RN | 0.10 | 0.10 | 0.80 | 32.35 | 25 | 71 | 9.68 |
| RN | 0.10 | 0.05 | 0.85 | 32.46 | 25 | 81 | 5.77 |
| RN | 0.15 | 0.10 | 0.75 | 33.98 | 25 | 75 | 12.03 |
| RN | 0.05 | 0.10 | 0.85 | 34.42 | 25 | 76 | 7.69 |
| RN | 0.05 | 0.15 | 0.80 | 34.63 | 25 | 92 | 12.10 |

Because the objective contains practical penalty weights, the table below re-scores all clean-composite grid candidates after changing major penalty groups by 20% in either direction. This checks whether the selected ratios are stable or whether a nearby configuration would become preferable under reasonable changes to the ranking rule.

| Outcome | Penalty setting | DTW weight | Correlation weight | Level weight | Re-scored objective | Clusters | Largest cluster | Median level range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNA | Default objective | 0.25 | 0.10 | 0.65 | 39.79 | 25 | 73 | 14.80 |
| CNA | Singleton penalty -20% | 0.25 | 0.10 | 0.65 | 38.91 | 25 | 73 | 14.80 |
| CNA | Singleton penalty +20% | 0.25 | 0.10 | 0.65 | 40.67 | 25 | 73 | 14.80 |
| CNA | Level penalties -20% | 0.25 | 0.10 | 0.65 | 34.71 | 25 | 73 | 14.80 |
| CNA | Level penalties +20% | 0.25 | 0.10 | 0.65 | 44.87 | 25 | 73 | 14.80 |
| CNA | Size-balance penalties -20% | 0.05 | 0.15 | 0.80 | 37.62 | 25 | 79 | 10.95 |
| CNA | Size-balance penalties +20% | 0.25 | 0.10 | 0.65 | 41.79 | 25 | 73 | 14.80 |
| RN | Default objective | 0.10 | 0.10 | 0.80 | 32.35 | 25 | 71 | 9.68 |
| RN | Singleton penalty -20% | 0.10 | 0.05 | 0.85 | 31.14 | 25 | 81 | 5.77 |
| RN | Singleton penalty +20% | 0.10 | 0.10 | 0.80 | 32.79 | 25 | 71 | 9.68 |
| RN | Level penalties -20% | 0.10 | 0.10 | 0.80 | 28.71 | 25 | 71 | 9.68 |
| RN | Level penalties +20% | 0.10 | 0.05 | 0.85 | 34.51 | 25 | 81 | 5.77 |
| RN | Size-balance penalties -20% | 0.10 | 0.05 | 0.85 | 29.34 | 25 | 81 | 5.77 |
| RN | Size-balance penalties +20% | 0.10 | 0.10 | 0.80 | 34.74 | 25 | 71 | 9.68 |

The sensitivity check supports the level-heavy conclusion but also shows that the exact ratio should not be overinterpreted. CNA is stable under these perturbations except when size-balance penalties are reduced, where a nearby level-heavier option becomes competitive. RN alternates between 10% DTW, 10% correlation, 80% level and the nearby 10% DTW, 5% correlation, 85% level option under some penalty changes. The defensible conclusion is therefore a level-heavy composite region, not one uniquely optimal ratio.

For the staffing application, level weight is not just a mathematical tuning parameter. It represents how strongly the clustering should require facilities in the same group to operate at comparable staffing intensity. Shape weights represent similarity in temporal movement. The final recommendation should balance both, rather than optimizing one at the expense of interpretability.

The numerical pattern shows that staffing level receives the largest selected weight for both outcomes. This suggests an important domain insight: for grouping nursing homes, actual staffing intensity matters more than temporal shape alone. Shape remains useful, but it should be combined with level to avoid grouping facilities that fluctuate similarly while operating at very different staffing levels.

## 9. Baseline Comparisons

A composite trajectory method should be compared against simple baselines. The table below compares the selected composite clusters with naive level-only groupings and K-means on static facility summaries. These baselines are useful controls, but they do not use the full pairwise trajectory-distance information used by the composite hierarchical clustering.

Mean shape distance is computed as the mean of cluster-level average within-cluster pairwise distances using an equal-weight normalized combination of DTW and correlation distance. Lower values indicate stronger temporal-pattern coherence. This metric is reported alongside the objective score to avoid selecting a purely level-tight but temporally incoherent clustering solution.

### CNA Baseline Comparison

| Method | Information used | Clusters | Largest cluster | Median level range | Max level range | Mean shape distance | Objective |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Selected composite clustering | Full trajectory distances: shape + level | 25 | 73 | 14.80 | 28.12 | 0.455 | 39.79 |
| Naive level tertiles | Facility mean only | 3 | 229 | 99.87 | 128.62 | 0.507 | 528.22 |
| Naive 25 level quantiles | Facility mean only | 25 | 28 | 1.50 | 89.73 | 0.507 | 39.17 |
| K-means on summary features | Static summary features only | 25 | 56 | 14.06 | 86.00 | 0.505 | 57.37 |

### RN Baseline Comparison

| Method | Information used | Clusters | Largest cluster | Median level range | Max level range | Mean shape distance | Objective |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Selected composite clustering | Full trajectory distances: shape + level | 25 | 71 | 9.68 | 20.68 | 0.527 | 32.35 |
| Naive level tertiles | Facility mean only | 3 | 229 | 20.68 | 203.45 | 0.565 | 484.08 |
| Naive 25 level quantiles | Facility mean only | 25 | 28 | 1.71 | 167.94 | 0.565 | 72.51 |
| K-means on summary features | Static summary features only | 25 | 65 | 13.36 | 108.24 | 0.565 | 66.61 |

The naive three-level baseline is too coarse: it creates very large groups and wide within-group staffing ranges. The 25-quantile level baseline can look strong on level tightness because it is built directly from facility mean staffing, but it is not a time-series clustering method and cannot distinguish facilities with similar mean levels but different temporal behavior. Its lower CNA objective is expected because the quantile baseline is directly organized around facility mean level, but it is not trajectory-aware and therefore does not address the main time-series clustering goal. The mean shape-distance column adds this missing trajectory check by summarizing within-cluster DTW/correlation-style distance. K-means on summary features is a stronger static baseline, yet it still discards the full daily trajectory-distance structure. The selected composite is therefore best interpreted as a trajectory-aware compromise: it is not always the lowest possible level-only score, but it preserves temporal information while keeping level ranges controlled.

## 10. Selected Exploratory Cluster Profiles

The following tables summarize the largest clusters from the selected clean-composite solutions. These rule-based labels support interpretation by naming the dominant staffing level and volatility pattern in each cluster. Final presentation labels can be refined after visual review of the temporal plots.

| Outcome | Selected metric | DTW weight | Correlation weight | Level weight | Objective | Clusters | Largest cluster | Median level range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNA | grid_clean_dtw25_corr10_level65 | 0.25 | 0.10 | 0.65 | 39.79 | 25 | 73 | 14.80 |
| RN | grid_clean_dtw10_corr10_level80 | 0.10 | 0.10 | 0.80 | 32.35 | 25 | 71 | 9.68 |


### CNA Primary Cluster Profiles

| Cluster | Facilities | Cluster label | Mean level | Daily volatility | Mean range | Mean CMS rating |
| --- | --- | --- | --- | --- | --- | --- |
| 25 | 73 | moderate CNA level / stable-to-moderate volatility | 131.32 | 7.30 | 16.64 | 2.99 |
| 21 | 66 | moderate CNA level / stable-to-moderate volatility | 139.75 | 9.01 | 13.83 | 3.12 |
| 17 | 63 | lower CNA level / stable-to-moderate volatility | 122.67 | 6.07 | 11.14 | 2.75 |
| 20 | 57 | moderate CNA level / stable-to-moderate volatility | 131.06 | 7.99 | 14.80 | 2.89 |
| 15 | 56 | lower CNA level / stable-to-moderate volatility | 122.39 | 6.49 | 14.06 | 2.61 |
| 22 | 55 | moderate CNA level / stable-to-moderate volatility | 136.51 | 8.41 | 17.36 | 3.20 |
| 19 | 46 | lower CNA level / stable-to-moderate volatility | 129.24 | 6.56 | 11.83 | 2.80 |
| 24 | 37 | moderate CNA level / stable-to-moderate volatility | 130.74 | 9.02 | 13.29 | 3.42 |

### RN Primary Cluster Profiles

| Cluster | Facilities | Cluster label | Mean level | Daily volatility | Mean range | Mean CMS rating |
| --- | --- | --- | --- | --- | --- | --- |
| 22 | 71 | lower RN level / stable-to-moderate volatility | 21.00 | 6.88 | 10.92 | 2.99 |
| 25 | 65 | moderate RN level / stable-to-moderate volatility | 25.28 | 7.45 | 9.91 | 2.94 |
| 12 | 60 | moderate RN level / stable-to-moderate volatility | 33.24 | 7.66 | 9.68 | 3.40 |
| 19 | 55 | lower RN level / stable-to-moderate volatility | 14.89 | 5.72 | 13.26 | 3.04 |
| 20 | 49 | moderate RN level / stable-to-moderate volatility | 27.77 | 7.50 | 10.67 | 2.79 |
| 24 | 49 | moderate RN level / stable-to-moderate volatility | 26.67 | 7.62 | 10.10 | 2.88 |
| 11 | 46 | moderate RN level / stable-to-moderate volatility | 42.38 | 9.92 | 8.32 | 3.54 |
| 18 | 40 | lower RN level / stable-to-moderate volatility / zero-day signal | 13.16 | 5.24 | 7.98 | 3.08 |

### Representative Temporal Cluster Plots

The temporal plots below show representative selected clusters. They are included to make the cluster interpretation visible rather than relying only on summary tables.

![CNA largest selected cluster](figures/temporal_cna_largest_cluster_025.png)

*Figure 9. CNA largest selected cluster. This plot shows the most common CNA trajectory group and provides a visual check that the selected composite creates interpretable facility-level patterns.*

![CNA zero-day signal cluster](figures/temporal_cna_zero_day_signal_cluster_002.png)

*Figure 10. CNA zero-day signal cluster. This one-facility cluster highlights zero-day or reporting-anomaly behavior that should be audited before operational interpretation.*

![CNA high-level cluster](figures/temporal_cna_high_level_cluster_004.png)

*Figure 11. CNA high-level cluster. This plot shows the upper-staffing CNA pattern and helps distinguish genuinely high staffing intensity from shape-only similarity.*

![RN largest selected cluster](figures/temporal_rn_largest_cluster_022.png)

*Figure 12. RN largest selected cluster. This plot shows the dominant RN trajectory group and supports interpretation of the final RN cluster profile table.*

![RN zero-day signal cluster](figures/temporal_rn_zero_day_signal_cluster_015.png)

*Figure 13. RN zero-day signal cluster. This plot makes the low/zero RN staffing signal visible, which is important for separating possible staffing problems from reporting problems.*

![RN high-level cluster](figures/temporal_rn_high_level_cluster_002.png)

*Figure 14. RN high-level cluster. This plot illustrates a multi-facility high RN staffing group, avoiding overinterpretation of a singleton high-level outlier.*

Together, these representative plots support the cluster labels: the largest CNA and RN clusters show stable moderate or lower staffing patterns, the zero-day clusters mainly function as audit flags, and the high-level clusters confirm that the composite preserves staffing-intensity differences.

## 11. Interpretation for Healthcare Staffing

The healthcare-operational value of clustering is that it converts hundreds of noisy facility trajectories into interpretable groups. A stable moderate-level group, a lower-staffing group, and a high-volatility group have different practical meanings for monitoring. CMS star ratings and other facility descriptors are not used as clustering inputs here; they are used after clustering as descriptive validation signals.

CMS star ratings provide a useful external descriptive check, but they should not be treated as proof of clinical validity. In the selected clusters, higher staffing-level groups generally have higher average ratings than lower staffing-level groups, while low-level or zero-day-signal groups tend to sit around the lower-to-moderate rating range. This pattern supports the practical meaning of the clusters without overstating the result as causal validation.

| Outcome | Cluster group | Mean staffing level | Mean CMS rating | Facilities |
| --- | --- | --- | --- | --- |
| CNA | Lowest staffing-level clusters | 92.63 | 2.90 | 74 |
| CNA | Highest staffing-level clusters | 217.38 | 3.72 | 45 |
| CNA | Zero-day signal clusters | 127.14 | 3.50 | 3 |
| RN | Lowest staffing-level clusters | 9.99 | 3.02 | 125 |
| RN | Highest staffing-level clusters | 145.24 | 4.42 | 14 |
| RN | Zero-day signal clusters | 10.63 | 3.03 | 105 |

The table below adds formal exploratory statistical checks. These tests do not establish causality, but they quantify whether CMS ratings differ across clusters and whether facility-level staffing level is associated with CMS rating.

| Outcome | Facilities with rating | Rating difference across clusters | Facility-level staffing-rating association |
| --- | --- | --- | --- |
| CNA | 682 | Kruskal-Wallis H=85.50, p=1.975e-09 | Spearman rho=0.296, p=3.135e-15 |
| RN | 682 | Kruskal-Wallis H=71.55, p=7.004e-07 | Spearman rho=0.233, p=7.068e-10 |

Clusters with nontrivial zero-day fractions should be interpreted carefully. They may represent true low staffing, reporting gaps, or data-quality problems. Rather than silently removing them, the clustering output isolates these facilities for review, which can be useful for data auditing.

| Outcome | Cluster | Facilities | Cluster label | Zero-day fraction | Mean level | Mean CMS rating |
| --- | --- | --- | --- | --- | --- | --- |
| CNA | 2 | 1 | lower CNA level / high volatility / zero-day signal | 0.319 | 88.70 | 2.00 |
| CNA | 9 | 2 | higher CNA level / high volatility / zero-day signal | 0.044 | 165.57 | 5.00 |
| RN | 15 | 2 | lower RN level / stable-to-moderate volatility / zero-day signal | 0.846 | 1.50 | 4.00 |
| RN | 16 | 6 | lower RN level / stable-to-moderate volatility / zero-day signal | 0.222 | 7.62 | 2.33 |
| RN | 17 | 22 | lower RN level / stable-to-moderate volatility / zero-day signal | 0.048 | 12.81 | 2.64 |
| RN | 23 | 35 | lower RN level / stable-to-moderate volatility / zero-day signal | 0.012 | 18.08 | 3.09 |
| RN | 18 | 40 | lower RN level / stable-to-moderate volatility / zero-day signal | 0.010 | 13.16 | 3.08 |

## 12. Implications for Later Prediction

The clustering analysis prepares a foundation for downstream predictive modeling without performing prediction in this report. Well-defined clusters can support information sharing by grouping facilities with similar staffing dynamics before forecasting. In later modeling studies, cluster membership can be used to stratify models, share information among similar facilities, or define facility subgroups for Bayesian or deep learning approaches.

## 13. Limitations and Next Steps

- The selected weights are optimal within the evaluated 5% grid, not proven globally optimal over all possible continuous weights.
- The objective-score coefficients are transparent but partly subjective. Penalty-weight sensitivity supports the level-heavy region, but the exact selected ratio should be confirmed with broader sensitivity analysis.
- The analysis uses Florida Q2 2025. Temporal robustness should be checked on another quarter, such as Q3 2025, before claiming the weights are stable.
- The exploratory pipeline retains observed zero-day and extreme daily values. A confirmatory analysis should rerun the distance matrices under prespecified winsorization and zero-day exclusion rules.
- Naive baselines show that pure level stratification can be competitive on level-tightness metrics, especially when many level quantiles are allowed. The composite method is justified by preserving trajectory-shape information, so future evaluation should include both level-tightness and temporal-pattern criteria.
- The Euclidean redundancy check does not show strong pairwise redundancy between raw and standardized Euclidean distances in this dataset, but the cleaner three-component composite is still easier to defend as the primary metric because it performs well and has clearer interpretation.
- Cluster labels are rule-based interpretive labels and should be manually reviewed with temporal plots.
- Zero-day clusters may reflect poor staffing, missing reports, or data-quality anomalies; these facilities should be audited before using the clusters as predictive-model strata.
- Additional descriptive validation and confounding assessment can be strengthened using ownership, bed size, chain status, county, deficiencies, staffing-star variables, and resident case-mix measures.

## 14. Conclusion

The results support the main research story: single metrics are interpretable but incomplete, while composite metrics combine complementary trajectory information and better match the staffing application. The recommended primary clustering metric is the clean three-component composite. For CNA, the selected weights are 25% DTW, 10% correlation, and 65% level difference, producing 25 clusters with a median within-cluster level range of 14.80. For RN, the selected weights are 10% DTW, 10% correlation, and 80% level difference, producing 25 clusters with a median within-cluster level range of 9.68. Penalty sensitivity suggests these should be treated as representative choices from a level-heavy composite region rather than universal constants. Raw Euclidean remains useful as a sensitivity analysis for absolute pointwise-distance comparison, but the primary manuscript story is cleaner without including both Euclidean variants in the final composite.
