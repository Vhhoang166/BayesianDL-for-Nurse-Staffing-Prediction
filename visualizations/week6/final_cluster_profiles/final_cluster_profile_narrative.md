# Week 6 Final Cluster Profile Narrative

This file summarizes the final exploratory cluster profiles generated after the Week 6 clustering rerun.
It is descriptive only; it does not train or evaluate predictive, deep learning, or transfer learning models.
These outputs prepare a cleaner later modeling stage by first making the clusters understandable.

## CNA primary recommendation

- Scenario folder: `compare_cna_combo_all_leveltight_complete_t0p225`
- Metric: `combo_all_leveltight`
- Formula: `0.10*dtw_z + 0.10*corr_z + 0.10*euclidean_z + 0.35*euclidean_raw + 0.35*level_diff`
- Number of clusters profiled: `34`
- Clusters flagged for manual review: `13`

Largest clusters:

- Cluster 26: lower CNA level / stable-to-moderate volatility; n=83, mean level=129.99, volatility=7.45, level range=18.81, mean rating 2.89, most common county Palm Beach.
- Cluster 31: moderate CNA level / stable-to-moderate volatility; n=70, mean level=137.30, volatility=8.47, level range=21.38, mean rating 3.34, most common county Miami-Dade.
- Cluster 21: lower CNA level / stable-to-moderate volatility; n=56, mean level=127.72, volatility=6.47, level range=14.24, mean rating 2.95, most common county Pinellas.
- Cluster 33: moderate CNA level / stable-to-moderate volatility; n=54, mean level=143.99, volatility=10.79, level range=22.25, mean rating 3.30, most common county Miami-Dade.
- Cluster 24: lower CNA level / stable-to-moderate volatility; n=46, mean level=125.53, volatility=7.44, level range=19.48, mean rating 2.93, most common county Pinellas.
- Cluster 18: lower CNA level / stable-to-moderate volatility; n=44, mean level=125.16, volatility=6.80, level range=17.97, mean rating 2.73, most common county Palm Beach.
- Cluster 20: lower CNA level / stable-to-moderate volatility; n=42, mean level=129.61, volatility=6.85, level range=19.64, mean rating 2.90, most common county Palm Beach.
- Cluster 17: lower CNA level / stable-to-moderate volatility; n=33, mean level=119.66, volatility=6.40, level range=13.00, mean rating 2.58, most common county Pinellas.

Manual-review priorities:

- Cluster 32: moderate CNA level / stable-to-moderate volatility; n=21, zero-day fraction=0.000, range=23.70.
- Cluster 13: higher CNA level / stable-to-moderate volatility; n=15, zero-day fraction=0.000, range=26.63.
- Cluster 29: moderate CNA level / stable-to-moderate volatility; n=15, zero-day fraction=0.000, range=23.78.
- Cluster 5: higher CNA level / high volatility; n=5, zero-day fraction=0.000, range=24.08.
- Cluster 10: higher CNA level / stable-to-moderate volatility; n=5, zero-day fraction=0.000, range=26.13.
- Cluster 3: higher CNA level / high volatility; n=4, zero-day fraction=0.000, range=23.66.
- Cluster 6: higher CNA level / high volatility; n=4, zero-day fraction=0.000, range=6.74.
- Cluster 1: higher CNA level / high volatility; n=3, zero-day fraction=0.000, range=9.01.

## CNA smaller-cluster sensitivity

- Scenario folder: `compare_cna_dtw_z_complete_t65p669`
- Metric: `dtw_z`
- Formula: `dtw_z`
- Number of clusters profiled: `25`
- Clusters flagged for manual review: `9`

Largest clusters:

- Cluster 6: higher CNA level / stable-to-moderate volatility; n=83, mean level=142.75, volatility=9.60, level range=167.04, mean rating 3.48, most common county Miami-Dade.
- Cluster 15: moderate CNA level / stable-to-moderate volatility; n=54, mean level=141.17, volatility=9.15, level range=113.82, mean rating 3.26, most common county Miami-Dade.
- Cluster 18: moderate CNA level / stable-to-moderate volatility; n=50, mean level=138.50, volatility=8.61, level range=110.12, mean rating 3.24, most common county Pinellas.
- Cluster 25: moderate CNA level / stable-to-moderate volatility; n=46, mean level=142.54, volatility=10.70, level range=115.79, mean rating 3.22, most common county Pinellas.
- Cluster 3: moderate CNA level / stable-to-moderate volatility; n=36, mean level=135.55, volatility=9.04, level range=67.29, mean rating 3.24, most common county Miami-Dade.
- Cluster 5: moderate CNA level / stable-to-moderate volatility; n=36, mean level=138.13, volatility=9.52, level range=142.43, mean rating 3.36, most common county Palm Beach.
- Cluster 13: lower CNA level / stable-to-moderate volatility; n=36, mean level=134.28, volatility=7.48, level range=53.81, mean rating 3.08, most common county Palm Beach.
- Cluster 23: higher CNA level / high volatility; n=36, mean level=144.36, volatility=11.07, level range=122.87, mean rating 2.83, most common county Sarasota.

Manual-review priorities:

- Cluster 6: higher CNA level / stable-to-moderate volatility; n=83, zero-day fraction=0.000, range=167.04.
- Cluster 23: higher CNA level / high volatility; n=36, zero-day fraction=0.000, range=122.87.
- Cluster 22: higher CNA level / high volatility; n=33, zero-day fraction=0.000, range=142.90.
- Cluster 24: higher CNA level / stable-to-moderate volatility; n=32, zero-day fraction=0.000, range=145.45.
- Cluster 4: higher CNA level / high volatility; n=20, zero-day fraction=0.009, range=148.79.
- Cluster 2: higher CNA level / high volatility / zero-day signal; n=8, zero-day fraction=0.040, range=143.77.
- Cluster 21: moderate CNA level / high volatility; n=6, zero-day fraction=0.000, range=52.08.
- Cluster 7: lower CNA level / high volatility; n=4, zero-day fraction=0.003, range=110.32.

## RN primary recommendation

- Scenario folder: `compare_rn_grid_dtwz20_euclideanraw20_leveldiff60_complete_t0p147`
- Metric: `grid_dtwz20_euclideanraw20_leveldiff60`
- Formula: `0.20*dtw_z + 0.20*euclidean_raw + 0.60*level_diff`
- Number of clusters profiled: `25`
- Clusters flagged for manual review: `14`

Largest clusters:

- Cluster 12: lower RN level / stable-to-moderate volatility; n=80, mean level=23.12, volatility=7.28, level range=7.90, mean rating 3.05, most common county Hillsborough.
- Cluster 16: moderate RN level / stable-to-moderate volatility; n=69, mean level=27.12, volatility=7.59, level range=10.41, mean rating 2.88, most common county Pinellas.
- Cluster 19: moderate RN level / stable-to-moderate volatility; n=69, mean level=34.99, volatility=8.45, level range=11.46, mean rating 3.26, most common county Orange.
- Cluster 23: lower RN level / stable-to-moderate volatility / zero-day signal; n=69, mean level=14.10, volatility=5.52, level range=11.12, mean rating 3.09, most common county Pinellas.
- Cluster 15: lower RN level / stable-to-moderate volatility; n=56, mean level=19.97, volatility=6.57, level range=8.99, mean rating 3.04, most common county Pinellas.
- Cluster 17: moderate RN level / stable-to-moderate volatility; n=49, mean level=43.67, volatility=9.44, level range=10.38, mean rating 3.16, most common county Palm Beach.
- Cluster 18: moderate RN level / stable-to-moderate volatility; n=47, mean level=38.40, volatility=8.61, level range=13.50, mean rating 3.40, most common county Palm Beach.
- Cluster 24: lower RN level / stable-to-moderate volatility; n=47, mean level=17.02, volatility=6.30, level range=9.97, mean rating 2.70, most common county Pinellas.

Manual-review priorities:

- Cluster 23: lower RN level / stable-to-moderate volatility / zero-day signal; n=69, zero-day fraction=0.012, range=11.12.
- Cluster 18: moderate RN level / stable-to-moderate volatility; n=47, zero-day fraction=0.000, range=13.50.
- Cluster 25: lower RN level / stable-to-moderate volatility / zero-day signal; n=30, zero-day fraction=0.060, range=9.48.
- Cluster 11: higher RN level / stable-to-moderate volatility; n=24, zero-day fraction=0.000, range=13.55.
- Cluster 6: higher RN level / stable-to-moderate volatility; n=10, zero-day fraction=0.000, range=19.03.
- Cluster 5: higher RN level / high volatility; n=7, zero-day fraction=0.000, range=15.85.
- Cluster 20: lower RN level / stable-to-moderate volatility / zero-day signal; n=5, zero-day fraction=0.013, range=7.10.
- Cluster 7: higher RN level / high volatility; n=4, zero-day fraction=0.003, range=2.85.

## CNA reporting recommendation

Use the current best objective result as the main exploratory result after rerun.
Because the objective now includes cluster count, size balance, and within-cluster level tightness, the selected result should better match the requirement that facilities in the same cluster have similar staffing levels.
Keep the `dtw_z + complete` CNA result as a sensitivity result because it isolates shape-based clustering.

## What this fixes

- Adds cluster-by-cluster narratives for the final CNA and RN scenarios.
- Adds a presentation-ready cluster profile table for the final scenarios.
- Flags clusters with high volatility, wide ranges, or nontrivial zero-day fractions.
- Adds comparison with available CMS descriptive variables beyond `overall_rating` when the rating file is present.

## What still needs human interpretation

- The generated labels are rule-based draft labels, not final manuscript names.
- Clusters flagged for review should be checked against their temporal PNGs.
- The advisor should confirm whether to present the CNA sensitivity result in the main text or appendix.
