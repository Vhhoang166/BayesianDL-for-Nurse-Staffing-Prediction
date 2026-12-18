# Q4 2025 validation benchmark (first statewide run)

676 facilities (cohort with complete 2025 data). Fit on target days 2025-01-15 to 2025-09-30 with a 14-day window; daily origins 2025-09-30 to 2025-12-30; recursive H3/H7. All methods scored on the same 86 target dates (2025-10-07 to 2025-12-31), 58,136 facility-date pairs per horizon. No 2026 data were read. Settings are fixed defaults, not tuned. Q4 is validation, not the final test.

## MAE (CNA minutes per resident-day)

| method | MAE H1 | MAE H3 | MAE H7 |
| --- | --- | --- | --- |
| Persistence | 7.77 | 9.43 | 8.4 |
| Seasonal naive | 8.4 | 8.4 | 8.4 |
| Ridge · Local | 6.4 | 6.93 | 7.17 |
| Ridge · Global (raw scale) | 6.28 | 6.77 | 7.01 |
| Ridge · Global (per-facility normalized) | 6.37 | 6.91 | 7.2 |
| RF · Local | 6.79 | 7.25 | 7.47 |
| RF · Global (raw scale) | 6.24 | 6.73 | 6.98 |
| RF · Global (per-facility normalized) | 6.32 | 6.83 | 7.08 |

Seasonal naive predicts y(target − 7) at every horizon, so its error is identical across horizons; persistence at H7 equals seasonal naive for the same reason.

![Local-Global gain by size](../figures/01_local_global_gain_by_size.png)

## Local − Global gain

Gain = Local MAE − Global MAE per facility; better / worse use a ±0.5 minute descriptive threshold.

| family | global_scope | horizon | size_group | facilities | mean_gain | median_gain | better / tie / worse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF | Global (per-facility normalized) | 1 | All | 676 | 0.47 | 0.22 | 187 / 470 / 19 |
| RF | Global (per-facility normalized) | 3 | All | 676 | 0.42 | 0.16 | 171 / 480 / 25 |
| RF | Global (per-facility normalized) | 7 | All | 676 | 0.4 | 0.17 | 179 / 461 / 36 |
| RF | Global (per-facility normalized) | 1 | ≤100 beds | 166 | 0.63 | 0.27 | 56 / 97 / 13 |
| RF | Global (per-facility normalized) | 3 | ≤100 beds | 166 | 0.59 | 0.18 | 57 / 97 / 12 |
| RF | Global (per-facility normalized) | 7 | ≤100 beds | 166 | 0.5 | 0.16 | 57 / 96 / 13 |
| RF | Global (per-facility normalized) | 1 | 101–120 beds | 323 | 0.39 | 0.22 | 84 / 236 / 3 |
| RF | Global (per-facility normalized) | 3 | 101–120 beds | 323 | 0.32 | 0.16 | 70 / 242 / 11 |
| RF | Global (per-facility normalized) | 7 | 101–120 beds | 323 | 0.32 | 0.17 | 77 / 230 / 16 |
| RF | Global (per-facility normalized) | 1 | >120 beds | 187 | 0.46 | 0.2 | 47 / 137 / 3 |
| RF | Global (per-facility normalized) | 3 | >120 beds | 187 | 0.44 | 0.17 | 44 / 141 / 2 |
| RF | Global (per-facility normalized) | 7 | >120 beds | 187 | 0.44 | 0.18 | 45 / 135 / 7 |
| RF | Global (raw scale) | 1 | All | 676 | 0.55 | 0.18 | 191 / 458 / 27 |
| RF | Global (raw scale) | 3 | All | 676 | 0.52 | 0.14 | 173 / 462 / 41 |
| RF | Global (raw scale) | 7 | All | 676 | 0.5 | 0.14 | 185 / 419 / 72 |
| RF | Global (raw scale) | 1 | ≤100 beds | 166 | 0.77 | 0.24 | 55 / 97 / 14 |
| RF | Global (raw scale) | 3 | ≤100 beds | 166 | 0.78 | 0.18 | 53 / 92 / 21 |
| RF | Global (raw scale) | 7 | ≤100 beds | 166 | 0.77 | 0.18 | 56 / 86 / 24 |
| RF | Global (raw scale) | 1 | 101–120 beds | 323 | 0.44 | 0.19 | 84 / 232 / 7 |
| RF | Global (raw scale) | 3 | 101–120 beds | 323 | 0.39 | 0.13 | 72 / 237 / 14 |
| RF | Global (raw scale) | 7 | 101–120 beds | 323 | 0.37 | 0.17 | 85 / 212 / 26 |
| RF | Global (raw scale) | 1 | >120 beds | 187 | 0.53 | 0.15 | 52 / 129 / 6 |
| RF | Global (raw scale) | 3 | >120 beds | 187 | 0.52 | 0.12 | 48 / 133 / 6 |
| RF | Global (raw scale) | 7 | >120 beds | 187 | 0.47 | 0.08 | 44 / 121 / 22 |
| Ridge | Global (per-facility normalized) | 1 | All | 676 | 0.03 | 0.06 | 64 / 551 / 61 |
| Ridge | Global (per-facility normalized) | 3 | All | 676 | 0.02 | 0.06 | 73 / 530 / 73 |
| Ridge | Global (per-facility normalized) | 7 | All | 676 | -0.03 | 0.06 | 76 / 516 / 84 |
| Ridge | Global (per-facility normalized) | 1 | ≤100 beds | 166 | -0.07 | -0.01 | 22 / 121 / 23 |
| Ridge | Global (per-facility normalized) | 3 | ≤100 beds | 166 | -0.15 | 0.04 | 22 / 120 / 24 |
| Ridge | Global (per-facility normalized) | 7 | ≤100 beds | 166 | -0.27 | -0.01 | 18 / 120 / 28 |
| Ridge | Global (per-facility normalized) | 1 | 101–120 beds | 323 | 0.08 | 0.09 | 24 / 281 / 18 |
| Ridge | Global (per-facility normalized) | 3 | 101–120 beds | 323 | 0.05 | 0.07 | 32 / 264 / 27 |
| Ridge | Global (per-facility normalized) | 7 | 101–120 beds | 323 | 0.02 | 0.07 | 35 / 259 / 29 |
| Ridge | Global (per-facility normalized) | 1 | >120 beds | 187 | 0.04 | 0.0 | 18 / 149 / 20 |
| Ridge | Global (per-facility normalized) | 3 | >120 beds | 187 | 0.09 | 0.02 | 19 / 146 / 22 |
| Ridge | Global (per-facility normalized) | 7 | >120 beds | 187 | 0.12 | 0.04 | 23 / 137 / 27 |
| Ridge | Global (raw scale) | 1 | All | 676 | 0.12 | 0.04 | 88 / 546 / 42 |
| Ridge | Global (raw scale) | 3 | All | 676 | 0.16 | 0.0 | 111 / 496 / 69 |
| Ridge | Global (raw scale) | 7 | All | 676 | 0.16 | -0.04 | 119 / 467 / 90 |
| Ridge | Global (raw scale) | 1 | ≤100 beds | 166 | 0.1 | 0.04 | 31 / 115 / 20 |
| Ridge | Global (raw scale) | 3 | ≤100 beds | 166 | 0.13 | -0.02 | 37 / 100 / 29 |
| Ridge | Global (raw scale) | 7 | ≤100 beds | 166 | 0.14 | -0.12 | 39 / 90 / 37 |
| Ridge | Global (raw scale) | 1 | 101–120 beds | 323 | 0.13 | 0.07 | 34 / 277 / 12 |
| Ridge | Global (raw scale) | 3 | 101–120 beds | 323 | 0.13 | 0.0 | 44 / 258 / 21 |
| Ridge | Global (raw scale) | 7 | 101–120 beds | 323 | 0.1 | -0.02 | 44 / 246 / 33 |
| Ridge | Global (raw scale) | 1 | >120 beds | 187 | 0.13 | 0.02 | 23 / 154 / 10 |
| Ridge | Global (raw scale) | 3 | >120 beds | 187 | 0.22 | 0.02 | 30 / 138 / 19 |
| Ridge | Global (raw scale) | 7 | >120 beds | 187 | 0.26 | -0.05 | 36 / 131 / 20 |

## Runtime (8 CPU cores, n_jobs=-1)

| configuration | fit + predict seconds |
| --- | --- |
| Ridge · Local | 2.1 |
| Ridge · Global (raw scale) | <0.1 |
| Ridge · Global (per-facility normalized) | <0.1 |
| RF · Local | 14.1 |
| RF · Global (raw scale) | 38.6 |
| RF · Global (per-facility normalized) | 38.6 |
