# Week 15: validation comparisons, lock, calibration (toward the Dec 18 milestone)

Builds on Week 14 (data check, 676-home cohort, first benchmark). Same homes,
same validation dates (Oct 7 – Dec 31, 2025), same horizons (1, 3, 7 days).

## Progress against the plan

| Milestone | What it needs | Status |
| --- | --- | --- |
| Nov 30 | Data check, cohort | Done in Week 14 |
| Dec 4 | First statewide validation benchmark | Done in Week 14 |
| Dec 11 | Tuning, neural models, recursive vs direct, extra inputs | Done |
| ~Dec 15 | Lock design, refit on 2025, forecast ranges from Jan–Mar 2026 | Done (lock v2, includes MLP/LSTM) |
| Dec 18 | One-time Apr–Jun 2026 test | Done (run once on Dec 11, after lock v2) |

**Current position: all milestones up to Dec 18 done. The one-time test has been run; do not rerun it with changed methods.** Details in `documents/week15_status.md`; results in `documents/week15_report.pdf`.

## Steps (run from the project root, in order)

```sh
python3 "week 15/code/01_validation_tune.py"        # tune Ridge / random forest
python3 "week 15/code/02_validation_strategy.py"    # recursive vs direct
python3 "week 15/code/03_validation_features.py"    # extra inputs, one change at a time
"week 15/.venv/bin/python" "week 15/code/04_validation_neural.py"   # MLP / LSTM (PyTorch venv)
python3 "week 15/code/05_validation_summary.py"     # tables, groups, selection rules
python3 "week 15/code/06_lock_refit_calibrate.py"   # lock, refit, Jan–Mar 2026 ranges
"week 15/.venv/bin/python" "week 15/code/07_test.py" --confirm-open-test   # Apr–Jun 2026, once (done)
python3 "week 15/code/09_test_analysis.py"         # test tables and figure (reads saved results)
"week 15/.venv/bin/python" "week 15/code/08_report.py"   # report
```

Steps 4, 6 and 7 need PyTorch: use `week 15/.venv/bin/python` (a venv with system packages plus torch 2.15.0).
`common.py` holds the shared data loading, scaling, forecasting and scoring.
It reproduces the Week 14 validation MAE exactly.

## Benchmark v3 (after the Week 14 meeting: comprehensiveness)

Dr. Li asked for a comprehensive comparison on four axes (models, metrics, data strategy, features), plus model rankings by type of home and task. Benchmark v3 extends Week 15 to:

- 39 configurations of 24 algorithms, plus Chronos-Bolt (zero-shot foundation model);
- six feature groups;
- point, relative and interval metrics, plus rankings;
- groups by size, ownership, quality tier (low 1–2 / medium 3 / high 4–5 stars, for both the CMS staffing rating and the overall rating), region and urban/rural;
- a one-feature-at-a-time screening of the 81-feature pool (correlation, permutation importance, redundancy filter).

The design is in `documents/benchmark_v3_design.md`. The run order is below; `run_v3.sh` uses the venv and PyTorch's OpenMP for XGBoost.

```sh
week\ 15/code/run_v3.sh 10_v3_validation.py --stage tune      # then: strategy, features, ts, nn
week\ 15/code/run_v3.sh 11_v3_final.py                         # lock v3, refit on 2025, forecast Jan–Jun 2026
week\ 15/code/run_v3.sh 15_v3_chronos.py --period validation   # zero-shot foundation model (also --period final)
week\ 15/code/run_v3.sh 16_v3_feature_screening.py            # per-feature screening (2025 data only)
week\ 15/code/run_v3.sh 17_v3_chronos_context.py              # Chronos with 28/14-day input (ablation)
week\ 15/code/run_v3.sh 18_v3_selection_rules.py               # choosing a model by type of home; per-home gain
week\ 15/code/run_v3.sh 12_v3_analysis.py                      # metrics, ranks, rankings by group
week\ 15/code/run_v3.sh 14_v3_report.py                        # documents/week15_benchmark_v3.{md,html,pdf}
week\ 15/.venv/bin/python week\ 15/code/13_pipeline_figure.py  # Figure 1 (pipeline)
```

Code for v3 is in `code/bench/`: `data.py` (groups, calendar, home characteristics), `engine.py` (features, model zoo, local/pooled, recursive/direct) and `ts.py` (ARIMA/SARIMA/ETS). `neural.py` adds GRU, CNN and Transformer.

Manuscript skeleton (Word, IISE format until the official template arrives): `manuscript/IISE2027_manuscript_skeleton.docx`, built by `code/make_manuscript_skeleton.cjs`. It holds the settled data and method facts, outlines for the sections co-authors lead, and marked blanks; current results live in the benchmark v3 report.

## Folders

- `code/`: the scripts above.
- `visualizations/validation/`: validation metrics, choices and saved forecasts.
- `visualizations/lock/`: design lock, calibration forecasts, forecast-range widths.
- `visualizations/test/`: written only by step 7.
- `documents/`: report and status note.
