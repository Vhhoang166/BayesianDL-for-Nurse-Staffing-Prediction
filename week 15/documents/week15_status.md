# Week 15 status (updated Dec 11, 2026)

**Reached:** the Dec 15 milestone. The design is locked (lock v2, including MLP and LSTM), every method is refit on 2025, and forecast ranges are built from Jan–Mar 2026.
**Dec 18 milestone: done.** The one-time Apr–Jun 2026 test was run on Dec 11 after lock v2. It must not be rerun with changed methods.

| Step | Script | Status | Output |
| --- | --- | --- | --- |
| 1. Tune Ridge / random forest | `01_validation_tune.py` | Done | `visualizations/validation/tuned_settings.json` |
| 2. Recursive vs direct | `02_validation_strategy.py` | Done | `strategy_choice.json` |
| 3. Extra inputs | `03_validation_features.py` | Done | `features_choice.json` |
| 4. MLP / LSTM | `04_validation_neural.py` | Done (run with `week 15/.venv/bin/python`, PyTorch 2.15.0) | `neural_pooled.csv` |
| 5. Tables, groups, selection rules | `05_validation_summary.py` | Done (14 methods) | `validation_main_table.csv`, `validation_groups.csv`, `selection_rules_validation.json` |
| 6. Lock, refit on 2025, Jan–Mar 2026 ranges | `06_lock_refit_calibrate.py` | Done (lock v2) | `visualizations/lock/` |
| 7. Apr–Jun 2026 test | `07_test.py` | Done (once) | `visualizations/test/` |
| 8. Test summary | `09_test_analysis.py` | Done | `test_main_table.csv`, `test_rules.csv`, `test_intervals.csv`, `test_groups.csv` |
| Report | `08_report.py` | Done | `documents/week15_report.{md,html,pdf}` |

`visualizations/lock_v1_no_neural/` keeps the first lock (without MLP/LSTM) for the record. It was replaced before any test data were opened.

## How the test was run

```sh
"week 15/.venv/bin/python" "week 15/code/07_test.py" --confirm-open-test
```

The script checked the lock hashes and reproduced all 14 methods' stored Jan–Mar 2026 forecasts from a fresh refit (largest difference 1e-13 minutes). Only then did it download Apr–Jun 2026 (62,790 Florida rows). 675 homes were scored, with 57,323 / 57,315 / 57,299 pairs at 1 / 3 / 7 days ahead.

One scoring fix was made after the lock but before the test data were opened: the "best per home" reference row now uses the same pair weighting as the three rules. The methods, rules and ranges were not changed.

## Checks done

- `common.py` reproduces the Week 14 validation MAE exactly.
- Every validation comparison is scored on the same 676 homes × 86 dates.
- Jan–Mar 2026: 672 of 676 homes present, all days valid; 56,448 calibration pairs per horizon; all 672 homes have ranges.
- Apr–Jun 2026 (`dataset/pbj_fl_2026q2.csv`) was downloaded only by the test script, after the reproduction check.

## Benchmark v3 (after the Week 14 meeting; updated Dec 12, 2026)

**Status: done.** 40 configurations (22 methods) were compared on validation, locked (lock v3; Chronos added in an addendum), refit on 2025, and scored on Jan–Mar and Apr–Jun 2026.

| Step | Script | Status | Output |
| --- | --- | --- | --- |
| Design | — | Written before fitting | `documents/benchmark_v3_design.md` |
| Validation: tune, strategy, features, ARIMA/SARIMA/ETS, neural | `10_v3_validation.py` | Done | `visualizations/v3/validation/` |
| Lock v3, refit, 2026 forecasts (39 models) | `11_v3_final.py` | Done | `visualizations/v3/final/` |
| Chronos-Bolt zero-shot (validation and 2026) | `15_v3_chronos.py` | Done | `final/lock_v3_addendum.json` |
| Per-feature screening (81 → 66 → 20; final models keep all 81) | `16_v3_feature_screening.py` | Done | `validation/feature_screening.{csv,json}` |
| Chronos with 28- and 14-day input (ablation, not a candidate) | `17_v3_chronos_context.py` | Done | `visualizations/v3/ablation/` |
| Selection rules by type of home (v3), per-home gain of pooling, strategy and scaling tables | `18_v3_selection_rules.py` | Done | `visualizations/v3/analysis/selection_rules.*`, `per_home_gain.csv` |
| Metrics, ranks, observed rankings by group (incl. CMS staffing rating) | `12_v3_analysis.py` | Done | `visualizations/v3/analysis/` |
| Report | `14_v3_report.py` | Done | `documents/week15_benchmark_v3.{md,html,pdf}` |
| Pipeline figure | `13_pipeline_figure.py` | Done | `visualizations/figures/v3_00_pipeline.png` |
| Manuscript skeleton (facts, outlines, blanks for co-authors) | `make_manuscript_skeleton.cjs` | Done | `manuscript/IISE2027_manuscript_skeleton.docx` |

Checks:
- Statistical models: forecasts did not change when data after the forecast day were replaced with junk values.
- Chronos: the same leakage check gave a difference of 0.0.
- Every model is scored on identical home-day pairs within each period.

Use of the 2026 quarters: Jan–Mar 2026 gives point-forecast errors outside the training period and calibrates the intervals (interval quality is not judged on it). Apr–Jun 2026 scores points and intervals, but it had been opened once before (lock v2, 14 models). The v3 choices came from validation only; Chronos was added after lock v3 (addendum).

The run was interrupted once, after 36 of 39 final models. It was resumed with the same lock; the lock check confirmed that the candidates were unchanged.
