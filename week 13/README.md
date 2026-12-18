# Week 13: Local versus Global CNA forecasting

Start with `documents/week13_main_report.pdf` or the standalone HTML version. The Vietnamese meeting notes and Markdown source are in `documents/`.

The primary comparison holds the 14-day CNA history and forecast task fixed across scopes for Ridge AR, random forest, MLP, LSTM and 1D CNN. It compares 15 separately fitted Local models against one Global model per family and seed, using the same 15 Week 12 targets. The supplemental comparisons add same-window summaries to MLP and a frozen January 1 resident census to the Global models. The Week 12 follow-up uses existing selected peers and distances; it does not rebuild clusters or change Week 12.

## Reproduce from the project root

Use Python 3.13 and the package versions recorded in `visualizations/protocol.json`. Dependencies: NumPy, pandas, scikit-learn, SciPy, joblib, PyTorch (CPU) and Matplotlib. The report exporter additionally uses Node, Playwright and Chrome. `WEEK13_CHROME` overrides the default macOS Chrome path.

```sh
python 'week 13/code/run_week13.py' --root . --out 'week 13/reproduction/visualizations'
```

Training requires the 2024 quarterly Florida CSVs under `dataset/` and the Week 12 cohort file. The runner refuses to replace an existing run. To rebuild the report from the delivered results without retraining:

```sh
python 'week 13/code/build_week13_report.py' --root . --week 'week 13'
node 'week 13/code/export_week13_pdf.cjs' 'week 13/documents/week13_main_report.html'
```

The report builder also needs the frozen Week 12 peer selection, distance matrices, development history and paired gains in `week 12/visualizations/`. The HTML embeds all figures; the Markdown uses relative paths to the figures. Re-export the PDF after rebuilding the HTML.

## Results and audit trail

- `q3_candidate_scores.csv`: per-facility and per-horizon validation metrics for every setting, scope and seed.
- `q3_selection_lock.json`, `q4_model_lock.json`: selected settings, checksums, train-only scaling parameters and final estimator registry written before Q4 was loaded.
- `q4_predictions.csv.gz`: forecast origin, target date, actual, prediction, facility, horizon, family, scope, scenario and seed.
- `q4_summary.csv`, `q4_metrics_facility_seed.csv`, `q4_gains.csv`, `seed_sensitivity.csv`: summary and paired metrics; MAPE excludes actuals at or below 1.
- `models/`: CPU PyTorch state dictionaries (`.pt`) or scikit-learn estimators (`.joblib`). Only deserialize trusted artifacts. The lock contains each model's scaler and setting.
- `week12_selected_peer_distances.csv`, `week12_similarity_and_gain.csv`: 25 selected peer pairs, normalized distance components and all 15 targets' gains at H1–H3.
- `verification.json`, `report_checks.json`: window, origin, matching, checksum and metric reconciliation checks.
- `checkpoint_replay.json`: full prediction replay from saved estimators, using `python 'week 13/code/replay_week13.py' --root . --out 'week 13/visualizations'`.

This is a retrospective 2024 assessment, not prospective validation. No Week 13 interval estimates were fitted. The January 1 census is an occupancy proxy, not bed capacity or a substitute for date-verified ownership or quality data.
