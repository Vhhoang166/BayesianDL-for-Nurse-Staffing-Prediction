# Code — Week 10

[Open the main HTML report first](../documents/week10_main_report.html).
It contains the experiment design, main figures, findings, and next steps.

To rebuild figures and reports from saved results, run these commands from the repository root:

`python3 "week 10/code/create_week10_figures.py"`

`python3 "week 10/code/build_week10_reports.py"`

These two commands do not fit models, tune settings, or change the prediction/metric CSV files.
The report builder also recreates the folder guide and the grouped Results index.

To rerun the full experiment instead, install `requirements-week10.txt` and run `run_week10.sh`.
The model fitting, tuning, forecasting, and scoring logic is unchanged by the reading-package update.

The scripts are split by task under `src/`: data, features, models, forecasting, scoring, checks, training-fit diagnostics, and plots.
