# Nursing-home staffing forecasting

The project is organized by week. Each week keeps its scripts, reading material,
and saved results together.

```text
dataset/                 Original data — unchanged
dataset.zip              Original data archive — unchanged
week 1/
  code/
  documents/
  visualizations/
...
week 9.5/
week 10/
week 10.5/
week 11/
week 12/
  code/
  documents/
  visualizations/
```

Open [the Week 12 main report](week%2012/documents/week12_main_report.html)
for the latest study. The PDF is in the same documents folder.
The latest main HTML report contains its figures, so it can be uploaded on its own.

- **code:** scripts, model settings, and instructions for running that week's work.
- **documents:** main reports, appendices, notes, and editable report text.
- **visualizations:** figures and the saved outputs behind them, including predictions,
  metrics, fitted models, and run records where available.

Run commands from this project folder. For example:

```sh
python3 "week 12/code/run_week12.py" --help
```

The folder change does not rerun any experiment or change its results. Original
run records still describe the paths used at the time. `.project-layout/` records
the old-to-new paths and hashes; it also keeps copies of text files whose paths
were updated. Frozen-file checks in Weeks 11–12 recognize only these recorded
layout edits and still reject later unrecorded changes.

Some weeks include an `archives/` folder. Its ZIP files are the original packages
from before the folder change, kept unchanged as historical snapshots. Use the
unpacked folders above for the current layout.

For later work, follow the same pattern: `week 13/code`, `week 13/documents`, and
`week 13/visualizations`. Keep shared data in the root `dataset` folder.
