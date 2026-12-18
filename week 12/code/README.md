# Week 12 code: local ARX and peer-history inputs

The saved experiment is complete. This review adds reporting diagnostics; it does
not fit new models, choose new peers, tune on Q4 or recalibrate the intervals.

## Start with the current delivery

Use `week12_delivery.zip`, not the old ZIPs under `archives/`. Extract the whole
package, keeping its `week 12`, `dataset`, `.project-layout` and earlier-week
dependency folders together. Read the included `READ_ME_FIRST.md` for full commands.
The main report PDF and HTML are standalone; the HTML embeds its figures and equations.

From the extraction root, a standard-library-only check is:

```sh
python3 "week 12/code/verify_week12_delivery.py" --root .
```

## Required inputs

The four raw Florida quarterly CSVs for 2024 remain in the root `dataset` folder.
Week 12 also needs the saved Week 11 cohort, local selections, development and Q4
forecasts, and intervals. The original protocol protects the full Week 11 file set;
the delivery includes those files. Preparation inspects the earlier Week 9 similarity
matrix and cluster assignments; report generation uses the Week 10 HTML renderer.
These specific dependencies are included too. No earlier experiment needs to be rerun.

Folder moves changed paths and some source bytes. Original run/freeze audits retain
their original hashes. `.project-layout/migration.json` records the exact before/after
layout edits; its original-text archive is included. `layout_support.py` accepts
only that recorded chain, not arbitrary later edits. The current delivery has its
own actual file hashes in `visualizations/audit/delivery_manifest.json`.

## Recheck the saved experiment

Use Python 3.13 and the pinned packages in `requirements-week12.txt`, preferably in
an isolated environment. `pypdf` is needed only for PDF checks; `--pdf-python` can
point to a separate compatible runtime. No statsmodels installation is needed for
Week 12. Load joblib files only from a trusted source with compatible packages.

```sh
python3 "week 12/code/validate_week12.py" --source-root .
```

This replays clustering checks, all 60 candidate scores, sampled paths and saved
metrics. It writes `review_validation_checks.json`. The original
`validation_checks.json`, protocol, selection freeze and model files stay unchanged.

## Rebuild reporting, without fitting

```sh
python3 "week 12/code/week12_plots.py" "week 12/visualizations" --review-only
python3 "week 12/code/build_week12_reports.py" --source-root .
node "week 12/code/export_week12_pdf.cjs" "week 12/documents/week12_main_report.html"
```

PDF export needs Node.js, Playwright and Chrome/Chromium. Make Playwright available
to Node (for example with `NODE_PATH`); set `WEEK12_CHROME` if your browser is not at
the default macOS path. The supplied PDF does not require these tools to read it.
The full plotting command without `--review-only` also rebuilds the older figures
and derived plotting summaries from saved predictions.

## Build a fresh delivery

```sh
python3 "week 12/code/package_week12.py" --root . --output "week 12/week12_delivery.zip"
```

The script packages current code, reports, immutable research outputs, raw data and
the declared earlier-week dependencies. The ZIP excludes older ZIP snapshots and
unrelated weeks/data. It does not hide dependency requirements behind rewritten audit
hashes. Verification describes the delivered bytes: after rebuilding reports or audits,
make a new delivery manifest before expecting that byte-for-byte check to pass.

## Only if a separate rerun is needed

Do not run fitting over the saved results. Use a new output folder consistently:

```sh
python3 "week 12/code/run_week12.py" prepare --source-root . --output-root ./rerun
python3 "week 12/code/run_week12.py" select --source-root . --output-root ./rerun
python3 "week 12/code/run_week12.py" evaluate --source-root . --output-root ./rerun
python3 "week 12/code/run_week12.py" intervals --source-root . --output-root ./rerun
```

The slow preparation step rebuilds DTW distances for 686 facilities. A rerun is not
an untouched confirmation experiment. The completed study remains retrospective,
uses a daily-data-availability assumption, and retains its original dirty-Git status.
