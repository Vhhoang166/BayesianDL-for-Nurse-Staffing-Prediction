# Week 10.5 code

For a report-only update, run `python3 "week 10.5/code/build_week10_5_reports.py"`, then export the HTML with `export_week10_5_pdf.cjs` and run `validate_week10_5.py`. PDF export needs Node, Playwright and local Chrome. All supporting details print at the end.

`run_week10_5.py` replays frozen Week 10 settings. It never searches for new settings. `week10_5_plots.py` and `create_week10_5_figures.py` build the figures. Use the original Week 10 fitting versions and stop if replay checks fail.

The report builder keeps the 11-model input table up front, compares AR with the actual runner-up, explains each case separately, adds Q4 error gaps and builds stable appendix links. None of this requires changing predictions or refitting models.
