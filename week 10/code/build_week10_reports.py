#!/usr/bin/env python3
"""Build the Week 10 reading package from saved results; never rerun models."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / 'week 10' / 'visualizations'
REPORTS = ROOT / 'week 10' / 'documents'


def display_model(value: str) -> str:
    return "Linear AR(p)" if value == "AutoReg" else value


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    def cell(value):
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)
    headers = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |"
              for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def inline_markup(value: str) -> str:
    safe = html.escape(value)
    safe = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"`(.*?)`", r"<code>\1</code>", safe)
    safe = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", safe)
    safe = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r"<a href='\2'>\1</a>", safe)
    return safe


def markdown_to_html(text: str) -> str:
    """Keep the editable Markdown and standalone HTML in the same order."""
    lines = text.splitlines()
    output, index, in_list = [], 0, False
    while index < len(lines):
        line = lines[index]
        if not re.match(r"^([-*] |\d+\. )", line) and in_list:
            output.append("</ul>")
            in_list = False
        if line.startswith("| ") and index + 1 < len(lines) and lines[index + 1].startswith("| ---"):
            headers = [html.escape(x.strip()) for x in line.strip("|").split("|")]
            output.append("<div class='table-wrap'><table><thead><tr>" +
                          "".join(f"<th>{x}</th>" for x in headers) + "</tr></thead><tbody>")
            index += 2
            while index < len(lines) and lines[index].startswith("| "):
                cells = [html.escape(x.strip()) for x in lines[index].strip("|").split("|")]
                output.append("<tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
                index += 1
            output.append("</tbody></table></div>")
            continue
        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line.strip())
        equation_match = re.fullmatch(r"`((?:X_|ŷ_|y_).*?)`([.,]?)", line.strip())
        if image_match:
            image_path = (REPORTS / image_match.group(2)).resolve()
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            alt = html.escape(image_match.group(1), quote=True)
            output.append(f"<figure><button type='button' class='image-open' aria-label='Enlarge: {alt}'>"
                          f"<img src='data:image/png;base64,{encoded}' alt='{alt}'></button>"
                          "<figcaption>Click the image to enlarge it.</figcaption></figure>")
        elif equation_match:
            equation = html.escape(equation_match.group(1))
            equation = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", equation)
            equation = equation.replace("f_m", "f<sub>m</sub>")
            output.append(f"<div class='equation'>{equation}{equation_match.group(2)}</div>")
        elif re.fullmatch(r"<details>|</details>|<summary>[^<>]+</summary>", line.strip()):
            output.append(line.strip())
        elif line.startswith("#"):
            match = re.match(r"^(#{1,3}) (.*)", line)
            if match:
                level, title = len(match[1]), match[2]
                anchor = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
                output.append(f"<h{level} id='{anchor}'>{html.escape(title)}</h{level}>")
        elif line.startswith("> "):
            output.append(f"<blockquote>{inline_markup(line[2:])}</blockquote>")
        elif re.match(r"^([-*] |\d+\. )", line):
            if not in_list:
                output.append("<ul>")
                in_list = True
            content = re.sub(r"^([-*] |\d+\. )", "", line)
            output.append(f"<li>{inline_markup(content)}</li>")
        elif line.strip():
            css_class = "caption" if line.startswith("*Figure ") else ""
            output.append(f"<p class='{css_class}'>{inline_markup(line)}</p>")
        index += 1
    if in_list:
        output.append("</ul>")
    return "\n".join(output)


CSS = """
:root{color-scheme:light}*{box-sizing:border-box}
body{font-family:Arial,sans-serif;max-width:1050px;margin:32px auto;padding:0 24px;color:#203747;line-height:1.65;font-size:16px}
h1,h2,h3{color:#173f5f;line-height:1.25}h1{font-size:32px;border-bottom:4px solid #2e7d78;padding-bottom:18px}
h2{margin-top:48px;font-size:25px}h3{font-size:19px}
a{color:#236d77;text-underline-offset:3px}nav{display:flex;flex-wrap:wrap;gap:12px;font-size:14px;margin:18px 0}
blockquote{background:#edf5f3;border-left:4px solid #2e7d78;margin:22px 0;padding:16px 20px}
figure{margin:24px 0 4px}img{display:block;max-width:100%;height:auto}
.image-open{display:block;border:0;background:none;padding:0;width:100%;cursor:zoom-in}
figcaption{font-size:13px;color:#627680;text-align:right;margin-top:4px}
.caption{font-size:14px;color:#435c69;margin:8px 0 26px}
details{border:1px solid #dce5e9;border-radius:8px;margin:16px 0;padding:14px 18px}
summary{cursor:pointer;color:#173f5f;font-weight:bold}details[open]>summary{margin-bottom:18px}
.table-wrap{overflow-x:auto;margin:18px 0}
table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}
th,td{border-bottom:1px solid #dce5e9;padding:9px 10px;text-align:right}
th{background:#edf3f6}th:first-child,td:first-child{text-align:left}
code{font-size:90%}.equation{font-family:Georgia,serif;font-size:19px;background:#f4f7f9;padding:16px;margin:12px 0;overflow-x:auto}
.equation sub{font-size:75%}
dialog{border:0;border-radius:10px;padding:16px;width:98vw;max-width:1500px;max-height:95vh}
dialog::backdrop{background:rgba(15,32,44,.8)}
.dialog-tools{display:flex;justify-content:space-between;gap:24px;margin-bottom:12px;position:sticky;top:0;background:white;padding:8px}
.dialog-tools button{padding:8px 16px;border:1px solid #bbcbd3;border-radius:5px;background:#edf5f3;cursor:pointer}
.image-scroll{overflow:auto;max-height:78vh}#large-image{max-width:none;width:1400px;height:auto}
#large-image.fit{max-width:100%;width:100%}
@media(max-width:600px){body{padding:0 14px;font-size:15px}h1{font-size:27px}h2{font-size:22px}details{padding:12px}.equation{font-size:16px}}
@media print{body{max-width:none;margin:0;padding:0;font-size:11pt}nav,figcaption,dialog{display:none}
h2{break-after:avoid;margin-top:24px}img,table{break-inside:avoid}details{border:0;padding:0}details:not([open])> :not(summary){display:block}}
"""

VIEWER = """
<dialog id="image-viewer" aria-labelledby="image-title">
<div class="dialog-tools"><span id="image-title"></span><button type="button" id="image-fit">Fit to window</button><button type="button" id="image-close">Close (Esc)</button></div>
<div class="image-scroll"><img id="large-image" alt=""></div>
</dialog>
<script>
const viewer=document.getElementById('image-viewer'),large=document.getElementById('large-image');
document.querySelectorAll('.image-open').forEach(button=>button.addEventListener('click',()=>{
 const source=button.querySelector('img');large.src=source.src;large.alt=source.alt;large.classList.remove('fit');
 document.getElementById('image-fit').textContent='Fit to window';
 document.getElementById('image-title').textContent=source.alt;viewer.showModal();
}));
document.getElementById('image-close').addEventListener('click',()=>viewer.close());
document.getElementById('image-fit').addEventListener('click',event=>{
 const fit=large.classList.toggle('fit');event.target.textContent=fit?'View larger':'Fit to window';
});
viewer.addEventListener('click',event=>{if(event.target===viewer)viewer.close();});
let printStates=[];
window.addEventListener('beforeprint',()=>{printStates=[...document.querySelectorAll('details')].map(x=>[x,x.open]);printStates.forEach(([x])=>x.open=true);});
window.addEventListener('afterprint',()=>printStates.forEach(([x,state])=>x.open=state));
</script>
"""


def write_navigation() -> None:
    """Group the results without moving files or breaking the experiment."""
    guide = """# Week 10 — start here

[Open the main HTML report first](week%2010/documents/week10_main_report.html).
It contains the experiment design, main figures, findings, and next steps.

| Folder role | Location | What it is for |
| --- | --- | --- |
| Documents | week 10/documents/ | The main report, its editable Markdown, and supporting notes. |
| Code | week 10/code/ | The scripts that run the experiment and rebuild the reading package. |
| Results | week 10/visualizations/ | Saved data, forecasts, metrics, checks, and figures. |

The working folder names stay the same so existing scripts and links keep working.
For a grouped view of the result files, open [Results index](week 10/visualizations/index.html).

The HTML is the one starting point for the professor. README files are short navigation notes, not extra reports.
"""
    (ROOT / "WEEK10_START_HERE.md").write_text(guide, encoding="utf-8")
    (REPORTS / "WEEK10_README.md").write_text("""# Documents — Week 10

Open [week10_main_report.html](week10_main_report.html) first.
It contains the experiment design, main figures, findings, and next steps.
The figures are embedded, so the HTML can be sent on its own. Click any figure to enlarge it.

- **Main HTML:** the version for the professor to read.
- **Main Markdown:** the same content, kept easy to edit. Update the report-building script too, so reruns preserve edits.
- **Technical report:** model settings, checks, seeds, and file hashes.
- **This README:** a short guide, not another research report.

The large results table and extra figures are under expandable sections at the end of the HTML.
Training fit is only an in-sample diagnostic. Settings were chosen for H1. Q4 winners describe past results; they are not deployment choices.

[Code](../../week%2010/code/README.md) · [Results](../visualizations/index.html) · [Folder guide](../../WEEK10_START_HERE.md)
""", encoding="utf-8")
    (HERE / "README.md").write_text("""# Code — Week 10

[Open the main HTML report first](../../week%2010/documents/week10_main_report.html).
It contains the experiment design, main figures, findings, and next steps.

To rebuild figures and reports from saved results, run these commands from the repository root:

`python3 "week 10/code/create_week10_figures.py"`

`python3 "week 10/code/build_week10_reports.py"`

These two commands do not fit models, tune settings, or change the prediction/metric CSV files.
The report builder also recreates the folder guide and the grouped Results index.

To rerun the full experiment instead, install `requirements-week10.txt` and run `run_week10.sh`.
The model fitting, tuning, forecasting, and scoring logic is unchanged by the reading-package update.

The scripts are split by task under `src/`: data, features, models, forecasting, scoring, checks, training-fit diagnostics, and plots.
""", encoding="utf-8")
    groups = {
        "Forecasts and observed staffing": [
            "week10_predictions.csv", "week10_selected_daily_outcomes.csv"],
        "Main accuracy results": [
            "week10_overall_model_summary.csv", "week10_metrics_by_horizon.csv",
            "week10_metrics_by_facility.csv", "week10_metrics_by_size.csv"],
        "Facility selection and model settings": [
            "week10_selected_facilities.csv", "week10_evaluated_facilities.csv",
            "week10_selected_hyperparameters.csv", "validation/week10_eligibility_cohort.csv"],
        "Training-fit diagnostics": [
            "week10_training_fit_diagnostics.csv", "validation/week10_training_fit_refit_checks.csv"],
        "Extra results and data checks": [
            "week10_overall_model_summary_all_origins.csv", "week10_metrics_by_horizon_all_origins.csv",
            "week10_metrics_by_facility_all_origins.csv", "week10_metrics_by_size_all_origins.csv",
            "week10_extreme_observation_audit.csv", "week10_extreme_value_sensitivity.csv",
            "week10_validation_checks.csv"],
        "Run records and file hashes": [
            "week10_run_manifest.json", "week10_training_fit_manifest.json", "week10_reporting_manifest.json"],
    }
    lines = ["# Results — Week 10", "",
             "[Open the main HTML report first](../../week%2010/documents/week10_main_report.html).",
             "It contains the experiment design, main figures, findings, and next steps.", "",
             "Files are grouped below by what they contain. Existing data and manifest files have not been moved or changed.", "",
             "## Figures", "", "- [Main figures](figures/)", "- [All 15 training-fit examples](figures/appendix_training_fit/)", ""]
    blocks = []
    for heading, paths in groups.items():
        lines += ["## " + heading, ""]
        blocks.append(f"<h2>{html.escape(heading)}</h2><ul>")
        for name in paths:
            if (RESULTS / name).exists() or name == "week10_reporting_manifest.json":
                lines.append(f"- [{name}]({name})")
                blocks.append(f"<li><a href='{html.escape(name)}'>{html.escape(name)}</a></li>")
        lines.append("")
        blocks.append("</ul>")
    (RESULTS / "README.md").write_text("\n".join(lines), encoding="utf-8")
    index = ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Week 10 Results</title><style>{CSS}</style><body><h1>Results — Week 10</h1>"
             "<p><a href='../../week%2010/documents/week10_main_report.html'>Open the main HTML report first.</a> "
             "It contains the experiment design, main figures, findings, and next steps.</p>"
             "<p>These groups are a reading guide. The saved CSV files and original manifests stay in their working paths.</p>"
             "<h2>Figures</h2><p><a href='figures/'>Main figures</a> · "
             "<a href='figures/appendix_training_fit/'>All 15 training-fit examples</a></p>" +
             "\n".join(blocks) + "</body></html>")
    (RESULTS / "index.html").write_text(index, encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_reporting_manifest() -> None:
    """Refresh presentation hashes without rewriting reports or running models."""
    protected = sorted(RESULTS.rglob("*.csv")) + [RESULTS / "week10_run_manifest.json", RESULTS / "week10_training_fit_manifest.json"]
    generated = sorted(REPORTS.glob("*")) + sorted((RESULTS / "figures").rglob("*.png"))
    record = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "report wording, layout, navigation, and figures only",
        "model_fitting_tuning_forecasting_metrics_changed": False,
        "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [HERE / "build_week10_reports.py", HERE / "src/week10_plots.py"]},
        "preserved_result_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in protected},
        "presentation_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in generated if p.is_file()},
    }
    (RESULTS / "week10_reporting_manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    overall = pd.read_csv(RESULTS / "week10_overall_model_summary.csv")
    horizon = pd.read_csv(RESULTS / "week10_metrics_by_horizon.csv")
    facility = pd.read_csv(RESULTS / "week10_metrics_by_facility.csv", dtype={"facility": str})
    selected = pd.read_csv(RESULTS / "week10_selected_facilities.csv", dtype={"provider_id": str})
    evaluated = pd.read_csv(RESULTS / "week10_evaluated_facilities.csv", dtype={"provider_id": str})
    checks = pd.read_csv(RESULTS / "week10_validation_checks.csv")
    params = pd.read_csv(RESULTS / "week10_selected_hyperparameters.csv", dtype={"facility": str})
    run_manifest = json.loads((RESULTS / "week10_run_manifest.json").read_text())
    fit_manifest = json.loads((RESULTS / "week10_training_fit_manifest.json").read_text())
    summary = overall.set_index("model")
    best = overall.sort_values("mae").iloc[0]
    reps = selected.sort_values("certified_beds").groupby("size_group", sort=False).nth(2).reset_index()
    table = overall[["model", "mae", "rmse", "normalized_mae", "mae_h1", "mae_h3", "mae_h7", "mae_h10"]].copy()
    table["model"] = table.model.map(display_model)
    table.columns = ["Model", "Overall MAE", "Overall RMSE", "Normalized MAE", "H1 MAE", "H3 MAE", "H7 MAE", "H10 MAE"]
    ar = horizon.loc[horizon.model.eq("AutoReg")].set_index("horizon").mae
    training_panels = []
    fit_notes = {
        "small": "Earlier staffing falls from higher levels into a lower range; the Q4 forecasts still miss several daily dips.",
        "medium": "Several fitted curves follow the broad changes, while the MLP misses some earlier higher staffing levels.",
        "large": "The fitted curves follow much of the training pattern, but Q4 forecasts smooth over several daily swings.",
    }
    for row in reps.itertuples(index=False):
        training_panels.append(
            f"![Training fit and Q4 forecasts: {row.size_group} facility {row.provider_id}]"
            f"(../visualizations/figures/appendix_training_fit/{row.provider_id}_training_fit.png)\n\n"
            f"*Figure 8 — {row.size_group.title()} example ({row.provider_id}). "
            "The left side shows fitted values on Jan-Sep data; the right side shows saved next-day Q4 forecasts. "
            f"{fit_notes[row.size_group]} "
            "Training fit is an in-sample diagnostic, not evidence of forecast accuracy.*")
    main_report = f"""# Week 10: what we learned about forecasting one facility at a time

## 1. Progress and three findings

**Changes since our meeting:** I focused Week 10 on a simpler question: can we forecast a nursing home's certified nursing assistant (CNA) staffing using only its own past staffing? I used 15 facilities and forecasts from one to ten days ahead (H1-H10).

**Completed:** I compared 11 models, added plots of how they fit the training data, and plotted ten-day forecast paths so we can see how errors carry forward.

### Three findings

1. **AR(p), a simple model based on past staffing, had the lowest overall error.** Its average absolute error (MAE) was {best.mae:.2f} CNA minutes per resident-day across the 15 facilities and H1-H10. This is the best observed result on Q4, not proof that it will always be the best model.
2. **Error usually grew as we looked farther ahead.** For AR(p), MAE rose from {ar.loc[1]:.2f} at H1 to {ar.loc[10]:.2f} at H10. The increase was not smooth at every step.
3. **Different facilities had different winners.** The model with the lowest average error was not the best observed model for every facility.

**Next step:** choose each facility's local baseline—a model using only its own data—from validation results, then compare it with models that share information across facilities.

> Three points to keep in mind: training fit is an **in-sample diagnostic**; model settings were chosen using **H1 validation**; and Q4 winners are **retrospective observations**, not deployment choices.

## 2. What we forecast and how we set up the study

The question is: **how well can a facility forecast its own future CNA staffing, without using information from other facilities?**

The outcome is **CNA minutes per resident-day**: reported CNA hours multiplied by 60, then divided by the number of residents. We used Florida's daily Payroll-Based Journal (PBJ) staffing data for 2024.

There were **15 facilities: five small, five medium, and five large**. Small means fewer than 50 certified beds, medium means 50-100, and large means more than 100. We selected the facilities using Jan-Sep data, before checking whether their Q4 data were complete. All {len(evaluated)} selected facilities could be evaluated; none needed replacing.

For the supervised machine-learning models and the MLP (a small neural network), the input is the latest **14 days of staffing**, plus the 7-day average, 14-day average, and 7-day variability. AR(p) uses its selected number of past days; SARIMA uses its usual time-series formulation. No model uses peer facilities, ratings, or early-warning thresholds in Week 10.

| Period | What we used it for |
| --- | --- |
| Jan-Jun | First model fit. |
| Jul-Sep | Choose settings using next-day (H1) forecast error. |
| Jan-Sep | Refit the chosen model on all nine months. |
| Oct-Dec (Q4) | Check future forecasts using the fixed Q4 comparison. |

![The order of fitting, validation, refitting, and Q4 evaluation](../visualizations/figures/01_experimental_design.png)

*Figure 1. We choose settings on Jul-Sep, then refit on Jan-Sep before forecasting Q4. Q4 did not enter fitting or tuning in this run, but we had already looked at Q4 in earlier project work, so this is not a new blind test.*

To compare horizons fairly, the main error summaries use the same target dates, **October 10-December 22**, for H1 through H10.

## 3. How the models fit past data, and how they forecast new days

The next three examples are the middle-bed-count facility in each size group. I did not choose them because their forecasts looked good.

On the **left**, the model has learned from all Jan-Sep data, and we look back at its one-step fitted values. On the **right**, we compare actual Q4 staffing with the saved next-day forecasts. Both sides use the same staffing scale within each facility. Click a figure to see it at a larger size.

{chr(10).join(training_panels)}

The first 14 training days are left out so each model has enough history. The left-hand plots use the final Jan-Sep fit, not a model trained only on data available at each earlier date. That is why they are useful for checking fit, but not for measuring future forecast accuracy.

<details>
<summary>A longer view around the October boundary</summary>

![Actual staffing before Q4 and saved next-day forecasts in Q4](../visualizations/figures/02_representative_facility_forecasts.png)

*Figure 2. The black line shows actual staffing from August onward; forecast lines begin in Q4. This helps us see whether the earlier staffing pattern continues. These are daily H1 forecasts, not one long forecast made at the start of October.*

</details>

## 4. A next-day forecast is different from a ten-day path

**Daily H1:** after we observe today's actual staffing, we forecast tomorrow. The next day, we receive another actual observation and make a new next-day forecast.

**Fixed-origin H1-H10:** from one starting day, we forecast all ten future days. For lag-based models, the H1 prediction becomes an input for H2, earlier predictions become inputs for later steps, and the rolling averages are updated from that mixed history. No new actual observations enter that path.

In both cases, model parameters stay fixed after the Jan-Sep refit. Getting a new actual observation is not the same as refitting the model.

![The same ten days with daily H1 updates and one fixed-origin AR(p) path](../visualizations/figures/09_daily_h1_vs_fixed_origin_h10.png)

*Figure 9. The same AR(p) model forecasts November 2-11 for the same medium-size facility. The first prediction is the same in both panels; later predictions differ because only daily H1 gets new actual data. This one example explains the two tasks; it does not establish which task is more accurate overall.*

SARIMA is the exception to the recursive input mechanism: it uses its native multi-step forecast. It also does not receive future actual values inside a fixed-origin path.

<details>
<summary>Ten-day paths for the small, medium, and large examples</summary>

![Ten-day forecasts made from November 1 for three facilities](../visualizations/figures/03_fixed_origin_multistep_paths.png)

*Figure 3. Each line starts from November 1 and predicts H1-H10 without new actual observations. The paths show where model predictions move away from actual staffing. These are three examples, not a summary of accuracy across all origins.*

</details>

## 5. How the models compare as we look farther ahead

MAE is the average size of the forecast error, ignoring whether the forecast was too high or too low. Lower is better.

Across H1-H10, **AR(p) had MAE {summary.loc['AutoReg','mae']:.2f}**, compared with **{summary.loc['Random Forest','mae']:.2f} for Random Forest** and **{summary.loc['MLP','mae']:.2f} for MLP**. A more complex model did not automatically give a better forecast in this study.

![Average forecast error from one to ten days ahead](../visualizations/figures/04_forecast_horizon_degradation.png)

*Figure 4. The colored lines highlight AR(p), Random Forest, MLP, and the persistence baseline; the other seven models are light gray. Error usually increases with the number of days ahead. All settings were chosen for H1, so this does not tell us the best possible setup tuned separately for H7 or H10.*

The persistence baseline simply repeats the latest observed staffing value. It gives us a simple reference for asking whether a fitted model adds value.

## 6. Facility differences, limits, and the next step

The overall ranking hides differences between facilities. To make those differences easier to see, the next figure shows **extra error above each facility's own best observed model**, rather than only absolute error.

![Extra forecast error compared with each facility's best observed Q4 model](../visualizations/figures/06_facility_model_heterogeneity.png)

*Figure 6. Each row is one facility, grouped by size. Zero is that row's lowest observed Q4 MAE; larger numbers show how much worse another model was for the same facility. The color scale makes small gaps easier to see; the printed values show their actual size. Different rows have different winners. The stars are retrospective Q4 observations, not models selected for deployment.*

### What we should not claim yet

- Fifteen facilities are enough to explore patterns, but not to show that a model works across all Florida nursing homes.
- The bed counts came from the available Q2 2025 file. They are a later size proxy, not verified 2024 capacity.
- Q4 was already reviewed in earlier weeks. We still need an independent period to test choices informed by these results.
- Training fit can look good even when future forecasts miss changes. It stays an in-sample diagnostic.
- Settings were chosen using H1 validation error. We have not searched for the best separate H7 or H10 settings.
- The observed error differences do not establish statistical superiority. Valid zero and very high staffing values remain in the main data; the separate sensitivity check does not replace the main analysis.

### What I would do next

First, choose a local model for each facility using validation results, not the Q4 stars. Then compare those local baselines with information-sharing models under the same forecasting rules.

If we use Q4 findings to change the model family, peer rule, or baseline, we should freeze that choice and evaluate it in a separate later period. Choosing a winner on Q4 and testing that choice again on Q4 would give an overly favorable impression.

## 7. Full results and supporting details

The main story ends above. Open the sections below if you want the full numbers, exact inputs, or extra plots.

<details>
<summary>Full results — all 11 models</summary>

{markdown_table(table)}

MAE and RMSE are in CNA minutes per resident-day. RMSE gives more weight to large errors. Normalized MAE divides errors by each facility's mean Q4 staffing and is a secondary measure. The main table uses the same target dates for every horizon.

</details>

<details>
<summary>Equations and the exact model inputs</summary>

For facility `i` at starting day `t`, staffing is:

`y_{{i,t}} = 60 × Hrs_CNA_{{i,t}} / MDScensus_{{i,t}}`.

The supervised machine-learning and neural models use these 17 values, with the most recent day first:

`X_{{i,t}} = [y_{{i,t}}, y_{{i,t-1}}, ..., y_{{i,t-13}}, ȳ⁽⁷⁾_{{i,t}}, ȳ⁽¹⁴⁾_{{i,t}}, s⁽⁷⁾_{{i,t}}]`.

The first 14 entries are daily staffing values. The final three are the latest 7-day mean, 14-day mean, and 7-day population standard deviation (the variability measure; `ddof=0`). All windows include day `t`. Scaling is learned during fitting.

`ŷ_{{i,t+1}} = f_m(X_{{i,t}})`.

`ŷ_{{i,t+h}} = f_m(X̃_{{i,t+h-1}}), h > 1`.

`ŷ_{{i,t+2}} = f_m(ŷ_{{i,t+1}}, y_{{i,t}}, y_{{i,t-1}}, ...; updated rolling summaries)`.

Here `X̃` combines actual observations through `t` with the model's earlier forecasts after `t`. Each new step recomputes the rolling summaries. The function `f_m` includes fitted scaling and the code's rule that predictions cannot be negative.

AR(p) uses only its selected `p` past values. It is a linear autoregressive model fitted with very small Ridge regularization, not the `statsmodels.AutoReg` implementation. SARIMA uses its native lag/state-space form and its own multi-step forecast.

The 11 models are: persistence, 7-day seasonal naive, linear AR(p), SARIMA, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, SVR, and MLP. All supervised machine-learning/neural models share the 17-value input above. AR(p) and SARIMA are the statistical exceptions.

</details>

<details>
<summary>Supporting figures — model spread, size groups, and absolute error</summary>

![Facility errors at four selected horizons](../visualizations/figures/05_model_comparison_key_horizons.png)

*Figure 5. Each dot is one facility; the short line marks the median. Facility errors overlap across models, so the average ranking does not describe every facility. This is a descriptive view, not a statistical significance test.*

![Average errors by facility size group](../visualizations/figures/07_size_group_comparison.png)

*Figure 7. Errors differ across small, medium, and large facilities. The groups help describe where forecasting was harder. There are only five facilities per group, and size alone is not an explanation for those differences.*

![Absolute MAE for each facility and model](../visualizations/figures/06b_facility_absolute_mae.png)

*Figure 6, absolute-error view. This shows the actual MAE behind the row-relative comparison in the main report. Some facilities have much larger errors overall. The stars still describe retrospective Q4 winners, not deployment choices.*

</details>

<details>
<summary>The 15 selected facilities</summary>

{markdown_table(selected[['provider_id','facility_name','size_group','certified_beds']].rename(columns={'provider_id':'Facility ID','facility_name':'Facility','size_group':'Size group','certified_beds':'Later bed-count proxy'}), 0)}

The examples above use the middle-bed-count facility in each size group, not the facility with the lowest error.

</details>

For seeds, file hashes, model settings, and audit checks, see the [technical report](week10_technical_report.md). The [Results index](../visualizations/index.html) groups the saved files by purpose. These support this main report; they are not alternative starting points.
"""
    (REPORTS / "week10_main_report.md").write_text(main_report, encoding="utf-8")
    nav = ("<nav aria-label='Report sections'><a href='#1-progress-and-three-findings'>Progress</a>"
           "<a href='#2-what-we-forecast-and-how-we-set-up-the-study'>Setup</a>"
           "<a href='#3-how-the-models-fit-past-data-and-how-they-forecast-new-days'>Training fit</a>"
           "<a href='#4-a-next-day-forecast-is-different-from-a-ten-day-path'>H1 versus H10</a>"
           "<a href='#5-how-the-models-compare-as-we-look-farther-ahead'>Results</a>"
           "<a href='#7-full-results-and-supporting-details'>Full results</a></nav>")
    document = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>Week 10 Main Report</title><style>{CSS}</style></head><body>" +
                nav + markdown_to_html(main_report) + VIEWER + "</body></html>")
    (REPORTS / "week10_main_report.html").write_text(document, encoding="utf-8")

    settings = params.groupby("model").selected_setting.nunique().rename("Distinct chosen settings").reset_index()
    settings.model = settings.model.map(display_model)
    technical = f"""# Week 10 — technical notes

The professor-facing starting point is [the main HTML report](week10_main_report.html). These notes keep the checks and implementation details out of the main story.

## What stayed the same

This reading-package update changed report order, wording, navigation, and figure presentation. It did not refit models, retune settings, change the saved forecasts, or recalculate and overwrite metrics.

The experiment uses only each facility's own CNA staffing history. There are no peer features, pooled fits, Bayesian neural models, or early-warning thresholds in this Week 10 benchmark.

## Dates and selection

Facilities were selected from Jan-Sep data. Q4 completeness was checked afterwards, with no replacements. All {len(evaluated)} of the {len(selected)} selected facilities were evaluated.

Initial fitting used Jan-Jun. Jul-Sep rolling H1 MAE selected settings. The final models were refit on Jan-Sep. Those same settings were used for H1-H10. This tests longer-horizon behavior of H1-selected settings; it does not find separately optimized H7/H10 models.

Forecast origins run from September 30 to December 21. The primary comparison uses the same target dates, October 10-December 22, at every horizon. The `*_all_origins.csv` files keep the alternative summaries using each horizon's full available date range.

Q4 had already been inspected in previous project work. It is a retrospective comparison, not an untouched confirmation period.

## Input and forecast mechanism

The 17-value vector is ordered as `[y_t, ..., y_(t-13), mean7, mean14, std7]`. The 7-day standard deviation uses `ddof=0`. Each window ends at the current history endpoint. The supervised rows start after a 14-day warm-up.

At H2, the nearest lag is the H1 forecast, followed by `y_t`, `y_(t-1)`, and older history. Rolling summaries are rebuilt at every recursive step. Scalers are learned during fitting; predictions are clipped at zero.

Linear AR(p) uses only its selected lag count and near-zero Ridge regularization. The internal CSV name is `AutoReg`; it is not `statsmodels.AutoReg`. SARIMA uses its native state-space multi-step forecast. Neither recursive models nor SARIMA receive future actual Q4 values within a forecast path.

## Chosen model settings

{markdown_table(settings, 0)}

The complete per-facility settings, seeds, validation errors, and MLP epoch counts are in `week10_selected_hyperparameters.csv`. SARIMA candidates include moving-average terms (`q > 0`).

## Training-fit diagnostics

The fit table has 15,600 rows: 15 facilities × four displayed models × 260 days (Jan 15-Sep 30). It uses final Jan-Sep fits, so these values are in-sample diagnostics. They never enter the forecast MAE/RMSE tables.

The standalone diagnostic script reuses saved settings, seeds, and MLP epoch counts without a new search. It recomputes staffing from the original PBJ files at source precision. Its first-Q4-H1 reconstruction checks passed for {fit_manifest['refit_checks_passed']}/{fit_manifest['refit_checks_total']} facility/model pairs.

Figure 8 is available as a combined three-facility image and as separate single-facility images. All 15 individual images remain under `figures/appendix_training_fit/`.

Figure 9 reuses saved AR(p) predictions for the middle-bed-count medium facility. Both panels show November 2-11. One uses daily H1 predictions from changing origins; the other uses H1-H10 from November 1. The first prediction matches. No models were fit to create this figure.

## Metrics and figure calculations

MAE and RMSE are primary; normalized MAE is secondary. Normalized errors divide by the facility's mean over unique Q4 outcome dates.

Figure 6 averages each facility/model's horizon MAEs using their prediction counts, then subtracts the smallest MAE in that row. Its values are extra CNA minutes per resident-day of error above the best observed Q4 model. The color map uses a square-root transformation to make small gaps visible; printed values are untransformed. Positive gaps below 0.01 are marked as such, rather than rounded to zero. The absolute-MAE view is saved separately. The stars are retrospective observations, not validation-selected baseline choices.

Figure 4 reads saved horizon MAEs and prints the H1/H10 values and percentage change. It does not change the metric calculation.

## Data checks and extreme values

The loader rejects duplicate facility-date rows. CNA staffing rates are valid only when census is positive. Development histories must be complete; no interpolation fills missing observations.

The primary results retain reported zero CNA staffing and high staffing ratios. `week10_extreme_observation_audit.csv` records the source hours, census, and ratio checks. `week10_extreme_value_sensitivity.csv` gives the audit-driven sensitivity that excludes actual values equal to zero or above 300. It is not described as prespecified and does not replace the primary results.

The bed metadata came from Q2 2025. It is a later size proxy, not verified 2024 capacity.

## Reproducibility records

- Base seed: {run_manifest['config']['seed']}
- Git commit at forecast generation: {run_manifest.get('git_commit_at_run')}
- Clean worktree at forecast generation: {run_manifest.get('git_worktree_clean_at_run')}
- Original benchmark checks: {int(checks.passed.sum())}/{len(checks)}
- Code files hashed at forecast generation: {len(run_manifest.get('source_code_sha256', {}))}

`week10_run_manifest.json` keeps the original forecast-run state. `week10_training_fit_manifest.json` keeps the later diagnostic snapshot, its runtime versions, and refit checks. These older manifests are not rewritten to pretend that today's reporting code generated the earlier forecasts.

`week10_reporting_manifest.json` separately records the current presentation-code hashes, the hashes of preserved result files, and generated figure/report hashes. Folder and results navigation are rebuilt by the report script. Existing CSV/manifest paths are kept so the full experiment still works.

Before an untouched confirmation, freeze and commit the analysis code, save settings/seeds and data hashes, and run on an independent period. The current worktree is not represented as clean.

## Benchmark validation checks

{markdown_table(checks, 0)}
"""
    (REPORTS / "week10_technical_report.md").write_text(technical, encoding="utf-8")
    write_navigation()
    save_reporting_manifest()
    print(f"Updated main HTML/Markdown, technical notes, and reading guides in {REPORTS}")


if __name__ == "__main__":
    main()
