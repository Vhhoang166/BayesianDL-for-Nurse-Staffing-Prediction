#!/usr/bin/env python3
"""Build readable Week 10.5 reports from saved diagnostics. Never fit models."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import pandas as pd
from run_week10_5 import MODELS, LABEL, sha

FEATURE_ROWS = [
 ['Persistence','Most recent actual y(t)','1','No tuning'],
 ['Seasonal naive','At H1, y(t-6); longer paths repeat last seven days','1 at H1; 7-day pattern for path','No tuning'],
 ['AR(p)','p consecutive CNA lags, most recent first','Selected p = 1, 7 or 14','p = 1, 7, 14; near-zero Ridge alpha = 1e-8'],
 ['SARIMA','Univariate CNA history; native AR/MA/seasonal state','No fixed tabular feature count','Five order/seasonal candidates listed below'],
 ['Ridge','14 lags + mean7 + mean14 + std7','17','alpha = 0.1, 1, 10, 100'],
 ['Lasso','Same 17 inputs','17','alpha = 0.001, 0.01, 0.1, 1; max_iter = 50000'],
 ['Decision Tree','Same 17 inputs','17','depth = 3, 5, None; min_leaf = 3'],
 ['Random Forest','Same 17 inputs','17','150 trees/depth 4 or 200 trees/no depth limit; min_leaf = 3'],
 ['Gradient Boosting','Same 17 inputs (histogram boosting)','17','depth = 2 or 3; 150 iterations; L2 = 1'],
 ['SVR','Same 17 inputs; RBF kernel, not a linear model','17','C = 1, 10, 100; epsilon = 0.1; gamma = scale'],
 ['MLP','Same 17 inputs','17','Hidden (32,16)/alpha 0.0001 or (32)/alpha 0.001; learning rate 0.001'],
]

def build(root, output):
    results = output / 'week 10.5/visualizations'
    reports = output / 'week 10.5/documents'
    reports.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('week10_report_renderer', root / 'week 10/code/build_week10_reports.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.REPORTS = reports
    table = renderer.markdown_table
    metrics = pd.read_csv(results / 'metrics/h1_period_metrics.csv', dtype={'facility': str})
    daily = pd.read_csv(results / 'diagnostics/daily_h1_predictions.csv', dtype={'facility': str}, parse_dates=['date'])
    cohort = pd.read_csv(results / 'diagnostics/cohort.csv', dtype={'provider_id': str})
    settings = pd.read_csv(results / 'diagnostics/frozen_selected_settings.csv', dtype={'facility': str})
    patterns = pd.read_csv(results / 'diagnostics/facility_period_patterns.csv', dtype={'facility': str})
    q4 = pd.read_csv(results / 'metrics/saved_q4_horizon_metrics.csv', dtype={'facility': str})
    cases = json.loads((results / 'diagnostics/cases.json').read_text())
    manifest = json.loads((results / 'audit/run_manifest.json').read_text())
    inputs = pd.DataFrame(FEATURE_ROWS, columns=['Model', 'Exact inputs', 'Input count', 'Programmed candidates'])
    inputs.to_csv(results / 'diagnostics/model_inputs_and_candidates.csv', index=False)

    def figure(filename, title, caption):
        return f'![{title}](../visualizations/figures/{filename})\n\n*Figure {title}. {caption}*\n'

    q4h1 = metrics.loc[metrics.period.eq('Q4')]
    meanh1 = q4h1.groupby('model').mae.mean().sort_values()
    aggregate = q4.groupby('model').mae.mean().sort_values()
    period_summary = metrics.groupby(['model', 'period']).mae.mean().unstack().reindex(MODELS)[['Training', 'Validation', 'Q4']]
    period_summary.index = period_summary.index.map(LABEL)
    q4_winners = q4h1.loc[q4h1.groupby('facility').mae.idxmin()].set_index('facility')
    validation = metrics.loc[metrics.period.eq('Validation')]
    validation_winners = validation.loc[validation.groupby('facility').mae.idxmin()].set_index('facility')
    agreement = int((validation_winners.model == q4_winners.model).sum())
    q4_pivot = q4h1.pivot(index='facility', columns='model', values='mae')
    gap_rows = []
    for fid in cohort.provider_id:
        chosen = validation_winners.loc[fid, 'model']
        best = q4_winners.loc[fid, 'model']
        choice_mae, best_mae = float(q4_pivot.loc[fid, chosen]), float(q4_pivot.loc[fid, best])
        gap_rows.append({'Facility': fid, 'Validation choice': LABEL[chosen], 'Q4 winner': LABEL[best],
                         'Q4 MAE: choice': choice_mae, 'Q4 MAE: winner': best_mae,
                         'Extra Q4 MAE': choice_mae - best_mae})
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(results / 'metrics/validation_choice_q4_gaps.csv', index=False)
    near_count = int((gaps['Extra Q4 MAE'] <= 0.5).sum())
    facility_table = cohort[['provider_id', 'size_group', 'certified_beds', 'facility_name']].copy()
    facility_table.columns = ['Facility', 'Size group', 'Beds (later proxy)', 'Facility name']
    selected_rows = []
    for facility in cohort.itertuples():
        row = {'Facility': facility.provider_id, 'Size': facility.size_group}
        for model in MODELS[2:]:
            record = settings.loc[(settings.facility == facility.provider_id) & (settings.model == model)].iloc[0]
            value = record.selected_setting
            if model == 'MLP': value += f'; epochs={int(record.selected_epochs)}'
            row[LABEL[model]] = value
        selected_rows.append(row)
    selected = pd.DataFrame(selected_rows)
    selected.to_csv(results / 'diagnostics/selected_settings_by_facility.csv', index=False)
    selected_sections = '\n\n'.join(table(selected[['Facility', 'Size'] + names], digits=2)
        for names in [['AR(p)', 'SARIMA'], ['Ridge', 'Lasso', 'Decision Tree', 'Random Forest'], ['Gradient Boosting', 'SVR', 'MLP']])

    main = f'''# Week 10.5 main report

## 1. The question and the main findings

**Question:** Why do some single-facility CNA forecasts work better than others? What can training and validation tell us before we look at Q4?

We kept Week 10's 15 facilities, 11 models and saved Q4 forecasts. Week 10.5 adds the original Jan-Jun training fits, genuine Jul-Sep validation predictions and facility-level checks. We did not retune models or replace predictions.

- {LABEL[meanh1.index[0]]} has the lowest pooled Q4 H1 MAE: **{meanh1.iloc[0]:.2f} CNA minutes per resident-day**. It also has the lowest H1-H10 aggregate MAE, {aggregate.iloc[0]:.2f}.
- Model rankings change across facilities and periods. Some changes matter; others are nearly ties.
- The exact validation winner matches the Q4 winner in **{agreement} of 15 facilities**. That does not mean validation is useless. Section 5 shows how much extra Q4 error each validation choice actually had.

**Next step:** Review these diagnostics, compare models with the same candidate inputs, then plan prediction intervals. After that, decide whether to add more facilities or test information sharing.

## 2. Inputs and the timeline

We forecast **CNA minutes per resident-day**: 60 times reported CNA hours divided by resident census. The data are daily Florida PBJ records from 2024. Each facility is modeled on its own. The sample includes five small, five medium and five large facilities. Their names and full settings are at the end, so the results can come first.

### What each of the 11 models receives

{table(inputs[['Model', 'Exact inputs', 'Input count']])}

For a forecast made after observing day t, the shared supervised input is:

`X_{{i,t}} = [y_{{i,t}}, ..., y_{{i,t-13}}, mean7_{{i,t}}, mean14_{{i,t}}, std7_{{i,t}}]`

That is **14 lags + 3 summaries = 17 inputs**. The newest lag comes first. mean7 and mean14 average the last 7 and 14 days; std7 is the population standard deviation of the last 7 days (ddof=0). AR uses only its selected p lags. SARIMA uses its own time-series formulation. Using the same facility data therefore does not mean every model uses the same features.

### How fitting, validation and Q4 differ

| Period | Model fit | H1 targets used for error | What it tells us |
| --- | --- | --- | --- |
| Training | Jan-Jun | Jan 15-Jun 30: 168 days | How the model fits data it trained on |
| Validation | Same Jan-Jun fit | Jul 1-Sep 30: 92 days | How it predicts new days; used to choose settings |
| Q4 | Final refit on Jan-Sep | Oct 10-Dec 22: 74 days | Saved forecasts on the original common target dates |

Settings were chosen separately for each facility and model using **validation H1 MAE**. Parameters then stayed fixed during Q4, while observed history updated between origins. Q4 uses more fitting data than validation, so an error change can reflect both the new period and the refit.

Training fit is an **in-sample check**, not evidence of forecasting accuracy. Validation uses only the Jan-Jun fit, never the Jan-Sep refit. The naive baselines have no fitted parameters. All supervised models use the same 14-day warm-up.

The plots show every saved Q4 H1 prediction, Oct 1-Dec 22. Error tables use Oct 10-Dec 22 to match Week 10's H1-H10 comparison. H1 targets after Dec 22 were not saved because each origin needed a complete ten-day path.

## 3. What the H1 heatmaps show

All three heatmaps use the same model order, facility order and color scale. Every cell is **absolute MAE in CNA minutes per resident-day**, not a gap from a winner. Lower is better. Find a facility's row in each period, then check its curves in the cases or appendix.

{figure('01_training_h1_absolute_mae.png', '1a: Training H1 error', 'Jan-Jun fitted values. These show training fit, not performance on unseen days.')}

{figure('01_validation_h1_absolute_mae.png', '1b: Validation H1 error', 'Jul-Sep predictions from the Jan-Jun fit. This period was used to choose settings, so it is not an independent test.')}

{figure('01_q4_h1_absolute_mae.png', '1c: Q4 H1 error', 'Unchanged Q4 predictions from the final Jan-Sep refit. Both the period and the amount of fitting data differ from validation.')}

## 4. Five facility cases

These examples were chosen after reviewing the saved results. They help explain the benchmark; they are not a rule for choosing a deployed model. Each plot uses the same vertical scale across its three periods. The [appendix](week10_5_appendix.html#choose-a-facility) covers all 15 facilities and all 11 models.

'''
    for idx, case in enumerate(cases, start=1):
        fid, focal = case['facility'], case['focal_model']
        facility = cohort.loc[cohort.provider_id.eq(fid)].iloc[0]
        pat = patterns.loc[patterns.facility.eq(fid)].set_index('period')
        all_case = metrics.loc[metrics.facility.eq(fid)].pivot(index='model', columns='period', values='mae')
        case_table = all_case.reindex(case['models'])[['Training', 'Validation', 'Q4']]
        focal_values, ar = all_case.loc[focal], all_case.loc['AutoReg']
        q4_order = q4h1.loc[q4h1.facility.eq(fid)].sort_values('mae')
        worst = daily.loc[daily.facility.eq(fid) & daily.model.eq(focal) & daily.period.eq('Q4') & daily.date.between('2024-10-10', '2024-12-22')].copy()
        worst['miss'] = (worst.actual - worst.prediction).abs()
        w = worst.loc[worst['miss'].idxmax()]
        rowmetric = metrics.loc[metrics.facility.eq(fid) & metrics.model.eq(focal) & metrics.period.eq('Q4')].iloc[0]
        if case['kind'] == 'ar_winner':
            runner = q4_order.iloc[1]
            takeaway = (f"AR had the lowest Q4 H1 MAE here: **{ar.Q4:.2f}**, compared with **{runner.mae:.2f} for {LABEL[runner.model]}**. "
                        f"Its validation MAE was {ar.Validation:.2f}, also below {LABEL[runner.model]}'s {all_case.loc[runner.model, 'Validation']:.2f}. "
                        "AR is a useful simple reference for this facility. The supervised models had more inputs, but that did not give them lower Q4 error here.")
        elif case['kind'] == 'regularized_linear':
            takeaway = (f"Training was much more variable: its daily standard deviation was **{pat.loc['Training', 'std']:.1f}**, compared with "
                        f"{pat.loc['Validation', 'std']:.1f} in validation and {pat.loc['Q4', 'std']:.1f} in Q4. "
                        f"Ridge improved on AR in Q4, **{all_case.loc['Ridge', 'Q4']:.2f} versus {ar.Q4:.2f} MAE**. "
                        "The large training spike and quieter later periods matter when reading the curves. We cannot yet separate the benefit of the extra summary features from the benefit of regularization.")
        elif case['kind'] == 'nonlinear':
            takeaway = (f"The ranking reversed. {LABEL[focal]} was worse than AR in validation, **{focal_values.Validation:.2f} versus {ar.Validation:.2f} MAE**, "
                        f"but better in Q4, **{focal_values.Q4:.2f} versus {ar.Q4:.2f}**. "
                        "Read this reversal alongside the staffing-pattern change and the Jan-Sep refit. It is a reason to check stability across periods, not a reason to choose SVR from Q4 after the fact.")
        elif case['kind'] == 'near_tie':
            first, second = q4_order.iloc[0], q4_order.iloc[1]
            takeaway = (f"{LABEL[first.model]} and {LABEL[second.model]} differ by only **{second.mae-first.mae:.3f} MAE** in Q4. "
                        "Their predictions and errors are very close, so the winner label carries little practical weight here. "
                        "This is why an error gap is more informative than counting exact winners. We have not tested whether the small difference is statistically reliable.")
        else:
            takeaway = (f"Boosting's MAE rises from **{focal_values.Training:.2f} in training to {focal_values.Validation:.2f} in validation**, "
                        f"then remains higher at **{focal_values.Q4:.2f} in Q4**. "
                        "The gap was already visible before Q4. Its close training fit did not carry over to new days. Overfitting and a changed staffing pattern are possible explanations; these diagnostics do not separate them.")
        main += f'''### Case {idx}. {case['title']}: {fid} ({facility.size_group})

**Pattern:** Mean staffing is {pat.loc['Training', 'mean']:.1f} in training, {pat.loc['Validation', 'mean']:.1f} in validation and {pat.loc['Q4', 'mean']:.1f} in the scored Q4 window. The daily standard deviations are {pat.loc['Training', 'std']:.1f}, {pat.loc['Validation', 'std']:.1f} and {pat.loc['Q4', 'std']:.1f}. The curves show whether these changes come from spikes or a more sustained shift.

[See every model for facility {fid}](week10_5_appendix.html#facility-{fid}).

{figure(case['figure'], f'Case {idx}: {fid}, {facility.size_group}, H1', 'Top: training fit. Middle: genuine validation predictions. Bottom: saved Q4 H1 forecasts. All periods share a vertical scale; Q4 uses the final Jan-Sep refit.')}

**Where it misses:** The largest scored Q4 H1 miss for {LABEL[focal]} is on {w.date.strftime('%b %d')}: actual {w.actual:.1f}, predicted {w.prediction:.1f}, error {w['miss']:.1f}. Its Q4 prediction standard deviation is {rowmetric.prediction_std:.1f}, compared with {rowmetric.actual_std:.1f} for actual staffing.

**How errors change:** H1 MAE, in CNA minutes per resident-day.

{table(case_table.rename(index=LABEL).reset_index(names='Model'), digits=2)}

**What we learned:** {takeaway}

'''
    main += f'''## 5. What does a changed winner actually cost?

The lowest-error validation model matches the exact Q4 winner in {agreement} of 15 facilities. **This does not show that validation selection is useless.** Two models can be close enough that their order changes without a large change in error.

For each facility, we took the model with the lowest saved validation H1 MAE and looked up its already-saved Q4 H1 MAE. We did not fit it again. The last column is its Q4 MAE minus that of the observed Q4 winner. All values use the same Q4 target dates and CNA minutes per resident-day.

{table(gaps, digits=3)}

The median extra error is **{gaps['Extra Q4 MAE'].median():.3f}**, with a range of {gaps['Extra Q4 MAE'].min():.3f} to {gaps['Extra Q4 MAE'].max():.3f}. In {near_count} of 15 facilities, the gap is no more than half a CNA minute per resident-day. Some gaps are much smaller, while others are larger. Half a minute is only a reading aid here, not an established threshold for operational importance.

The Q4 winner is a **retrospective comparison**, not a deployable selection rule. We must not choose a baseline from Q4 outcomes and then present its score on the same Q4 data as an independent result. The table helps judge the size of the ranking changes; it does not prove a selection rule will work in another quarter.

## 6. Predicting tomorrow is different from predicting ten days ahead

A daily H1 forecast predicts tomorrow from actual staffing through today. Tomorrow's new actual then enters the next daily forecast. In a fixed-origin ten-day path, the origin stays fixed. Lag-based models use their earlier predictions for the later inputs and update the rolling summaries from that mixed history.

For a Nov 1 origin, H1 targets Nov 2 using actuals through Nov 1. H2 targets Nov 3 using the Nov 2 prediction as its newest lag, followed by the Nov 1 actual and older values. It does not use the actual Nov 2 staffing. SARIMA instead uses its native multi-step forecast. Neither approach sees future actuals within a path.

{figure('09_daily_h1_vs_fixed_origin.png', '2: Same dates, different information', 'AR(p) for one facility and the same Nov 2-11 targets. Daily H1 receives new actuals; the fixed Nov 1 path does not. This example explains the task, not the overall model ranking.')}

`ŷ_{{i,t+1}} = f_m(X_{{i,t}})`

`ŷ_{{i,t+h}} = f_m(updated X_{{i,t+h-1}}), h > 1`

`ŷ_{{i,t+2}} = f_m(ŷ_{{i,t+1}}, y_{{i,t}}, y_{{i,t-1}}, ...; updated rolling summaries)`

All settings were selected using **H1 validation**, then evaluated at H1-H10. We are testing how H1-selected configurations behave farther ahead, not finding a separately optimal H7 or H10 configuration.

{figure('02_q4_h2_absolute_mae.png', '3a: Q4 H2 error', 'Absolute MAE on the same target dates as H1. Settings were selected for H1, not H2.')}

{figure('02_q4_h3_absolute_mae.png', '3b: Q4 H3 error', 'The same target dates and model settings. This is a separate horizon, not an H3-tuned experiment.')}

<details>
<summary>H1-H10 results and how to read the old Figure 6</summary>

{figure('03_aggregate_absolute.png', '4a: H1-H10 aggregate error', 'Each cell averages MAE across H1-H10 on common target dates. It is not an H1-only comparison.')}

{figure('03_aggregate_gap.png', '4b: Zero gap does not mean zero error', 'Each cell subtracts its row winner from the H1-H10 aggregate. Zero means no extra error relative to that observed winner, not a perfect forecast.')}

</details>

## 7. What to do next

1. **Review the diagnostics.** Check the staffing spikes, changes between periods and cases with low training error but larger validation error.
2. **Compare the same candidate inputs.** Start with a controlled feature comparison before deciding whether a gain comes from the model or its representation. Keep the current benchmark unchanged as the reference.
3. **Plan prediction intervals.** Set aside suitable calibration data, then report 80%, 90% and 95% coverage, width and interval score. This report does not yet claim calibrated intervals.
4. **Then consider expanding the study.** More facilities or information sharing may be useful, but they should follow the feature and uncertainty checks, not come first.

Three limits stay important: training fit is in-sample; validation was used for tuning; and Q4 has already been inspected, so it is not untouched confirmation. The sample is not a statewide representative estimate. Its size groups use Q2 2025 certified beds as a later proxy, not verified 2024 capacity.

The patterns suggest questions about overfitting, staffing changes and feature redundancy. They do not establish those causes. Week 10's checks of zero and extreme values remain separate from the primary results.

This is a retrospective study that assumes daily staffing is available at each forecast origin. A real-time system would need timely access to that information.

**Questions for the meeting:** Which facility cases should guide the next comparison? Should we compare lags alone with lags plus summaries first? Which separate period should we reserve for interval calibration and later evaluation?

## 8. Supporting details

The main findings are above. The [facility appendix](week10_5_appendix.html#choose-a-facility) has an ID-based contents list and all 60 plots. The [technical report](week10_5_technical_report.md) contains the replay checks, hashes and reproduction steps.

<details>
<summary>Facility list, candidate settings and full tables</summary>

### The 15 facilities

The cohort was selected from Jan-Sep availability, not Q4 performance. Small means fewer than 50 beds, medium 50-100 and large more than 100, using the later Q2 2025 bed metadata.

{table(facility_table, digits=0)}

### Candidate settings

{table(inputs)}

Seven days represents a weekly pattern; fourteen days gives two weeks of history. These were designed candidate windows, not evidence that they are optimal. PACF could guide a future lag check. It did not replace validation here.

The SARIMA candidates were (1,0,0), (2,0,0), (1,0,0) with seasonal (1,0,0,7), (1,0,1), and (1,0,1) with seasonal (1,0,1,7). Nonseasonal candidates used seasonal order (0,0,0,0). All included a constant. Failed candidates were skipped; the saved records do not establish that every candidate converged.

Settings were chosen separately by facility and model using Jul-Sep rolling H1 MAE. Input scaling used the fitting period only. Lasso, SVR and MLP also scaled the outcome. MLP used batches of 32, no shuffling, at most 300 epochs and patience 25, with a minimum validation improvement of 0.0001. Week 10.5 replayed the saved epoch count; it did not choose it again.

The original selection code used raw predictions for supervised models and nonnegative predictions for SARIMA. Displayed diagnostics use nonnegative predictions to match Q4. There were {manifest['negative_raw_prediction_count']} negative raw development predictions. The raw selection-score replay was checked separately.

### Selected settings for every facility

Persistence and seasonal naive are untuned. These tables cover the other nine models. Seeds and per-model validation scores are in the facility appendix.

{selected_sections}

### Full pooled H1 errors

{table(period_summary.reset_index(names='Model'), digits=2)}

These are average facility MAEs. Equal numbers of scored days within a period mean they also equal pooled daily MAEs. They are not percentages. The fitting periods differ, as shown in the timeline.

</details>

'''
    css = renderer.CSS + '''
table{white-space:normal;table-layout:auto}th,td{text-align:left;vertical-align:top;overflow-wrap:anywhere;padding:7px 8px}
@media print{body{font-size:9.5pt;line-height:1.3}h1{font-size:23pt}h2{font-size:17pt}h3{font-size:13pt;margin-top:14px;margin-bottom:10px}table{font-size:8pt;break-inside:avoid}th,td{padding:4px}tr{break-inside:avoid}thead{display:table-header-group}figure{break-inside:avoid;break-after:avoid;margin-top:12px}h1,h2,h3{break-after:avoid}h3[id^="case-"],h2[id^="5-"],h2[id^="7-"],h2[id^="8-"]{break-before:page}img{max-height:8.0in;object-fit:contain}img[alt^="Case"]{max-height:4.5in;margin:auto}a{color:inherit}.caption{font-size:8.5pt;margin-bottom:12px}summary{break-after:avoid}.equation{font-size:12pt}}
'''
    def html_document(text, title):
        return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><meta name="viewport" content="width=device-width,initial-scale=1"><style>{css}</style></head><body>' + renderer.markdown_to_html(text) + renderer.VIEWER + '</body></html>'
    (reports / 'week10_5_main_report.md').write_text(main)
    (reports / 'week10_5_main_report.html').write_text(html_document(main, 'Week 10.5 main report'))

    appendix = '''# Week 10.5 facility appendix

Start with the [main report](week10_5_main_report.html). Here you can check any facility from the heatmaps or case studies. Each facility has four plot groups, so all 11 models are available without putting 11 lines on one panel.

## Choose a facility

'''
    for size in ['small', 'medium', 'large']:
        ids = cohort.loc[cohort.size_group.eq(size), 'provider_id']
        appendix += f'- **{size.capitalize()}:** ' + ', '.join(f'[{fid}](#facility-{fid})' for fid in ids) + '\n'
    appendix += '''

Training shows Jan-Jun fitted H1 values. Validation shows Jul-Sep predictions from that same Jan-Jun fit. Q4 shows saved H1 predictions from the final Jan-Sep refit. The Q4 plots cover Oct 1-Dec 22; their error tables use Oct 10-Dec 22. Vertical scales stay the same across periods within each plot group.

Remember: training is in-sample, validation was used for tuning, and Q4 winners are retrospective.

'''
    from week10_5_plots import GROUPS
    for facility in cohort.itertuples():
        fid = facility.provider_id
        appendix += f'## Facility {fid}\n\n**{facility.facility_name} ({facility.size_group})**\n\n[Back to the facility list](#choose-a-facility).\n\n'
        values = metrics.loc[metrics.facility.eq(fid)].pivot(index='model', columns='period', values='mae').reindex(MODELS)[['Training', 'Validation', 'Q4']]
        appendix += '### H1 errors\n\nMAE in CNA minutes per resident-day.\n\n' + table(values.rename(index=LABEL).reset_index(names='Model'), digits=2) + '\n\n'
        st = settings.loc[settings.facility.eq(fid), ['model', 'selected_setting', 'validation_mae', 'selected_epochs', 'seed']].copy()
        st.model = st.model.map(LABEL)
        st = st.fillna('Not applicable')
        st.columns = ['Model', 'Chosen setting', 'Validation MAE', 'MLP epochs', 'Seed']
        appendix += '### Chosen settings\n\n' + table(st, digits=4) + '\n\nPersistence and seasonal naive have no fitted parameters or tuning.\n\n'
        for group, models in GROUPS.items():
            appendix += figure(f'appendix/{fid}_{group}.png', f'{fid}: ' + ', '.join(LABEL[m] for m in models), 'Actual staffing is the dark line. Top: training. Middle: genuine validation, not final-refit fitting. Bottom: saved Q4 H1. The vertical scale is shared across periods.') + '\n'
        appendix += '[Choose another facility](#choose-a-facility) or [return to the main report](week10_5_main_report.html).\n\n'
    (reports / 'week10_5_appendix.md').write_text(appendix)
    (reports / 'week10_5_appendix.html').write_text(html_document(appendix, 'Week 10.5 facility appendix'))

    technical = f'''# Week 10.5 technical report

Week 10.5 rebuilds development diagnostics using settings already chosen in Week 10. It does not search for new settings, choose new MLP epochs or replace saved Q4 forecasts. The latest update changes the report order, case explanations, validation-choice comparison and appendix links only.

## What was checked

- {manifest['score_replay_checks']} replay checks passed: 135 validation scores and 135 first-saved-Q4 predictions. Tolerances were 1e-6 absolute and 1e-7 relative.
- All 165 facility/model Q4 H1 MAEs match the saved Week 10 metrics within 1e-10 absolute error.
- The latest input date is before the target date for every record. Training remains an in-sample diagnostic; this date check does not make training an out-of-sample test.
- The original Week 10 code, reports and result hashes were unchanged by reconstruction and plotting.
- Fitting used PBJ ratios at their original precision, not rounded outcome CSVs.
- After the shared 14-day warm-up, training has 168 targets and validation 92. Q4 scoring has 74 targets; saved Q4 H1 plots have 83.
- SARIMA training values are one-step filtered predictions. During validation, actual values are appended with refit=False. Parameters stay fixed.
- Both raw and nonnegative development predictions are saved. Selection replay follows Week 10's original rule: raw for supervised models, nonnegative for SARIMA. There were {manifest['negative_raw_prediction_count']} negative raw development predictions.

## How the case examples were chosen

The AR case has the largest winner-to-runner-up margin among Q4 H1 AR winners. The regularized-linear case has the largest AR-minus-best-Ridge/Lasso gap. The nonlinear case has the largest AR-minus-winner gap among Tree, RF, Boosting, RBF-SVR and MLP winners. The near-tie case has the smallest first-to-second Q4 H1 gap. The training-gap case has the largest minimum of validation/train and Q4/train error ratios among Tree, RF, Boosting and MLP.

These choices are retrospective examples, not deployment decisions or tests of cause. More than one case category can use the same facility.

## Validation choice versus Q4 winner

For each facility, choose the model with the lowest saved validation H1 MAE across all 11 models. Look up its saved Q4 H1 MAE, then subtract the lowest Q4 H1 MAE. The comparison uses Oct 10-Dec 22 for every model. It does not refit models or change predictions. Exact match is {agreement}/15; the median extra MAE is {gaps['Extra Q4 MAE'].median():.6f}.

The model choice is a comparison made for this report from already-known validation scores. It was not a previously frozen deployment policy. We do not treat the observed Q4 winner as an independently selected baseline. Ties follow the saved metric row order. The half-minute example in the main report is a reading aid, not a validated operational threshold.

## Reproduce the reports and checks

Run `python3 "week 10.5/code/build_week10_5_reports.py"` from the repository root to rebuild the reports from saved results without fitting. Optional `--source-root` and `--output-root` arguments allow a separate output folder. Run `export_week10_5_pdf.cjs` to print the main HTML, with supporting sections open at the end. It records matching HTML and PDF hashes.

Run `python3 "week 10.5/code/validate_week10_5.py"` after export. It checks the source hashes, replay checks, all 495 H1 period MAEs, all 13,695 saved Q4 H1 predictions, report links, comparison values and matching PDF hashes.

For a full diagnostic replay, use `run_week10_5.py` and the original fitting versions: NumPy 2.3.4, pandas 2.3.3, scikit-learn 1.7.2 and statsmodels 0.14.5. Stop if replay scores do not match. `create_week10_5_figures.py` rebuilds figures from saved diagnostics without fitting.

## Reproducibility status

The original diagnostic run recorded git commit `{manifest['git_commit']}` and dirty-tree status `{manifest['git_dirty']}`. Current source hashes, per-facility seeds/settings, cohort and dates are saved in Results. The report revision updates the delivered report-code hashes, while retaining the earlier hash record. This was not a clean-commit confirmatory run.

## Next work, in order

Review diagnostics, compare a shared candidate input set, design interval calibration, then consider more facilities or sharing. No new predictors, common-input refitting experiment, calibrated intervals, new facilities, sharing model or untouched confirmation result is claimed here. The Q4 benchmark stays as the reference.
'''
    (reports / 'week10_5_technical_report.md').write_text(technical)
    (reports / 'README.md').write_text('''# Week 10.5

Open [the main HTML report](week10_5_main_report.html) first. It starts with the question, the 11-model inputs, timeline, heatmaps and case studies. The matching PDF has the same content. Full facility names and settings are at the end, not before the results.

- Main Markdown is the editable report text.
- [The facility appendix](week10_5_appendix.html#choose-a-facility) has links to all 15 IDs and all 60 plots.
- [The technical report](week10_5_technical_report.md) explains the checks and reproduction steps.

Next: review the diagnostics, compare the same candidate inputs, plan intervals, then consider a larger cohort or sharing. Week 10 and the saved predictions are unchanged.
''')
    (reports / '00_READ_ME_FIRST.md').write_text('''# Start here

Open [the Week 10.5 main report](week10_5_main_report.html). The PDF beside it has the same content. The results come before the full facility and settings lists.

The [appendix](week10_5_appendix.html#choose-a-facility) lets you jump to any of the 15 facilities. Each case in the main report links to its facility. The technical report holds the reproduction checks.

Next we will review the diagnostics, compare the same candidate inputs, and plan prediction intervals. We will consider more facilities or sharing after those checks. No forecasts were changed in this report update.
''')
    (results / 'README.md').write_text('''# Week 10.5 results

Read the main report in `week 10.5/documents` first.

- `diagnostics/`: saved daily predictions, cohort, settings and case choices.
- `metrics/`: period errors, saved Q4 horizon metrics, and the new validation-choice versus Q4-winner gap table.
- `figures/`: main figures. `figures/appendix/`: 60 facility plots.
- `audit/`: replay checks, source hashes and HTML/PDF export checks.

The report update does not change model fitting, saved predictions, error metrics or figures.
''')
    (output / 'week 10.5/code/README.md').write_text('''# Week 10.5 code

For a report-only update, run `python3 "week 10.5/code/build_week10_5_reports.py"`, then export the HTML with `export_week10_5_pdf.cjs` and run `validate_week10_5.py`. PDF export needs Node, Playwright and local Chrome. All supporting details print at the end.

`run_week10_5.py` replays frozen Week 10 settings. It never searches for new settings. `week10_5_plots.py` and `create_week10_5_figures.py` build the figures. Use the original Week 10 fitting versions and stop if replay checks fail.

The report builder keeps the 11-model input table up front, compares AR with the actual runner-up, explains each case separately, adds Q4 error gaps and builds stable appendix links. None of this requires changing predictions or refitting models.
''')
    manifest.setdefault('report_revision_initial_code_hashes', manifest['diagnostic_code_hashes'].copy())
    manifest['last_report_update_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['diagnostic_code_hashes'] = {str(p.relative_to(output)): sha(p) for p in sorted((output / 'week 10.5/code').glob('*')) if p.is_file()}
    (results / 'audit/run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Built revised main report, linked appendix and technical report; no model fitting.', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output-root', type=Path, default=None)
    args = parser.parse_args()
    build(args.source_root, args.output_root or args.source_root)
