#!/usr/bin/env python3
"""Human-readable Week 11 reports from frozen experiment outputs."""
import argparse
import importlib.util
import json
import re
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import pandas as pd
from week11_features import FEATURES,SOURCES,digest

def without_file_links(text):
    """Keep reference URLs and same-document navigation, not cross-file links.

    Markdown image references remain editable source assets; the HTML renderer
    embeds those images as data URIs, so the delivered HTML/PDF is self-contained.
    """
    def replace(match):
        label,target=match.groups()
        return match.group(0) if target.startswith(('#','https://','http://')) else label
    return re.sub(r'(?<!!)\[([^\]]+)\]\(([^)]+)\)',replace,text)

def build(root,output):
    results=output/'week 11/visualizations'; reports=output/'week 11/documents'
    reports.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('week10_renderer',root/'week 10/code/build_week10_reports.py')
    renderer=importlib.util.module_from_spec(spec); spec.loader.exec_module(renderer); renderer.REPORTS=reports
    table=renderer.markdown_table
    protocol=json.loads((results/'audit/protocol.json').read_text()); config=protocol['config']
    frozen=json.loads((results/'audit/point_setup_frozen.json').read_text())
    selected=json.loads((results/'selection/selected_models.json').read_text())
    cohort=pd.read_csv(results/'diagnostics/cohort.csv',dtype={'provider_id':str})
    points=pd.read_csv(results/'metrics/common_targets_horizon.csv')
    facility_metrics=pd.read_csv(results/'metrics/common_targets_facility.csv',dtype={'facility':str})
    paired=pd.read_csv(results/'metrics/paired_information_gain.csv',dtype={'facility':str})
    intervals=pd.read_csv(results/'metrics/interval_overall.csv')
    examples=json.loads((results/'diagnostics/report_examples.json').read_text())
    diagnostics=json.loads((results/'diagnostics/report_diagnostics.json').read_text())
    period_errors=pd.read_csv(results/'diagnostics/h1_period_metrics.csv',dtype={'facility':str})
    def case_table(fid,families,inputs):
        rows=period_errors.loc[period_errors.facility.eq(fid)&period_errors.family.isin(families)&period_errors.information_set.isin(inputs)]
        tab=rows.pivot(index=['family','information_set'],columns='period',values='mae').reindex(columns=['Training','Validation','Q4']).reset_index()
        tab.columns=['Approach','Inputs','Training H1 MAE','Validation H1 MAE','Q4 H1 MAE']
        return table(tab,digits=2)
    def metric(fid,family,info,period,column='mae'):
        return float(period_errors.loc[period_errors.facility.eq(fid)&period_errors.family.eq(family)&period_errors.information_set.eq(info)&period_errors.period.eq(period),column].iloc[0])
    candidates=[row for p in sorted((results/'selection').glob('*_candidates.json')) for row in json.loads(p.read_text())]
    failed=sum(r['status']!='ok' for r in candidates)
    source_audit=pd.read_csv(results/'diagnostics/development_source_audit.csv')
    active=pd.concat([pd.read_csv(p) for p in (results/'selection').glob('*_training_feature_scores.csv')])
    active_counts=active.loc[active.family.eq('ARX')].groupby('facility').training_nonconstant.sum()
    main_h1=points.loc[points.horizon.eq(1)&points.information_set.ne('Baseline')].sort_values('mae')
    winner=main_h1.iloc[0]
    expanded_winner=main_h1.loc[main_h1.information_set.eq('Expanded')].iloc[0]
    gains=[]
    for family,g in paired.loc[paired.horizon.eq(1)].groupby('family'):
        v=g.improvement_cna_minus_expanded
        gains.append(dict(Approach=family,mean_H1_MAE_improvement=float(v.mean()),better=int((v>1e-8).sum()),same=int((v.abs()<=1e-8).sum()),worse=int((v < -1e-8).sum())))
    gain_table=pd.DataFrame(gains)
    total_better=int(gain_table.better.sum()); total_same=int(gain_table.same.sum()); total_worse=int(gain_table.worse.sum())
    gain_table.to_csv(results/'metrics/h1_information_gain_summary.csv',index=False)
    excluded=int(points.loc[points.horizon.eq(1)&points.family.eq('ARX')&points.information_set.eq('Expanded'),'mape_excluded'].iloc[0])
    short=points.pivot(index=['family','information_set'],columns='horizon',values=['mae','mape'])
    short.columns=[f'{metric.upper()} H{h}' for metric,h in short.columns]
    short=short.reset_index().rename(columns={'family':'Approach','information_set':'Inputs'})
    selected_rows=[]
    for r in selected:
        source_groups=sorted(set(FEATURES.set_index('feature').loc[r['feature_names'],'source']))
        selected_rows.append(dict(facility=r['facility'],family=r['family'],information_set=r['information_set'],p=r['p'],recipe=r['recipe'],
                                  input_count=r['feature_count'],effective_rank=r['final_feature_rank'],validation_mae=r['validation_mae'],
                                  epochs=r['selected_epochs'],setting=json.dumps(r['setting']),sources=', '.join(source_groups),features=', '.join(r['feature_names'])))
    selected_table=pd.DataFrame(selected_rows)
    external_selections=selected_table.loc[selected_table.information_set.eq('Expanded')&selected_table.sources.ne('cna')]
    selected_table.to_csv(results/'selection/selected_model_summary.csv',index=False)
    interval90=intervals.loc[intervals.information_set.eq('Expanded')&intervals.level.eq(.9),['family','coverage','mean_width','mis']].copy()
    interval90['coverage']=interval90.coverage*100
    interval90.columns=['Approach','90% interval coverage (%)','Mean width','MIS']
    facility_intervals=pd.read_csv(results/'metrics/interval_facility.csv')
    facility90=facility_intervals.loc[facility_intervals.information_set.eq('Expanded')&facility_intervals.level.eq(.9)]
    low=int((intervals.loc[intervals.information_set.eq('Expanded'),'coverage']<intervals.loc[intervals.information_set.eq('Expanded'),'level']).sum())
    def fig(name,title,caption): return f'![{title}](../visualizations/figures/{name})\n\n*{caption}*\n'
    sources=pd.DataFrame([dict(Source=s[0],Column=s[1],Unit=s[2],Purpose=s[3]) for s in SOURCES])
    source_purposes={'cna':'Recent CNA staffing per resident','residents':'Number of residents','rn':'Recent RN hours','lpn':'Recent LPN hours','rn_don':'RN director-of-nursing hours','rn_admin':'RN administration hours','lpn_admin':'LPN administration hours','na_training':'Nurse-aide-in-training hours','med_aide':'Medication-aide hours'}
    sources['Purpose']=sources.Source.map(source_purposes)
    main=f'''# Week 11: Do additional histories improve CNA forecasts?

## 1. What I tested and what I found

In Week 10, AR did well overall when forecasting CNA staffing, but other models did better at some facilities. This week, I asked whether that changes when the models can also use past resident counts and other staffing records.

I compared ARX, SARIMAX, Random Forest (RF) and a small neural network (MLP) at the same 15 facilities. Each approach had two versions: **CNA-only**, which could use only past CNA staffing, and **Expanded**, which could also choose from resident and other staffing histories. Inputs and settings were chosen using July-September validation, before calculating the new Q4 forecasts.

**CNA-only {winner.family} had the lowest average next-day error: {winner.mae:.2f} CNA minutes per resident-day.** Among the expanded versions, {expanded_winner.family} had the lowest error at {expanded_winner.mae:.2f}. Extra histories helped some facilities, but did not give a consistent improvement across the group.

Here, H1 means one day ahead, H2 means two days ahead and H3 means three days ahead. MAE is the average size of the prediction error; lower is better.

The table compares each expanded version with its CNA-only version. A positive improvement means that allowing extra histories reduced Q4 H1 error.

{table(gain_table.rename(columns={'mean_H1_MAE_improvement':'Mean H1 MAE improvement','better':'Facilities better','same':'Same','worse':'Worse'}),digits=3)}

Across the 60 comparisons, expanded versions did better in **{total_better}**, stayed essentially the same in **{total_same}**, and did worse in **{total_worse}**. The facility cases below show both the useful gains and the failures.

## 2. How Week 11 builds on the earlier work

| Version | What it adds |
| --- | --- |
| Week 10 | Compared forecasts based on CNA history. AR had the lowest overall error, with different winners at individual facilities. |
| Week 10.5 | Examined those results more closely: model inputs, training and validation errors, and plots for each facility. |
| Week 11 | Gave four approaches the same set of candidate histories, selected inputs and settings again, then produced new H1-H3 forecasts and prediction intervals. |

Week 11 keeps the same facilities and overall study design. Tuning was already part of Week 10; the new step is letting every approach start with the same candidate predictors and choose a suitable subset. All Week 11 models were selected and fitted again for this experiment.

| Step | Week 11 design |
| --- | --- |
| Initial fit | Jan-Jun 2024; 168 training days after leaving 14 days to build the first inputs |
| Select inputs and settings | Jul-Sep H1 MAE; a separate selection for each facility and approach |
| Fit the final models | Jan-Sep, keeping the selected inputs, settings and MLP training duration |
| Lock the setup | Save all 120 fitted models and their settings before generating Q4 forecasts |
| Evaluate point forecasts | H1-H3 on the same Oct 3-Dec 29 dates: 88 days per facility and horizon |
| Set interval widths | Use forecast errors from Oct 3-31, after fixing the point models |
| Evaluate intervals | Nov 3-Dec 29: 57 days per facility and horizon |

There are five small, five medium and five large facilities. The size groups use the available Q2 2025 bed records, not verified 2024 capacity. They are descriptive groups, not model inputs. Every model is fitted to one facility; there is no information sharing between facilities in this experiment.

**Q4 is a retrospective evaluation.** I had already examined this quarter in earlier weeks. Although Week 11 choices were fixed before its new Q4 forecasts were calculated, Q4 is not an untouched confirmation period.

Week 10.5 used Oct 10-Dec 22 for its main summary; this report uses Oct 3-Dec 29. The models and dates both differ, so a lower headline MAE here would not, by itself, show progress over the earlier benchmark.

## 3. The shared candidate inputs

The outcome is **CNA minutes per resident-day**, calculated as 60 x CNA hours / resident count. The nine source histories are listed below. Other staffing fields use reported hours, without adding employee and contractor subtotals again.

{table(sources)}

Resident counts describe how many people the facility was caring for. Other staffing histories describe its recent staffing mix. I included them to test whether that context helps forecast CNA staffing.

From these histories, I built **90 candidate features**:

- CNA: the latest 14 daily values, plus 7-day mean, 14-day mean, 7-day standard deviation and 7-day range: 18 features.
- Each of the other eight histories: values at lags 1, 2, 3, 7 and 14, plus the same four summaries: 9 features each.
- Total: 18 + 8 x 9 = 90. Lag 1 is the most recent observation available when making the forecast.

These are possible inputs, not 90 inputs forced into every model. **Only {len(external_selections)} of the 60 expanded models selected any non-CNA history.** The remaining selections used CNA history only.

The 7- and 14-day windows give a one- and two-week view. Means describe the recent level; standard deviation and range describe how much it varies. Range is the maximum minus the minimum, and standard deviation uses ddof=0. These windows were design choices to test, not established optimal windows.

Some features never change during a facility's training period. After identifying these, the number of nonconstant candidates ranges from {int(active_counts.min())} to {int(active_counts.max())}. Missing history values are carried forward from earlier days only. Remaining missing inputs use medians calculated from the fitting period.

### How inputs are selected

Each approach tries 1, 7 or 14 consecutive CNA lags. The CNA-only version can also add the four CNA summaries. The expanded version tries those same choices, plus options that add the top 4 or 12 other features. It can therefore settle on a CNA-only setup if that works best in validation.

Feature ranking uses January-June data only. ARX and SARIMAX use Spearman correlation, RF uses a small screening forest, and MLP uses mutual information. July-September H1 MAE then selects the feature subset and settings for each facility. Q4 is not used for either step.

There are up to 18 CNA-only configurations and 36 expanded configurations per approach and facility, with three model settings for each input recipe. The expanded search has more chances to find a good validation score. That is one reason to check whether a small validation gain survives into Q4.

ARX is linear regression with Ridge regularization on the selected inputs. SARIMAX adds moving-average and optional weekly seasonal error patterns. Both use explicit CNA lags; SARIMAX does not duplicate them in its native AR order. RF uses an ensemble of trees, while MLP uses a small neural network. All four can start from the same candidate features, but their final selected inputs may differ.

The search rejected {failed} candidate entries that failed to fit or converge. They were excluded from selection. SARIMAX also removes exact input redundancy during fitting, such as a rolling mean already represented by its individual daily lags.

## 4. How the forecasts are made

At the forecast origin, t, the model has actual observations through that day. It predicts tomorrow first. To predict the following day, it adds its own first prediction to the CNA history and recalculates the rolling summaries. H3 uses both earlier predictions in the same way.

Future resident counts and other staffing values are unknown. For H2 and H3, **each non-CNA history is held at its last observed value**. No future actual resident, RN or LPN value enters the forecast.

The next day, the model gets the newly observed histories and starts another path. Its fitted parameters stay fixed throughout Q4. SARIMAX updates its internal state as observations arrive, without refitting. Negative predictions are set to zero; actual observations are left unchanged.

| Forecast | CNA inputs inside the path | Resident and other staffing inputs |
| --- | --- | --- |
| H1 | Actual CNA through t | Actual histories through t |
| H2 | Actual through t, then the H1 prediction | Last observed values carried forward |
| H3 | Actual through t, then the H1 and H2 predictions | Last observed values carried forward |

This study uses PBJ records retrospectively and assumes daily histories are available when the forecast is made. Operational use would require access to sufficiently timely staffing records.

## 5. H1, H2 and H3 point results

Errors generally rise from H1 to H3. The expanded ARX and SARIMAX versions lose more accuracy over these steps than their CNA-only versions. The table includes three simple baselines: repeating the latest value, repeating last week's value, and using the last seven-day mean.

{fig('01_point_forecast_comparison.png','Shared histories and horizon comparison','Solid lines are expanded versions; dashed lines are CNA-only. All use the same Oct 3-Dec 29 target dates. Inputs and settings were selected for H1, not separately for H2 or H3.')}

{table(short,digits=2)}

MAE includes all finite actual observations, including zero. **MAPE excludes actual values at or below 1 CNA minute per resident-day**, where percentage errors would be undefined or unstable. This excludes {excluded} of 1,320 H1 facility-days. The same rule applies to every model and horizon; it is a numerical safeguard, not a clinical cutoff.

These results show how H1-selected models behave farther ahead. They do not identify the best settings specifically for H2 or H3.

## 6. What changes from training to Q4?

The next three heatmaps follow the Week 11 models from training through validation to Q4. They use the same facility order, eight model columns and color scale, from 0 to {diagnostics['heatmap_vmax']:.2f}. Each cell is **absolute H1 MAE** in CNA minutes per resident-day. Lower is better. Unlike the improvement map in Section 7, zero here would mean no prediction error.

{fig('05_h1_training_absolute_mae.png','Training H1 MAE for the Week 11 models','Jan 15-Jun 30: 168 fitted days per cell. This is in-sample training fit, not forecasting accuracy. CNA-only versions are on the left and expanded versions on the right.')}

{fig('05_h1_validation_absolute_mae.png','Validation H1 MAE for the Week 11 models','Jul 1-Sep 30: 92 next-day predictions per cell from the Jan-Jun fit. Histories update before each prediction. This period was used to choose inputs and settings, so it is not an independent test.')}

{fig('05_h1_q4_absolute_mae.png','Q4 H1 MAE for the Week 11 models','Oct 3-Dec 29: 88 next-day forecasts per cell. The final models were refit on Jan-Sep, then kept fixed. They therefore had more fitting data than the models used for the first two maps.')}

Reading across these periods helps identify where a good fit carries forward and where it does not. However, the data pattern and fitting sample both change. A larger Q4 error alone cannot tell us whether a model overfit.

## 7. Which facilities benefit from the extra histories?

{fig('02_h1_information_gain.png','H1 improvement differs by facility','Positive values mean lower MAE with the expanded version; negative values mean higher MAE. Zero is no difference between versions, not a perfect forecast. Many expanded selections chose the same setup as CNA-only.')}

The following cases explain the largest SARIMAX gain, the largest SARIMAX loss, and the largest RF gain. I chose these cases after reviewing Q4, along with the two ARX-MLP comparisons in Section 8. They are examples to help interpret the results; no model was changed in response to them.

When an expanded version chooses different inputs, it may also choose different lag lengths and settings. Its gain or loss therefore belongs to the whole fitted model, not to one staffing variable on its own.

'''
    for index,example in enumerate(examples,1):
        fid,family=example['facility'],example['family']
        records=[r for r in selected if r['facility']==fid and r['family']==family]
        external=sorted(set(FEATURES.set_index('feature').loc[next(r for r in records if r['information_set']=='Expanded')['feature_names'],'source'])-{'cna'})
        source_labels={'residents':'resident counts','rn':'RN hours','lpn':'LPN hours','rn_don':'RN director-of-nursing hours','rn_admin':'RN administration hours','lpn_admin':'LPN administration hours','na_training':'nurse-aide-in-training hours','med_aide':'medication-aide hours'}
        names=[source_labels[name] for name in external]
        external_description=names[0] if len(names)==1 else ' and '.join(names) if len(names)==2 else ', '.join(names[:-1])+', and '+names[-1] if names else 'no extra histories'
        if fid=='105886':
            lesson=f"The small validation improvement ({metric(fid,family,'CNA-only','Validation'):.2f} to {metric(fid,family,'Expanded','Validation'):.2f}) carries into Q4. Both versions still have higher error in Q4, when staffing varies more: its standard deviation rises from {metric(fid,family,'Expanded','Validation','actual_std'):.2f} to {metric(fid,family,'Expanded','Q4','actual_std'):.2f}. Adding resident history was useful here, but neither version follows all of the late-year swings."
        elif fid=='105937':
            lesson=f"Validation barely separates the versions: {metric(fid,family,'CNA-only','Validation'):.2f} versus {metric(fid,family,'Expanded','Validation'):.2f}. In Q4, the expanded forecast stays too high for much of the period. On average it overpredicts by {metric(fid,family,'Expanded','Q4','bias'):.2f} minutes, compared with {metric(fid,family,'CNA-only','Q4','bias'):.2f} for CNA-only. That persistent bias helps explain the jump in MAE. The small validation advantage was not reliable here. Overfitting, changed input relationships and the Jan-Sep refit remain possible explanations; these results do not separate them."
        else:
            lesson=f"Both RF versions fit training better than they predict validation. With extra histories, validation MAE falls from {metric(fid,family,'CNA-only','Validation'):.2f} to {metric(fid,family,'Expanded','Validation'):.2f}, and Q4 MAE falls from {metric(fid,family,'CNA-only','Q4'):.2f} to {metric(fid,family,'Expanded','Q4'):.2f}. The gain is small. The Q4 curves still miss sharp daily rises and falls, which remain the main difficulty at this facility."
        main+=f'''### Example {index}. Facility {fid}, {family}

The expanded {family} model selected {external_description}. Its Q4 H1 MAE is {example['expanded_mae']:.2f}, compared with {example['cna_mae']:.2f} for CNA-only.

{case_table(fid,[family],['CNA-only','Expanded'])}

{fig(example['figure'],f'Example {index}: {fid}, {family}','Top: Jan-Jun fitted values. Middle: Q3 next-day predictions. Bottom: Q4 next-day forecasts after the Jan-Sep refit. All three panels use the same vertical scale.')}

{lesson}

'''
    main+='''## 8. ARX and MLP do not rank the same at every facility

The next two facilities compare the expanded ARX and MLP versions directly. They had the same candidate pool, but selected different inputs and settings. The comparison is therefore between their final fitted models, not just a linear and a nonlinear formula with identical inputs. A winning model alone cannot tell us that a facility's staffing pattern is inherently linear or nonlinear.

'''
    for index,case in enumerate(diagnostics['comparisons'],4):
        fid=case['facility']
        if fid=='105250':
            selected_note='ARX chose the latest 14 CNA values. MLP chose five inputs: the latest CNA value, two CNA means, the 14-day resident mean and the 7-day mean of RN administration hours.'
            lesson=f"ARX has slightly lower validation error ({metric(fid,'ARX','Expanded','Validation'):.2f} versus {metric(fid,'MLP','Expanded','Validation'):.2f}) and a clearer Q4 advantage ({metric(fid,'ARX','Expanded','Q4'):.2f} versus {metric(fid,'MLP','Expanded','Q4'):.2f}). The MLP predictions sit too high in Q4, overpredicting by {metric(fid,'MLP','Expanded','Q4','bias'):.2f} minutes on average. MLP also has higher training error, so this is not the usual pattern of an almost perfect training fit followed by poor forecasts. The selected ARX model tracks the Q4 staffing level more closely."
        else:
            selected_note='Neither expanded model chose anything beyond CNA history. ARX used 14 lags; MLP used the latest CNA value and the four CNA summaries. Extra histories were available, but validation did not select them.'
            lesson=f"Here the ranking reverses between periods. ARX has lower validation MAE ({metric(fid,'ARX','Expanded','Validation'):.2f} versus {metric(fid,'MLP','Expanded','Validation'):.2f}), while MLP has lower Q4 MAE ({metric(fid,'MLP','Expanded','Q4'):.2f} versus {metric(fid,'ARX','Expanded','Q4'):.2f}). Staffing also varies less in Q4 than in validation: standard deviation falls from {metric(fid,'ARX','Expanded','Validation','actual_std'):.2f} to {metric(fid,'ARX','Expanded','Q4','actual_std'):.2f}. MLP still underpredicts by {abs(metric(fid,'MLP','Expanded','Q4','bias')):.2f} minutes on average. Its lower Q4 error is worth noting, but Q3 would not have told us to choose it over ARX."
        main+=f'''### Example {index}. Facility {fid}, expanded ARX and MLP

{selected_note}

{case_table(fid,['ARX','MLP'],['Expanded'])}

{fig(case['figure'],f'Example {index}: {fid}, expanded ARX and MLP','Expanded ARX and MLP against actual staffing. Top: training fit. Middle: Q3 validation. Bottom: Q4 after refitting on Jan-Sep. The vertical scale is the same across periods.')}

{lesson}

'''
    band=diagnostics['band']
    main+=f'''## 9. How much uncertainty do the intervals capture?

A point forecast gives one predicted staffing value. A prediction interval gives a range around it. After fixing the point models, I used their 29 daily forecast errors from Oct 3-31 to set separate 80%, 90% and 95% interval widths for each facility, model and horizon.

I evaluated the intervals on **Nov 3-Dec 29**. Starting on Nov 3 ensures that all October calibration observations are already known, even when making an H3 forecast. The Q3 errors used for model selection were not reused as the interval calibration sample.

{fig('04_interval_coverage_and_width.png','Check coverage and width together','Expanded models, Nov 3-Dec 29, combining H1-H3 and all 15 facilities. Left: measured coverage against the intended level. Right: average interval width. October errors set the widths before this assessment period.')}

For the 90% intervals:

{table(interval90,digits=2)}

Coverage is the percentage of observations inside the band. Width is the distance between its lower and upper bounds. Mean interval score (MIS) penalizes wide bands and observations falling outside them; lower is better when comparing the same intended coverage. Width and MIS use CNA minutes per resident-day.

Across the four expanded approaches and three interval levels, {12-low} of 12 pooled results meet or exceed the intended coverage. The full 80/90/95% table is at the end of this report.

However, the combined result hides large local differences. **{int((facility90.coverage<.9).sum())} of {len(facility90)} expanded facility-model-horizon combinations have coverage below 90%.** Individual coverage ranges from {facility90.coverage.min()*100:.1f}% to {facility90.coverage.max()*100:.1f}%. A pooled figure near 92% therefore does not mean the intervals work equally well at every facility.

### What a 90% prediction band looks like at one facility

{fig(band['figure'],'A 90 percent interval can miss much more often at one facility','Facility '+band['facility']+', expanded '+band['family']+', H1. The shaded area is the intended 90% prediction interval. Red dots mark actual staffing outside it. All dates are from the later interval-assessment period.')}

At this facility, the band contains **{band['covered']} of {band['n']} daily observations ({band['coverage']*100:.1f}%)**, well below the intended 90%. Its mean width is {band['mean_width']:.2f} and MIS is {band['mis']:.2f}. I chose this example because it has the lowest H1 coverage among the 30 expanded RF/MLP facility results. It shows a failure that the pooled average hides, rather than a typical facility.

These are residual-based, conformal-style intervals. Staffing patterns can change, and errors on nearby days can be related, so the usual conformal coverage guarantee cannot be assumed here. The 29-day calibration period is also short, especially for a 95% interval. The observed coverage needs further checking before these bands could support staffing alerts or other operational decisions.

## 10. What we learned, and what comes next

CNA-only ARX remains a strong baseline for these 15 facilities. Allowing resident and other staffing histories helps in some cases, but the average benefit is small for RF and negative for the other approaches. The large loss at 105937 shows why a slightly better validation score is not enough to trust an expanded model.

The ARX-MLP comparisons also show that the best overall approach will not necessarily win at each facility. Those differences are worth understanding, but choosing a model from its Q4 result and reporting that same Q4 score would overstate how well the choice works.

Before expanding to more facilities or returning to information sharing, I would review the changes in forecast level and the facilities with poor interval coverage. A later experiment could separate resident history from other staffing history to see which contributes useful information. Any new choices would need validation and a separate evaluation period; I would not use these Q4 cases to retune the current results.

## 11. Additional method details and full interval results

The main results above use the following candidate settings. Each facility's validation results determined which setting was retained.

<details>
<summary>Full model grid and interval results</summary>

| Approach | Three settings tried for each input recipe |
| --- | --- |
| ARX | Ridge alpha 0.1, 10 or 100 |
| SARIMAX | Regression errors: (0,0,0); (0,0,1); or (0,0,1) with seasonal (1,0,0,7); constant, stationary/invertible error parameters |
| RF | 120 trees: depth3/leaf4; depth6/leaf4; or unlimited depth/leaf8 with max_features0.7 |
| MLP | ReLU16/alpha0.01; tanh16/alpha0.1; ReLU32-16/alpha1.0; learning rate0.001 |

MLP training uses batches of 32 without shuffling, with at most 120 epochs. Validation is checked every 5 epochs. Training stops after four checks without an improvement of 0.0001. The selected training duration is then used for the Jan-Sep refit. This is a limited search over small networks, without dropout.

For interval calibration, the radius is the ceil((n+1) x level) order statistic of the absolute errors, with n = 29. This gives ranks 24, 27 and 29 for 80%, 90% and 95%. The interval is the point forecast plus or minus this radius, with its lower bound clipped at zero. Point-model parameters remain fixed during calibration and assessment.

The table below combines all facilities and H1-H3. Each row has 2,565 forecasts: 15 facilities x 3 horizons x 57 days. Coverage is shown as a fraction, so 0.924 means 92.4%.

{table(intervals.loc[intervals.information_set.eq('Expanded')].rename(columns={'family':'Approach','information_set':'Inputs','n':'Forecasts','level':'Nominal level','coverage':'Coverage','mean_width':'Mean width','mis':'MIS'}),digits=3)}

</details>
'''
    css=renderer.CSS+'''
table{white-space:normal;table-layout:auto}th,td{text-align:left;vertical-align:top;overflow-wrap:anywhere;padding:7px 8px}
@media print{body{font-size:9.5pt;line-height:1.3}h1{font-size:23pt}h2{font-size:17pt}h3{font-size:13pt}table{font-size:8pt;break-inside:avoid}th,td{padding:4px}thead{display:table-header-group}tr{break-inside:avoid}figure{break-inside:avoid;break-after:avoid;margin:14px 0 4px}h1,h2,h3{break-after:avoid}h3[id^="example-"],h2[id^="5-"],h2[id^="8-"],h2[id^="9-"],h2[id^="11-"]{break-before:page}h3[id^="example-4-"]{break-before:auto}img{max-height:7.3in;object-fit:contain}img[alt^="Example"]{max-height:5.1in;margin:auto}img[alt^="Example 4:"]{max-height:4.4in}.caption{font-size:8.5pt;margin-bottom:12px}.equation{font-size:12pt}summary{break-after:avoid}}
'''
    css+='\n@media print{p{break-inside:avoid}}\n'
    def document(text,title):
        return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style></head><body>'+renderer.markdown_to_html(without_file_links(text))+renderer.VIEWER+'</body></html>'
    main=without_file_links(main)
    (reports/'week11_main_report.md').write_text(main)
    (reports/'week11_main_report.html').write_text(document(main,'Week 11 main report'))
    appendix='# Week 11 facility appendix\n\nThis appendix covers all 15 facilities in the Week 11 experiment. Use the facility list to move between sections within this document. Figures are embedded, and there are no links to other project files.\n\n## Choose a facility\n\n'
    for size in ['small','medium','large']:
        appendix+=f'- **{size.capitalize()}:** '+', '.join(f'[{fid}](#facility-{fid})' for fid in cohort.loc[cohort.size_group.eq(size),'provider_id'])+'\n'
    for facility in cohort.itertuples():
        fid=facility.provider_id
        appendix+=f'\n\n## Facility {fid}\n\n**{facility.facility_name} ({facility.size_group})**\n\n[Back to facility list](#choose-a-facility).\n\n'
        appendix+='### Training, validation and Q4 H1 errors\n\n'+case_table(fid,['ARX','SARIMAX','RF','MLP'],['CNA-only','Expanded'])+'\n\nTraining is Jan-Jun in-sample fit (168 days); validation is Jul-Sep from that fit (92 days); Q4 uses the frozen Jan-Sep refit on common Oct 3-Dec 29 targets (88 days). Different fit sizes matter when reading gaps.\n\n'
        fm=facility_metrics.loc[facility_metrics.facility.eq(fid),['family','information_set','horizon','mae','mape','mape_excluded']]
        appendix+='### Q4 point errors\n\nCommon Oct 3-Dec 29 targets; MAPE excludes actual <= 1 only.\n\n'+table(fm,digits=3)+'\n\n'
        own=selected_table.loc[selected_table.facility.eq(fid)]
        appendix+='### Q3-selected inputs and settings\n\n'+table(own[['family','information_set','p','recipe','input_count','effective_rank','validation_mae','epochs','setting']],digits=3)+'\n\n'
        appendix+='<details>\n<summary>Exact selected feature names</summary>\n\n'
        for row in own.itertuples(): appendix+=f'**{row.family}, {row.information_set}:** {row.features}.\n\n'
        appendix+='</details>\n\n'
        for group in ['statistical','nonlinear']:
            appendix+=fig(f'appendix/{fid}_{group}.png',f'{fid}: {group} approaches','Dashed = CNA-only; solid = expanded candidate pool. Top is in-sample training, middle is tuning-period validation, bottom is Q4 from the frozen Jan-Sep refit. All periods share a scale.')+'\n'
        appendix+='[Choose another facility](#choose-a-facility).\n\n'
    appendix+='## All 90 candidate definitions\n\n'+table(FEATURES,digits=0)+'\n\n'
    appendix+='## H2 and H3 information gains\n\n'+fig('02_h2_information_gain.png','H2 information gain','Positive values mean lower error with the expanded search. Colors use this horizon\'s own symmetric range; compare printed values across horizons.')+'\n'+fig('02_h3_information_gain.png','H3 information gain','The configurations were selected on H1 validation, not separately on H3.')
    interval_h=pd.read_csv(results/'metrics/interval_horizon.csv')
    appendix+='\n\n## Interval results by horizon\n\n'+table(interval_h,digits=3)+'\n\n'
    appendix=without_file_links(appendix)
    (reports/'week11_appendix.md').write_text(appendix)
    (reports/'week11_appendix.html').write_text(document(appendix,'Week 11 facility appendix'))
    technical=f'''# Week 11 technical report

## Status and provenance

This is a new retrospective experiment, not a rewrite of the Week 10/10.5 forecasts. The protocol was saved at {protocol['created_utc']}. All point choices and 120 refits were locked at {frozen['frozen_utc']}, before the new Q4 predictions. The original git commit was `{protocol['git_commit']}`; dirty-tree status was `{protocol['git_dirty']}`. Exact method, data, cohort and model hashes are saved. There are no peers: all models are single-facility.

An early development-only pass was stopped to canonicalize feature order. It never evaluated Q4. All delivered selections were rerun with sorted feature indices. Identical candidate feature sets and settings therefore use identical ordering and seeds across the two input regimes.

The first Q4 attempt stopped before writing results: statsmodels 0.14.5 treats every nonzero exogenous column in a one-row update as constant when a constant trend is present. The repair disables only repeated specification validation on `extend`. All 120 fitted-model hashes, chosen features, settings, epochs and seeds stayed unchanged. `compatibility_repair.json` retains the original protocol/freeze and links them to the repaired code hashes. No Q4 performance result was used for tuning, and no completed failed-attempt result file is represented as a valid run.

## Shared opportunity, different fitted approaches

All four families start with the same 90-name dictionary, identical raw source availability, 14-day warm-up and p candidates. Training-only ranking differs by family. Subset size, lag block and model settings are selected by Q3 H1 MAE. The expanded set includes the CNA-only candidates. This gives all families access to the sources, not identical final representations or selected inputs.

ARX is Ridge regression on explicit autoregressive lags plus chosen extras. SARIMAX is regression on the same type of shared vector with an MA(0/1), optionally seasonal-AR(1) error process. Native orders are (0,0,0), (0,0,1), and (0,0,1)x(1,0,0,7). This separates explicit CNA autoregression from error dynamics rather than duplicating the same AR lags inside the native order. It is a limited candidate grid, not an exhaustive SARIMAX search.

SARIMAX standardizes inputs and projects onto the training-design nonzero singular-vector span, threshold 1e-10 times max(first singular value,1). This removes exact/near-machine-precision dependencies without choosing new source variables. Final refit updates scaling and rank encoding on Jan-Sep but keeps the chosen raw feature list fixed. All families scale the outcome using their fitting sample. Input medians and scalers are fit only on that sample.

There were {len(candidates)} candidate entries and {failed} rejections. Cache reuse means entry counts are not counts of distinct fitted objects. Nonconverged SARIMAX candidates are rejected. Final selected SARIMAX refits must converge within 500 iterations; there is no silent substitute model. Screening-forest importance can favor variable/correlated inputs, and mutual-information screening can be noisy with 168 training days. These are selection heuristics, not inferential feature importance.

The original main report examples were chosen after evaluation: the largest H1 improvement, largest H1 deterioration, and largest RF improvement. The diagnostics revision adds the requested expanded ARX-MLP comparisons for 105250 and 105631. The interval-band example is the lowest observed H1 90% coverage among expanded RF/MLP facility results. These are descriptive illustrations and never feed back into selection or fitting. All 15 facilities remain available in the appendix.

## Reporting-only diagnostics revision

No models were loaded, refit or retuned to add these diagnostics. `h1_period_metrics.csv` recomputes 360 facility/approach/input/period cells from saved daily predictions. Training uses 168 Jan-Jun fitted targets per cell, validation uses 92 Q3 one-step targets from the Jan-Jun fit, and Q4 uses the 88 common targets from the Jan-Sep refit. Three absolute-MAE heatmaps share one color range and ordering. Case tables and prediction-minus-actual biases come from these same rows. The candidate pool has 90 features, but only {len(external_selections)} of 60 expanded selections use a non-CNA source.

The original full model audit remains in `audit/validation_checks.json`; its hashes describe that earlier completed delivery, not the revised report files. A separate `audit/report_diagnostics_checks.json` checks the new diagnostics, unchanged scientific artifacts and current report figures. The main report has been edited for clearer wording. All generated Week 11 documents omit cross-file hyperlinks, so they do not depend on the reader's folder paths. Main and appendix HTML files embed their figures. Same-document appendix navigation and public method-reference URLs remain available. No external upload is performed by the build scripts.

## Forecast dates and unknown covariates

Origins run Sep 30-Dec 28, providing 90 complete three-day paths. Horizon-specific targets differ at the edges; primary metrics restrict every horizon to Oct 3-Dec 29, giving 88 common days. All-origin metrics are saved separately. Native SARIMAX advances one step at a time because later exogenous feature rows depend on earlier CNA predictions. A path extends with the predicted CNA and copied origin values for the other histories. Between origins, only observed data update the filtered state. Parameters do not refit in Q4.

MAPE is 100 times mean absolute percentage error only where actual > 1. Excluded counts are reported. MAE includes zero actuals. This cutoff was fixed before Q4 and is a numerical guard, not a staffing threshold.

## Interval assessment

Point models are fixed on Jan-Sep. Calibration uses Oct 3-31 target residuals, n=29 for each facility/model/horizon. At nominal levels 0.8, 0.9, 0.95, the finite-sample ranks are 24, 27 and 29. Quantiles are never silently clamped if n is insufficient. Assessment targets Nov 3-Dec 29 have origins no earlier than Oct 31, so all calibration targets are known at every assessed origin. Lower bounds are clipped to zero, upper bounds are point+q.

MIS = mean of width + (2/alpha)(lower-actual) when below lower + (2/alpha)(actual-upper) when above upper. Coverage, width and MIS are saved per facility, horizon and overall for all three levels. There is no marginal/conditional coverage guarantee asserted for these dependent series. [Oliveira et al., split conformal with non-exchangeable data](https://jmlr.org/papers/v25/23-1553.html) explains why dependence requires care; standard exchangeability-based conclusions cannot simply be assumed here.

## Implementation references

[statsmodels state-space extend](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAXResults.extend.html) describes filtering new observations without parameter refitting. Prefix-invariance checks verify batch Q3 filtering gives the same early predictions as a shorter prefix. [Scikit-learn mutual information](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) supports the MLP screening heuristic. [Scikit-learn forest-importance example](https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_importances.html) notes the limitations of impurity-based rankings. These references explain methods, not the empirical outcomes of this repository.

## Limits and next work

The control and expanded pipelines have different search sizes; paired gains include changes in selected settings as well as inputs. No separate resident-only/staffing-only ablation or causal interpretation is claimed. No Bayesian neural network, dropout, Monte Carlo or bootstrap uncertainty method is newly implemented. The finite calibration window and potential drift limit the interval results. No larger cohort, sharing experiment, real-time system or untouched confirmation is claimed.
'''
    (reports/'week11_technical_report.md').write_text(without_file_links(technical))
    walkthrough='''# Week 11 code walkthrough

## The order of work

The four run commands are `prepare`, `select`, `evaluate` and `intervals`. They must be used in that order. Reports read saved outputs only. Existing Weeks 10 and 10.5 are never edited.

## week11_features.py

`SOURCES` lists nine histories and exact CSV fields. `dictionary()` writes 90 feature definitions with units, formulas, windows, purpose and latest allowed input date. `vector(history)` sees only the supplied past prefix. `matrix(values)` builds training/validation rows with the target one day after the last input. `load_quarters()` loads only the requested quarters. Selection requests Q1-Q3; only evaluation requests Q4. `facility_array()` checks dates/targets, audits missing and zero values, and forward-fills from the past only. `source_hashes()` protects the older weeks.

## week11_models.py

`Prep` holds selected columns, fit-only medians, scaling and optional SARIMAX rank encoding. `rank_features()` uses training labels only: Spearman for ARX/SARIMAX, a small screening forest for RF, and mutual information for MLP. `recipes()` gives every family the same lag/subset-size options and canonical column order. `fit()` learns one candidate, with Q3 used only for MLP stopping checks. Chosen epoch counts are replayed in the final fit.

`Forecaster.validation()` uses one-step predictions from past filtered states, not smoothed or current-target-fitted estimates. `path()` receives only past observations. It writes predicted CNA into later rows and persists the last observed non-CNA values. `observe()` updates SARIMAX state with the next actual only after a complete forecast path. These operations do not refit model parameters. A library-specific one-row specification check is disabled during state updates; the already-fitted model structure and parameters stay unchanged.

## run_week11.py

`prepare()` writes protocol/config/data/source hashes, reuses the 15-facility cohort and audits Q1-Q3 sources. Q4 is only hashed, not loaded. `select_facility()` fits candidate models on Jan-Jun, evaluates Q3 H1, saves every score/failure, selects both input regimes and refits the chosen models on Jan-Sep. `select()` saves all 120 fitted models and a lock file. Changing method code or data invalidates the lock.

`evaluate()` checks those locks before loading Q4. It saves 44,550 forecasts, including three simple baselines. Model parameters stay fixed while daily observed histories update. `build_metrics()` saves all-origin and common-date MAE, RMSE and guarded MAPE. `intervals()` uses October residuals and later common November-December targets. It cannot overwrite a saved interval run silently.

## Figures, reports and checks

`week11_plots.py` builds the main comparisons, facility information-gain maps, interval plots and 30 appendix plots, then calls `week11_report_diagnostics.py`. That module reads saved predictions only to create the three absolute H1 MAE maps, period error table, expanded ARX-MLP plots and one measured 90% interval band. It never loads fitted models. `build_week11_reports.py` creates matching Markdown/HTML, case error tables, a navigable facility appendix, technical notes and this walkthrough. It strips cross-file hyperlinks from the generated documents and embeds figures in HTML. The appendix navigation stays within the appendix. `export_week11_pdf.cjs` prints the main HTML with supporting sections open; its link check provides another safeguard against cross-file actions. `validate_week11.py` is the full modelling audit. `validate_week11_reports.py` checks the reporting-only revision, including link-free main HTML/PDF and embedded figures. No reporting function retunes models.

## Reading a negative result

An expanded pipeline can be worse on Q4 even though its validation score was no worse, because the larger candidate search and a changed period can affect generalization. A source selected by the model does not prove it is useful by itself or causal. An interval is not called calibrated just because it was computed; measured coverage must be compared with its nominal level.
'''
    (reports/'week11_code_walkthrough.md').write_text(without_file_links(walkthrough))
    (reports/'README.md').write_text('''# Week 11

Start with the main report, available as HTML and PDF with the same text and figures. It explains the question, experiment, results and five facility cases. Both can be read without opening other project files.

The diagnostics update adds matched-scale training/validation/Q4 H1 error maps, period error tables and lessons for five cases, direct ARX-MLP comparisons, and a 90% interval band. It reads saved predictions only; all models, forecasts and interval calculations stay fixed. Ninety is the candidate count; only 24/60 expanded selections use non-CNA histories.

The documents have no cross-file hyperlinks. This avoids broken links when the files are uploaded separately to Box. HTML figures are embedded, not loaded from a separate folder. The appendix facility links only move within that same appendix. Uploads are left to the researcher; the build scripts do not publish files.

Supporting files are listed separately: the facility appendix has all 15 facilities, selected inputs/settings and candidate definitions; the technical report records methods and audits; the code walkthrough explains the modules. These names are plain references, not links to local files.

Point models were selected using Q3 and refit on Jan-Sep before new Q4 evaluation. Intervals use October calibration and later November-December assessment. Q4 remains retrospective. Earlier weeks are unchanged.
''')
    (reports/'00_READ_ME_FIRST.md').write_text('''# Start here

Read the Week 11 main report first, as PDF or HTML. It begins with the question and main results, then covers model inputs, forecasting, facility cases and prediction intervals.

The main report and appendix have their figures embedded. No document links to other project files, so they can be uploaded separately. The appendix's facility list navigates within that document only. Technical notes and the code walkthrough are separate supporting documents.

The diagnostics leave the experiment unchanged. The three H1 error maps compare training, validation and Q4. Five cases explain specific gains, losses and ranking changes. The shaded interval plot shows why overall coverage can hide poor coverage at an individual facility.

Week 11 does not expand the cohort or return to sharing yet. It first asks what the existing facilities tell us when every approach can use the same candidate histories.
''')
    (results/'README.md').write_text('''# Week 11 results

Read the main report under `week 11/documents` first.

`audit/`: protocol, point-model lock, hashes and validation checks. `selection/`: every candidate score/failure, training-only rankings and final choices. `models/`: 120 fitted final models (load only trusted artifacts with the pinned runtime). `diagnostics/`: data audit, feature dictionary, development predictions and calibration quantiles. `predictions/`: new Q4 point forecasts and later assessed intervals. `metrics/`: MAE/MAPE, paired gains, coverage, width and MIS. `figures/`: main plots and a 30-plot facility appendix.

No old-week output is replaced. Point and interval evaluation dates differ and are labeled explicitly.

Reporting-only additions: `diagnostics/h1_period_metrics.csv` has 360 absolute H1 error cells from saved daily predictions; `report_diagnostics.json` records plotting choices and the measured band example. Figures 05-07 add the three period heatmaps, expanded ARX-MLP comparisons and a 90% band. `audit/report_diagnostics_checks.json` is the current reporting audit; `audit/validation_checks.json` retains the original full model audit and its historical hashes. Existing model artifacts, point predictions, intervals and original numerical metrics are unchanged.
''')
    print('Built Week 11 main HTML/Markdown, standalone appendix and supporting reports.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[2]); p.add_argument('--output-root',type=Path)
    a=p.parse_args(); build(a.source_root,a.output_root or a.source_root)
