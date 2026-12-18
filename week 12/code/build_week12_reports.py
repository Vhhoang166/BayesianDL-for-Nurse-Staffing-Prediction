#!/usr/bin/env python3
"""Equation-led, standalone reports from saved Week 12 outputs. No model fitting."""
import os,sys
sys.dont_write_bytecode=True
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/week12-matplotlib')
from pathlib import Path
import base64,hashlib,html,importlib.util,io,json,re
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import mathtext,rcParams
from matplotlib.font_manager import FontProperties
rcParams['mathtext.fontset']='stix'
from week12_core import TARGET_NAMES

def build(source,output):
    out=output/'week 12/visualizations';reports=output/'week 12/documents';reports.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('legacy_report_renderer',source/'week 10/code/build_week10_reports.py')
    renderer=importlib.util.module_from_spec(spec);spec.loader.exec_module(renderer);renderer.REPORTS=reports
    table=renderer.markdown_table
    cohort=pd.read_csv(out/'diagnostics/cohort.csv',dtype={'provider_id':str})
    membership=pd.read_csv(out/'clustering/target_membership.csv',dtype={'target':str})
    peers=pd.read_csv(out/'clustering/eligible_peer_memberships.csv',dtype={'target':str,'peer':str})
    selected=json.loads((out/'selection/selected.json').read_text());lookup={r['target']:r for r in selected}
    examples=json.loads((out/'diagnostics/report_examples.json').read_text())
    point=pd.read_csv(out/'metrics/point_horizon.csv');counts=pd.read_csv(out/'metrics/benefit_counts.csv')
    gains=pd.read_csv(out/'metrics/paired_gains.csv',dtype={'target':str});pm=pd.read_csv(out/'metrics/period_h1.csv',dtype={'target':str})
    iv=pd.read_csv(out/'metrics/interval_overall.csv');ivf=pd.read_csv(out/'metrics/interval_facility.csv',dtype={'target':str})
    meta=json.loads((out/'audit/prepare_complete.json').read_text());protocol=json.loads((out/'audit/protocol.json').read_text())
    freeze=json.loads((out/'audit/point_setup_frozen.json').read_text());cfg=protocol['config']
    def val(method,h,column='mae'):return float(point.loc[point.method.eq(method)&point.horizon.eq(h),column].iloc[0])
    def eq(tex):return '$$'+tex+'$$\n'
    def fig(name,caption):return f'![{caption}](../visualizations/figures/{name})\n\n*{caption}*\n'
    def period_table(fid):
        t=pm.loc[pm.target.eq(fid)&pm.method.isin(['Local','Sharing'])].pivot(index='method',columns='period',values='mae').reindex(index=['Local','Sharing'],columns=['Training','Validation','Q4']).reset_index()
        t.columns=['ARX version','Training H1 MAE','Q3 H1 MAE','Q4 H1 MAE'];return table(t,digits=3)
    summary=[]
    for h in [1,2,3]:
        c=counts.loc[counts.horizon.eq(h)].iloc[0]
        summary.append(dict(Horizon=f'H{h}',Local_MAE=val('Local',h),Sharing_MAE=val('Sharing',h),Gain=val('Local',h)-val('Sharing',h),Targets_better=int(c.better),Targets_worse=int(c.worse)))
    summary=pd.DataFrame(summary).rename(columns={'Local_MAE':'Local MAE','Sharing_MAE':'Sharing MAE','Targets_better':'Targets better','Targets_worse':'Targets worse'})
    peer_ids=set(p for r in selected for p in r['peer_ids']);extra=peer_ids-set(cohort.provider_id)
    n_gate=sum(r['validation_gate_uses_sharing'] for r in selected)
    gate=pd.read_csv(out/'metrics/gate_decision_table.csv')
    concrete=lookup['106055'];concrete_gain=gains.loc[gains.target.eq('106055')&gains.horizon.eq(1)].iloc[0]
    main=f'''# Do same-cluster peer histories improve CNA forecasts?

## 1. What I tested and what I found

This week, I added CNA histories from similar facilities to the existing local ARX model. The question is whether those histories improve forecasts for the same 15 target facilities. The peers are extra data sources, not extra evaluation targets.

The result is mixed. Sharing lowers next-day MAE at {int(counts.iloc[0].better)} of 15 targets, but the average error rises slightly: {val('Local',1):.3f} to {val('Sharing',1):.3f} CNA minutes per resident-day. The average loss is larger at H3. This first test does not show a consistent benefit from adding one or two same-cluster peers.

{table(summary,digits=3)}

{eq(r'\Delta_{i,h}=\mathrm{MAE}_{i,h}^{Local}-\mathrm{MAE}_{i,h}^{Sharing}')}

Positive gain means lower error with sharing.

{fig('01_horizon_comparison.png','All methods predict the same Oct 3-Dec 29 target dates. Local and Sharing are the main comparison. The dashed validation gate uses Sharing only where it had lower Q3 H1 error.')}

The largest H1 gain is at {examples['point_cases'][0]['target']}; the largest loss is at {examples['point_cases'][1]['target']}. These are examples of differences between the two ARX versions, not winners from a comparison of model families.

## 2. What information is being added?

The earlier expanded model used other histories from the target itself. Here the new inputs come from other facilities.

| Version | Inputs available |
| --- | --- |
| Earlier CNA-only model | Target CNA history; 18 candidates before selection |
| Earlier expanded model | Target CNA, residents and other staffing histories; 90 candidates before selection |
| This Local model | The previously selected CNA-only ARX inputs and Ridge setting |
| This Sharing model | Exactly those target inputs and the same Ridge setting, plus selected peers' CNA histories |

{eq(r'y_{i,t}=\frac{60\,H^{CNA}_{i,t}}{R_{i,t}}')}

Here i is the target, t is the day, H is reported CNA hours and R is resident count. Each model still learns to predict the target only. Peer observations are inputs, not additional training labels. This is information sharing through extra predictors, not federated learning.

### A model you can read input by input: target 106055

| Version | Exact inputs | Number of inputs | Ridge penalty |
| --- | --- | --- | --- |
| Local | The target's 14 most recent CNA observations | 14 | {concrete['alpha']:g} |
| Sharing | Those same 14 observations, plus the most recent CNA observation from peer {concrete['peer_ids'][0]} | {concrete['feature_count']} | {concrete['alpha']:g} |

{eq(r'X^{Local}_{106055,t}=[y_{106055,t},\ldots,y_{106055,t-13}],\quad X^{Sharing}_{106055,t}=[X^{Local}_{106055,t},y_{105237,t}]')}

Here the change is just one extra input from another facility. Q4 H1 MAE falls from {concrete_gain['Local']:.3f} to {concrete_gain['Sharing']:.3f}, a {concrete_gain['gain_percent']:.2f}% improvement. This is the largest observed H1 gain, shown to make the inputs concrete, not because the models were tuned to this Q4 result. Both versions still predict 106055 only.

## 3. Which facilities can share information?

I kept the earlier similarity idea, but rebuilt the groups. The old matrix used July-September 2024; its facility screening also checked Q4 availability, and its final count of 20 clusters was chosen using Q4 scores. Reusing that partition would carry Q4 information into the choice of sharing sources. The new partition uses January-June data and the earlier fixed default of 25 clusters, not a count chosen from Q4 results. New cluster IDs are labels for these new groups; they do not correspond directly to old IDs.

{eq(r'D_{ij}=0.25\,N(d^{DTW}_{ij})+0.10\,N(1-\rho_{ij})+0.65\,N(|\bar y_i-\bar y_j|)')}

The distance gives 65% weight to average CNA level, 25% to DTW and 10% to correlation. DTW compares the shape of daily histories with a 14-day alignment window; correlation measures how the series move together. Each component is rescaled before combining it. Complete-linkage clustering gives each facility a label C.

Two facilities can therefore share a cluster partly because their staffing levels are similar. That does not mean one history will add useful forecasting information to the other. This may help explain the mixed results, but this test does not establish the cause.

{eq(r'\mathcal{P}^{(k)}_i=\mathrm{nearest}\ k\ \{j:\ C_j=C_i,\ j\ne i,\ j\ \mathrm{eligible}\},\qquad k\in\{1,2\}')}

There are {meta['cluster_facilities']} facilities in the training-based clustering universe. Peer eligibility additionally requires complete, valid January-September histories, with at most 1% zero-CNA days. No Q4 observation is used to admit or reject a peer. The selected models use {len(peer_ids)} distinct peers, of which {len(extra)} are outside the 15 targets.

**Size group is not cluster membership.** The 15 targets occupy {membership.cluster.nunique()} clusters. For example, small target 106055 and medium target 105937 both belong to cluster 23. The size groups use later Q2 2025 bed records, not verified 2024 capacity, and are not model inputs.

'''
    membership_display=membership[['target','size_group','cluster','eligible_peers']].copy()
    membership_display['Used peers']=['; '.join(lookup[fid]['peer_ids']) for fid in membership_display.target]
    membership_display.columns=['Target','Size group','Cluster','Eligible peers','Used peers']
    peer_example=examples['peer_example_target'];r=lookup[peer_example]
    example_peers=peers.loc[peers.target.eq(peer_example)&peers.peer.isin(r['peer_ids']),['peer','peer_name','cluster','distance']].rename(columns={'peer':'Peer','peer_name':'Facility name','cluster':'Cluster','distance':'Training distance'})
    main+=f'''## 4. The local and sharing models

The target has 18 CNA candidates: 14 daily lags and four summaries. Each target keeps the subset selected in the previous analysis.

{eq(r'x_{i,t}=\left[y_{i,t},\ldots,y_{i,t-13},\bar y^{(7)}_{i,t},\bar y^{(14)}_{i,t},s^{(7)}_{i,t},r^{(7)}_{i,t}\right]_{S_i}')}

The summaries are the recent mean, standard deviation and range. S is the fixed selected target subset. For each of the nearest one or two eligible peers, validation chooses one of two input recipes:

{eq(r'v^{(1)}_{j,t}=[y_{j,t}],\qquad v^{(2)}_{j,t}=[y_{j,t},\bar y^{(7)}_{j,t}]')}

{eq(r'X^{Local}_{i,t}=x_{i,t},\qquad X^{Sharing}_{i,t}=[x_{i,t},v_{j_1,t},\ldots,v_{j_k,t}]')}

Both versions use Ridge regression. Inputs and the target are standardized using the fitting sample only. The fitted prediction is returned to its original units and cannot fall below zero:

{eq(r'\hat y_{i,t+1}=\max\{0,\mu_{y,i}+\sigma_{y,i}(\hat b+\hat\beta^T X^*_{i,t})\}')}

The target subset S and Ridge penalty lambda are identical in each local-sharing pair. Coefficients and fitting-period scaling are learned separately because the input vectors differ. Validation selects only the peer count and recipe from up to four choices. This is a controlled extension of the existing ARX baseline, not a new search over model families.

## 5. Dates, selection and the multi-day path

| Stage | Dates | What happens |
| --- | --- | --- |
| Initial fitting | Jan 15-Jun 30, 2024; 168 target days | Fit both versions; preceding 14 days build the first input |
| Validation | Jul 1-Sep 30; 92 target days | Select the sharing recipe by H1 MAE |
| Final refit | Jan 15-Sep 30; 260 target days | Keep inputs/settings fixed and refit |
| Point evaluation | Oct 3-Dec 29; 88 common target days per horizon | Evaluate H1, H2 and H3 on the same dates |
| Interval calibration | Oct 3-31; 29 errors per model/facility/horizon | Set residual quantiles |
| Interval assessment | Nov 3-Dec 29; 57 common target days | Measure coverage, width and MIS |

{eq(r'c_i^*=\mathrm{arg\,min}_{c\in\mathcal{C}_i}\frac{1}{92}\sum_{d\in Q3}|y_{i,d}-\hat y^{Sharing,c}_{i,d}|')}

Q3 means **July-September**, not Q2. October is interval calibration, not model validation. Q4 has already been examined in this project, so this is a retrospective comparison, not untouched confirmation. All peer and model choices were saved before the new Q4 forecasts were generated.

Q3 was used to choose the earlier local settings and the new sharing recipe. Its selected error is therefore not an independent accuracy estimate.

Inside a path, target predictions replace unknown future target values. Unknown peer values stay at their last observed origin value:

{eq(r'\widetilde y_{i,u}=y_{i,u}\ (u\leq t),\quad \widetilde y_{i,t+s}=\hat y_{i,t+s},\quad \widetilde y_{j,t+s}=y_{j,t}\ (j\in\mathcal{P}_i,\ s>0)')}

{eq(r'\hat y_{i,t+h}=f_i\!\left(\widetilde x_{i,t+h-1},\widetilde v_{j_1,t+h-1},\ldots\right),\qquad h=1,2,3')}

Rolling means are updated on these mixed histories. At the next daily origin, actual observations update the histories and a fresh path starts. Model parameters do not refit in Q4. Missing Q4 peer observations, if any, are carried forward causally; peers are not replaced after seeing their Q4 data.

### A secondary validation-only rule

The main Sharing comparison always adds a peer. A separate rule allows no sharing when Q3 prefers Local:

{eq(r'g_i=\mathbf{1}\{\mathrm{MAE}^{Sharing}_{i,Q3}<\mathrm{MAE}^{Local}_{i,Q3}\},\quad \hat y^{Gate}_{i,t+h}=g_i\hat y^{Sharing}_{i,t+h}+(1-g_i)\hat y^{Local}_{i,t+h}')}

The gate chooses sharing at {n_gate} of 15 targets. Its H1 MAE is {val('Validation gate',1):.3f}, compared with {val('Local',1):.3f} for Local. But the small average gain does not mean that the gate usually chose the better option:

{table(gate,digits=0)}

Of the nine targets sent to Sharing, only two improve on Q4 and seven become worse. The gate also keeps Local for four targets where Sharing would have helped. It picks the lower-error Q4 option at 4 of 15 targets: the two successful sharing decisions and two successful local decisions. Gains and losses differ in size, so this count and the small average improvement answer different questions.

The Q3 benefit did not carry over consistently to Q4. That is a limitation of this rule on these periods, not proof that validation is useless. This comparison does not tell us whether the mismatch comes from overfitting, changing patterns or another cause. Its H3 error is still higher than Local. The table is a retrospective diagnostic; none of the gate decisions uses Q4 scores.

## 6. Where sharing helps and where it hurts

{fig('02_target_horizon_gains.png','Sharing helps where the gain is positive and hurts where it is negative. Each row is one target; the three columns show H1, H2 and H3. Values are Local MAE minus Sharing MAE, in CNA minutes per resident-day. Zero means no difference, not perfect forecasting. C is the training-based cluster label.')}

MAE averages absolute errors over the same 88 target days at each horizon, then over the 15 targets. It includes zero observations. MAPE excludes actual values at or below 1 CNA minute per resident-day; no days are excluded by that rule in this run. This cutoff is not a staffing threshold. Full metric formulas and settings are in the appendix.

{fig('03_training_validation_q4.png','Absolute H1 MAE on a common color scale. Training is in-sample Jan-Jun fit; validation is Q3 prediction from that fit; Q4 uses the Jan-Sep refit. The different fitting samples matter when reading period gaps.')}

'''
    for number,case in enumerate(examples['point_cases'],1):
        fid=case['target'];rec=lookup[fid];own=gains.loc[gains.target.eq(fid)].set_index('horizon')
        kind='Largest H1 gain' if number==1 else 'Largest H1 loss'
        if number==1:
            lesson=f"At {fid}, the Q3 gain is modest: {rec['local_validation_mae']:.3f} to {rec['validation_mae']:.3f}. The Q4 H1 gain is larger, {own.loc[1,'gain']:.3f} minutes ({own.loc[1,'gain_percent']:.2f}%). At H3 the gain is {own.loc[3,'gain']:.3f}. This is a useful individual result, but it does not carry the average comparison: several other targets lose accuracy."
        else:
            lesson=f"At {fid}, sharing was already worse in Q3: {rec['validation_mae']:.3f} versus {rec['local_validation_mae']:.3f} for Local. Forced sharing then raises Q4 H1 error by {abs(own.loc[1,'gain']):.3f} minutes ({abs(own.loc[1,'gain_percent']):.2f}%), and H3 error by {abs(own.loc[3,'gain']):.3f}. The validation gate keeps Local here. Same-cluster membership alone was not enough to justify using this peer."
        main+=f'''### Case {number}. {kind}: target {fid}

Selected peers: {', '.join(rec['peer_ids'])}. Recipe: {rec['recipe'].replace('_',' + ')}. These cases were chosen after Q4 because they have the largest and smallest H1 MAE gains. They were not used to tune the models, and ARX was not chosen because it won at these targets.

{period_table(fid)}

{fig(f'appendix/{fid}_periods.png','Top: training fitted values. Middle: Q3 one-step predictions. Bottom: Q4 one-step forecasts. The same vertical scale is used across periods; the Q4 models have been refit on Jan-Sep.')}

{lesson}

'''
    size=pd.read_csv(out/'metrics/gains_by_size_group.csv');size=size.loc[size.horizon.eq(1),['size_group','targets','benefit','mean_gain','minimum_gain','maximum_gain']]
    main+='''### Is the benefit concentrated in a size group or cluster?

'''+table(size.rename(columns={'size_group':'Size group','targets':'Targets','benefit':'H1 better','mean_gain':'Mean H1 gain','minimum_gain':'Minimum gain','maximum_gain':'Maximum gain'}),digits=3)+'''

These are descriptive groups of five targets. The 11 clusters contain only one or two targets each, so cluster-level differences are especially uncertain. The sample does not establish that facility size or cluster membership explains the gains. A selected peer feature also does not identify a causal staffing relationship.

'''
    iv90=iv.loc[iv.level.eq(.9)&iv.method.isin(['Local','Sharing'])].copy();iv90.coverage*=100
    for_model=[]
    for method in ['Local','Sharing']:
        a=ivf.loc[ivf.method.eq(method)&ivf.level.eq(.9)]
        for_model.append(f"{method}: {int((a.coverage<.9).sum())}/45 facility-horizon results below 90%")
    main+=f'''## 7. Prediction intervals: same method, same assessment dates

Intervals use quantiles of absolute October errors. No normal distribution or fitted sigma is used.

{eq(r'[L,U]^m_{i,d,h}=\left[\max\{0,\hat y^m_{i,d\mid d-h}-q^m_{i,h}\},\hat y^m_{i,d\mid d-h}+q^m_{i,h}\right]')}

The 80%, 90% and 95% intervals use ranks 24, 27 and 29. Assessment begins on November 3 so that all calibration actuals are known even at the H3 origin. It runs for 57 matched target days per horizon.

Coverage is the fraction of actual values inside the band; width is the average distance between its bounds. MIS adds a penalty when the actual value falls outside. Lower MIS is better; it is not coverage divided by width. Comparisons below use the same 90% level.

{table(iv90[['method','coverage','mean_width','mis']].rename(columns={'method':'Method','coverage':'90% coverage (%)','mean_width':'Mean width','mis':'MIS'}),digits=3)}

{fig('05_interval_comparison.png','Ninety-percent intervals, Nov 3-Dec 29. Coverage, width and MIS are calculated from the same assessment dates; the dashed line marks the intended 90% coverage.')}

Pooled coverage is similar, but Sharing has wider intervals and higher MIS here. The facility-level check is less reassuring: {'; '.join(for_model)}. Those local coverage values are not replaced by the pooled average.

### H1 intervals for all 15 targets

{fig('08_interval_targets_h1_readable.png','Each row is one of the 15 targets at H1. Local and Sharing use the same 57 assessment dates and 90% nominal level. The dashed coverage line marks 90%; narrower bands are not automatically better if they miss more actual values. H2 and H3 views are in the appendix.')}

{fig('06_local_sharing_prediction_bands.png','Local and Sharing bands for the largest H1-loss case, selected for the point comparison rather than interval performance. Both panels show H1 on the same dates and scale.')}

Residuals can reflect noise, bias, changing patterns and estimation error. This method does not model parameter uncertainty separately. With only 29 calibration days and dependent daily errors, nominal coverage is not guaranteed. Bayesian models remain a later direction, not part of this comparison.

## 8. What this test tells us

Keeping the target inputs and Ridge penalty fixed makes the comparison easier to interpret: the added information is peer CNA history. Even with similar facilities, that information does not consistently improve the forecasts. Q3 also does not reliably identify the targets that benefit on Q4. Local ARX remains a strong baseline for these 15 targets.

The next discussion should focus on whether a different sharing design is justified, rather than expanding the target cohort immediately. This run tests only one or two nearest same-cluster peers as extra ARX inputs. It does not settle whether pooling training examples, other model families or other peer rules would work better. Any later choice needs a new validation plan; these Q4 cases should not be used to tune the current results.

This is a retrospective study assuming daily staffing histories are available at each forecast origin. Operational use would require timely access to those records. No real-time system, larger target cohort or untouched confirmation result is claimed.
'''
    # The report uses rendered vector equations, with LaTeX retained in Markdown.
    equation_count=0
    def formula_svg(tex):
        nonlocal equation_count
        equation_count+=1;buffer=io.BytesIO()
        mathtext.math_to_image('$'+tex+'$',buffer,format='svg',dpi=160,color='#173f5f',prop=FontProperties(size=15))
        encoded=base64.b64encode(buffer.getvalue()).decode()
        return f'<div class="equation"><img src="data:image/svg+xml;base64,{encoded}" alt="{html.escape(tex,quote=True)}"></div>'
    def render(md):
        pieces=[];buffer=[]
        for line in md.splitlines():
            if line.startswith('$$') and line.endswith('$$'):
                if buffer:pieces.append(renderer.markdown_to_html('\n'.join(buffer)));buffer=[]
                pieces.append(formula_svg(line[2:-2]))
            else:buffer.append(line)
        if buffer:pieces.append(renderer.markdown_to_html('\n'.join(buffer)))
        rendered='\n'.join(pieces)
        # Keep the meaningful caption with its image in both HTML and PDF.
        rendered=re.sub(r'(<figure>.*?</figure>)\s*<p\b[^>]*><em>(.*?)</em></p>',r'<div class="figure-block">\1<p class="figure-caption"><em>\2</em></p></div>',rendered,flags=re.S)
        rendered=re.sub(r"(<h3 id='case-[^']*'>.*?)(?=<h[23]\b|$)",r'<section class="case-study">\1</section>',rendered,flags=re.S)
        rendered=re.sub(r"(<h3 id='h1-intervals-for-all-15-targets'>.*?</h3>\s*<div class=\"figure-block\">.*?</p></div>)",r'<section class="interval-targets-page">\1</section>',rendered,flags=re.S)
        return rendered
    css=renderer.CSS+'''
table{white-space:normal}td,th{text-align:left;overflow-wrap:anywhere;vertical-align:top}p{margin:12px 0}
.equation{background:#f3f7fa;border-left:3px solid #90b6bf;padding:14px 12px;overflow:hidden;break-inside:avoid}
.equation img{width:auto;max-width:100%;height:auto;max-height:95px;margin:auto}
@media print{body{font-size:9.5pt;line-height:1.35}h1{font-size:23pt}h2{font-size:17pt;margin-top:16px}h3{font-size:13pt}p{orphans:3;widows:3;margin:9px 0}table{font-size:8pt;break-inside:avoid}th,td{padding:4px 5px}figure{break-inside:avoid;break-after:auto;margin:8px 0 3px}.figure-block{break-inside:avoid}.figure-caption{font-size:8pt;line-height:1.2;margin:4px 0 8px}h1,h2,h3{break-after:avoid}img{max-height:6in;object-fit:contain}img[alt^="Top:"]{max-height:4.3in;margin:auto}.equation{margin:8px 0;padding:8px}.equation img{max-height:.65in}figcaption{display:none}}
@media print{
h2[id="2-what-information-is-being-added"],h2[id="6-where-sharing-helps-and-where-it-hurts"]{break-before:page}
.case-study{break-before:page;break-inside:avoid}.case-study h3{margin-top:0}
.interval-targets-page{break-before:page;break-inside:avoid}.interval-targets-page h3{margin-top:0}
.interval-targets-page img{max-height:7.3in;width:100%;height:auto}
}
'''
    def document(md,title):return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+css+'</style></head><body>'+render(md)+renderer.VIEWER+'</body></html>'
    (reports/'week12_main_report.md').write_text(main)
    main_html=document(main,'Peer-informed CNA forecasting: progress report')
    (reports/'week12_main_report.html').write_text(main_html)
    appendix='# Target-level details\n\nAll results below use the same 15 targets. Navigation stays within this document.\n\n## Targets\n\n'
    appendix+='; '.join(f'[{fid}](#target-{fid})' for fid in cohort.provider_id)+'\n\n'
    appendix+='## Target and peer map\n\n'+table(membership_display,digits=0)+'\n\n'
    appendix+='## All target gains at H1, H2 and H3\n\n'+fig('02_target_horizon_gains.png','Positive cells favor Sharing; negative cells favor Local. Zero is zero gain, not perfect forecasting. Each row is an evaluation target; C is its training-based cluster label.')
    appendix+=f'## A peer-history example chosen on Q3\n\nTarget {peer_example} had the largest Q3 gain. This is a development-selected illustration, not the best Q4 case.\n\n'+table(example_peers,digits=4)+'\n\n'
    appendix+=fig('04_target_and_peers.png','January-June target and peer histories, smoothed over seven days for display. Clustering uses daily observations, not these smoothed curves.')
    appendix+='## Validation gate: all target decisions\n\n'+table(pd.read_csv(out/'diagnostics/gate_target_outcomes.csv',dtype={'target':str}),digits=4)+'\n\n'
    appendix+='## Individual 90% intervals at H2 and H3\n\n'
    for h in [2,3]:appendix+=fig(f'07_interval_targets_h{h}.png',f'All 15 targets at H{h}, using the same 90% level and 57 assessment days. The coverage line marks 90%; width and MIS are in CNA minutes per resident-day.')
    appendix+='## Formulas behind the comparison\n\n'
    formulas=[r'z_{i,t}=\frac{y_{i,t}-\bar y_i}{s_i},\quad N(d_{ij})=\frac{d_{ij}-d_{min}}{d_{max}-d_{min}}',
      r'\bar y^{(w)}_{i,t}=\frac{1}{w}\sum_{a=0}^{w-1}y_{i,t-a},\quad w\in\{7,14\}',
      r's^{(7)}_{i,t}=\sqrt{\frac{1}{7}\sum_{a=0}^{6}(y_{i,t-a}-\bar y^{(7)}_{i,t})^2}',
      r'r^{(7)}_{i,t}=\max_{0\leq a<7}y_{i,t-a}-\min_{0\leq a<7}y_{i,t-a}',
      r'X_d^*=\frac{X_d-\mu_X}{\sigma_X},\quad y_d^*=\frac{y_d-\mu_y}{\sigma_y}',
      r'(\hat b,\hat\beta)=\mathrm{arg\,min}_{b,\beta}\left\{\sum_{d\in\mathcal{F}}(y_d^*-b-\beta^T X_d^*)^2+\lambda_i\Vert\beta\Vert_2^2\right\}',
      r'\mathrm{MAE}^{m}_{i,h}=\frac{1}{88}\sum_{d\in\mathcal{T}}|y_{i,d}-\hat y^m_{i,d\mid d-h}|,\quad \mathrm{MAE}^{m}_{h}=\frac{1}{15}\sum_{i=1}^{15}\mathrm{MAE}^{m}_{i,h}',
      r'\mathrm{MAPE}^{m}_{i,h}=\frac{100}{|\mathcal{T}_i^+|}\sum_{d\in\mathcal{T}_i^+}\frac{|y_{i,d}-\hat y^m_{i,d\mid d-h}|}{y_{i,d}},\quad \mathcal{T}_i^+=\{d:y_{i,d}>1\}',
      r'r^m_{i,h,d}=|y_{i,d}-\hat y^m_{i,d\mid d-h}|,\quad d\in\mathcal{C}=\{\mathrm{Oct\ 3},\ldots,\mathrm{Oct\ 31}\}',
      r'q^m_{i,h}(1-\alpha)=r^m_{i,h,(\lceil30(1-\alpha)\rceil)},\quad q(0.90)=r_{(27)}',
      r'\mathrm{Coverage}=\frac{1}{n}\sum_{d=1}^{n}\mathbf{1}\{L_d\leq y_d\leq U_d\},\quad \mathrm{Width}=\frac{1}{n}\sum_{d=1}^{n}(U_d-L_d)',
      r'\mathrm{IS}_{\alpha,d}=U_d-L_d+\frac{2}{\alpha}(L_d-y_d)\mathbf{1}\{y_d<L_d\}+\frac{2}{\alpha}(y_d-U_d)\mathbf{1}\{y_d>U_d\}',
      r'\mathrm{MIS}_{\alpha}=\frac{1}{n}\sum_{d=1}^{n}\mathrm{IS}_{\alpha,d}']
    appendix+='\n'.join(eq(tex) for tex in formulas)+'\n\nAll distance scaling and model standardization use the declared fitting period only. Metric comparisons use matched target dates; October calibrates intervals, not model settings.\n\n'
    for fid in cohort.provider_id:
        r=lookup[fid];cl=membership.set_index('target').loc[fid]
        appendix+=f'## Target {fid}\n\nSize group: {r["size_group"]}. Training cluster: {cl.cluster}. Eligible peers: {cl.eligible_peers}.\n\n'
        appendix+=f'Target inputs held fixed: {", ".join(r["target_features"])}. Ridge alpha: {r["alpha"]}. Selected peers: {", ".join(r["peer_ids"])}. Peer recipe: {r["recipe"]}. Validation gate uses sharing: {r["validation_gate_uses_sharing"]}.\n\n'
        appendix+=period_table(fid)+'\n\n'+table(gains.loc[gains.target.eq(fid),['horizon','Local','Sharing','Validation gate','gain','gain_percent']],digits=4)+'\n\n'
        appendix+=fig(f'appendix/{fid}_periods.png','Training fit, Q3 validation, Q4 one-step forecasts. Training is in-sample; Q4 uses the final refit.')+'\n\n'
        appendix+='### Interval metrics\n\n'+table(ivf.loc[ivf.target.eq(fid)],digits=3)+'\n\n'
        appendix+='[Back to target list](#targets)\n\n'
    appendix+='## All pooled interval levels\n\n'+table(iv,digits=4)+'\n\n'
    appendix+='## Cluster summaries\n\n'+table(pd.read_csv(out/'metrics/gains_by_cluster.csv'),digits=4)+'\n\n'
    (reports/'week12_appendix.md').write_text(appendix);(reports/'week12_appendix.html').write_text(document(appendix,'Target-level details'))
    technical=f'''# Week 12 technical record

## Scope

15 targets, ARX only, same-cluster peer CNA features. No new target cohort, no pooled peer labels, no MLP/SARIMAX extension, no Bayesian posterior or competition analysis. The competition remains separate and awaits the advisor's instructions/data.

## Protocol and freeze

Protocol UTC: {protocol['created_utc']}. Point freeze UTC: {freeze['frozen_utc']}. Git commit: `{protocol['git_commit']}`. Dirty worktree: `{protocol['git_dirty']}`. Original method hashes, data hashes, selected features/peers, seeds and all 30 model hashes are retained. The later folder move has its own before/after record in `.project-layout/migration.json`; those layout edits do not replace the original freeze. No automatic git commit is made. This is retrospective, not confirmatory. Earlier Week 11 files are protected by a complete hash inventory, including its later editorial copies.

## Why clustering was rebuilt

The old 2024 matrix uses Jul-Sep, with weights 0.25/0.10/0.65 and DTW window14. Its facility universe checked Q4 availability; its selected K20 used Q4 RMSE. Neither choice is reused. The new fixed K25 is the earlier code's default, not a Q4-optimized setting. New clustering uses Jan-Jun complete finite nonnegative CNA histories, positive census implied by valid CNA rates, at most1% zeros, and nonzero training standard deviation. All {meta['cluster_facilities']} qualifying training facilities are clustered. Complete Jan-Sep availability then permits {meta['eligible_peers']} of these as sources. Q4 never determines eligibility or replacement. The original July-September K25 membership is retained for audit only; cluster numbers across different partitions are not stable identities.

DTW uses absolute standardized-point cost and dynamic programming with |a-b|<=14. Correlation distance is clipped to[0,2]. Each distance component is min-max normalized over the upper off-diagonal triangle; a constant component becomes zero. Complete linkage on the weighted distance gives25 clusters. Eligible peers are sorted by(distance,facilityID), excluding the target. Only the first two are candidates.

## Matched local control

Local target columns and Ridge alpha come from the prior CNA-only ARX Q3 selections. StandardScaler and outcome mean/population-standard-deviation are learned on the current fitting fold; no medians are needed because development CNA histories are complete. The new Local training/validation and all 90-origin H1-H3 Q4 forecasts reproduce the existing baseline within1e-8. Each target's alpha and target columns remain fixed when adding peers. Coefficients/scalers are refit, so peer effects are a model-comparison result, not a causal effect. The four sharing candidates are k1/k2 times lag1/lag1+mean7; ties within1e-12 retain the earlier, smaller candidate. The forced-sharing primary method does not silently fall back to Local. The secondary validation gate selects sharing only for lower Q3 H1 MAE.

## Dates and predictions

168 training targets Jan15-Jun30,92 validation targets Jul1-Sep30,260 refit targets Jan15-Sep30. Origins Sep30-Dec28 each yield H1-H3. Primary evaluation restricts every horizon to common targets Oct3-Dec29 (88 days); all 90 complete paths remain saved. During a path, target CNA predictions recurse and unknown peer CNA remains at its last observed origin value; rolling means are recalculated. Between origins, real histories update, parameters stay fixed. Target actuals are never clipped; predictions have a zero lower bound. Any missing Q4 peer rate is causally forward-filled without selecting replacement peers.

## Intervals and limits

Separate absolute-residual quantiles per target/method/horizon from29 Oct3-31 target errors. Ranks24/27/29 for80/90/95%. AssessmentNov3-Dec29,57 days per horizon, has earliest H3 originOct31; no calibration outcome lies after an assessed origin. Bounds[max(0,point-q),point+q]. MIS=width+2/alpha(lower-y)when y<lower+2/alpha(y-upper)when y>upper. These residual intervals mix error sources and do not separately identify parameter uncertainty. Dependent/drifting data and small calibration samples prevent an automatic coverage guarantee.

## Reporting choices

Peer illustration: largest Q3 gain, target{examples['peer_example_target']}. Point cases: largest and smallest Q4 H1 gain, not best model families. Interval-band target: same as the largest H1 loss case, not selected on interval coverage. Cases never change peers/settings. Both models use the same target dates and information timing. Size and cluster subgroup summaries are descriptive; only15 targets and11 represented clusters. All figures are embedded in standalone HTML; main report has no cross-file links. Equations render as embedded vector SVG, with editable LaTeX kept in Markdown. Build/report/validation commands never retune point models.

## Review additions and delivery checks

The original fits, selections, predictions, calibration quantiles and numerical metrics stay unchanged. New diagnostics count the Q3 gate decisions against Q4 H1 outcomes: 2 sharing decisions help, 7 hurt; among the 6 local decisions, sharing would help 4 and hurt 2. The tiny average gate gain is not evidence that it usually picks the better option. The input example for 106055 adds only peer 105237's latest CNA value to 14 target lags, with the same Ridge penalty of 100. New 90% interval figures show every target at H1, H2 and H3. These additions do not identify the cause of generalization differences.

`validation_checks.json` remains the original modelling audit. `review_validation_checks.json` checks the current report and replays the saved science; it does not overwrite the original audit. `delivery_manifest.json` lists current package paths and actual hashes. `verify_week12_delivery.py` checks the unpacked package, the original locks and the explicit migration chain. The delivery includes the migration record, raw CSVs and the earlier outputs needed by Week 12, rather than assuming that the recipient has them. These package dependencies are not new research outcomes. The original archive ZIPs remain separate historical snapshots.
'''
    (reports/'week12_technical_report.md').write_text(technical)
    walkthrough='''# Week 12 code walkthrough

`week12_core.py`: CNA-only and peer input vectors, fold-only standardization, Ridge fits, recursive forecast paths, distance normalization/DTW, point metrics. `forecast` accepts observed prefixes only. It appends own predictions to target history and last observed peer values to peer history.

`run_week12.py prepare`: fixes protocol before the run, hashes Q4 without loading it, reads Q1-Q3, rebuilds Jan-Jun clusters and audits target/peer membership. `select`: reproduces the previous Local ARX, compares four sharing recipes on Q3, saves development predictions and refits30 final models on Jan-Sep. It freezes choices before Q4. `evaluate`: first phase reading Q4, produces all fixed-parameter paths, checks Local against prior saved predictions and writes metrics. `intervals`: October calibration, later November-December assessment.

`week12_plots.py`: plots from saved outputs only. The `--review-only` option adds the gate decision table and three all-target interval figures without replacing existing metrics. A normal plot rebuild also makes the period heatmaps, all 15 target trajectories and prediction bands. `build_week12_reports.py`: writes the main report, full target appendix and technical notes. Main formulas describe the target, inputs and forecast path; detailed scaling, fitting and metric formulas stay in the appendix. Equations are embedded SVG images, with editable LaTeX in Markdown. `export_week12_pdf.cjs`: exports the same standalone HTML to PDF without cross-file links. `validate_week12.py`: rechecks hashes, clustering, candidate scores, input timing, forecast paths, metrics, intervals and the reviewed report. Its new audit is separate from the original modelling audit.

`package_week12.py`: builds the current delivery ZIP and its file manifest. It includes the real migration record, four raw quarterly CSVs and the earlier outputs required to run or check Week 12. It does not rerun models. `verify_week12_delivery.py`: uses only the Python standard library to check an unpacked delivery against that manifest and the original scientific locks. Current code hashes are reported separately; old hashes are not silently changed to make a check pass.

The only source facilities used in model features are the selected same-cluster peers. The larger clustering universe is not a larger outcome cohort or a pooled training-label dataset. No older research output is replaced.
'''
    (reports/'week12_code_walkthrough.md').write_text(walkthrough)
    (reports/'README.md').write_text('''# Week 12 documents

Read the main report first, as PDF or HTML. It covers the question, exact inputs, paired results, validation-gate decisions and intervals for all 15 targets. Figures and formulas are embedded; the main report has no cross-file links. The separate appendix keeps the full settings, technical formulas, target-level plots and H2/H3 interval figures. Its navigation stays within that document. Markdown is the editable text. The technical notes and code walkthrough explain implementation and packaging.

This first controlled sharing test uses ARX only. Local target inputs and Ridge alpha stay fixed; Q3 chooses one/two same-cluster peers and a small history recipe. The 15-target outcome cohort and older reports remain unchanged. Q4 is retrospective. No competition data, statewide target expansion or new Bayesian model is included.
''')
    (out/'README.md').write_text('''# Week 12 results

`clustering/`: Jan-Jun component/composite distances,25-cluster assignments, all eligible same-cluster memberships and the15-target map. `selection/`: all sharing candidates and Q3 choices. `models/`:30 final fitted ARX objects. `predictions/`: all origins/H1-H3 and interval-assessment rows. `metrics/`: absolute and paired point errors, period heatmaps, subgroup summaries, coverage/width/MIS. `diagnostics/`: development histories/predictions, peer missingness, calibration quantiles and documented case choices. `figures/`: main figures plus all15 target trajectories. `audit/`: protocol, freeze, prior-file protection, model/data hashes, local replay and validation checks.

The gate is secondary. Forced Sharing remains the primary comparison so losses are visible. No earlier model, forecast, interval or report is overwritten.
''')
    print('Built equation-led standalone main report and full target appendix.',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args();build(a.source_root,a.output_root)
