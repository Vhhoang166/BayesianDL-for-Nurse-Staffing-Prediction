"""Verify stored forecasts and generate the Week 13 reports without refitting."""
import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run_week13 import GRID, Q4, sha, score_rows, dump, data, source

NAVY='#16364a'; TEAL='#007f7c'; ORANGE='#b45223'; GREY='#415967'
FAMILIES=list(GRID)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':NAVY,'text.color':NAVY,'axes.titlesize':12})


class Report:
    def __init__(self, title):
        self.html=[]; self.md=['# '+title];self.title=title

    def page(self,title):
        if self.html:self.html.append('</section>')
        self.html.append(f'<section><div class="kicker">WEEK 13 · CNA STAFFING FORECASTS</div><h1>{escape(title)}</h1>')
        self.md.append('## '+title)

    def p(self,t):
        self.html.append('<p>'+escape(t)+'</p>');self.md.append(t)

    def equation(self,tex):
        svg=BytesIO()
        math_to_image('$'+tex+'$',svg,prop=FontProperties(size=12),format='svg',color=NAVY)
        uri='data:image/svg+xml;base64,'+base64.b64encode(svg.getvalue()).decode()
        self.html.append(f'<div class="equation"><img src="{uri}" alt="{escape(tex)}"></div>')
        self.md.append('$$\n'+tex+'\n$$')

    def table(self,headers,rows):
        def row(x,tag):return '<tr>'+''.join(f'<{tag}>{escape(str(v))}</{tag}>' for v in x)+'</tr>'
        self.html.append('<table><thead>'+row(headers,'th')+'</thead><tbody>'+''.join(row(x,'td') for x in rows)+'</tbody></table>')
        self.md.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+
                       '\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows))

    def fig(self,path,caption):
        uri='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
        self.html.append(f'<figure><img src="{uri}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>')
        self.md.append(f'![{caption}](../visualizations/figures/{path.name})\n\n{caption}')

    def save(self,docs):
        css='''*{box-sizing:border-box}body{font:16px/1.53 Arial,sans-serif;color:#16364a;background:#eef3f5;margin:0}
        section{max-width:950px;margin:24px auto;background:white;padding:38px 52px}h1{font-size:30px;line-height:1.1;margin:8px 0 18px}
        .kicker{letter-spacing:.12em;color:#007f7c;font-size:11px;font-weight:bold}p{margin:12px 0}table{width:100%;border-collapse:collapse;margin:14px 0}
        th,td{text-align:left;padding:7px 9px;border-bottom:1px solid #dde7eb}th{background:#e9f2f3}tr:nth-child(even){background:#f7fafb}
        figure{margin:17px 0;break-inside:avoid}img{max-width:100%;height:auto;display:block;margin:auto}figcaption{font-size:.88em;color:#415967;margin-top:5px}
        h2{font-size:17px;margin:14px 0 4px}.equation{background:#f1f6f7;border-left:3px solid #007f7c;padding:6px 9px;margin:7px 0;break-inside:avoid}
        .equation img{display:block;width:auto;max-width:100%;height:auto;margin:0 auto}
        @media print{body{font:10.4pt/1.38 Arial,sans-serif;background:white}section{padding:0;margin:0;max-width:none}section+section{break-before:page}
        h1{font-size:24pt;margin:5px 0 13px}p{margin:9px 0;orphans:2;widows:2}th,td{padding:4px 6px}table{font-size:9pt;break-inside:avoid}
        img{max-height:7in;object-fit:contain}figure{margin:10px 0}figcaption{font-size:8.5pt}}'''
        (docs/'week13_main_report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'+
            f'<title>{escape(self.title)}</title><style>{css}</style><body>'+''.join(self.html)+'</section></body></html>')
        (docs/'week13_main_report.md').write_text('\n\n'.join(self.md)+'\n')


def save(fig,path):
    fig.savefig(path,dpi=170,facecolor='white',bbox_inches='tight',pad_inches=.12);plt.close(fig)


def diagram(out):
    fig,ax=plt.subplots(figsize=(10,3.15));ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
    def box(x,y,t,c):ax.text(x,y,t,ha='center',va='center',fontsize=11,bbox=dict(boxstyle='round,pad=.62',fc=c,ec='none'))
    for y,label,left,mid,right in [(2.9,'Local','Only A windows\nand A labels','Fit parameters\nfor A only','A history → A forecast'),
                                  (1.2,'Global','A–O windows and\ntheir own labels','Fit one shared\nparameter set','A history → A forecast')]:
        ax.text(.1,y,label,weight='bold',va='center',fontsize=13)
        for x,t in [(2.5,left),(5.3,mid),(8.4,right)]:box(x,y,t,'#e7f2f2' if label=='Global' else '#eff3f6')
        for a,b in [(3.6,4.25),(6.45,7.15)]:ax.annotate('',xy=(b,y),xytext=(a,y),arrowprops={'arrowstyle':'->','color':GREY})
    save(fig,out)


def week12_diagnostic(root,out,figs):
    old=root/'week 12/visualizations'
    paths=[old/'selection/selected.json',old/'clustering/assignments.csv',old/'clustering/eligible_peer_memberships.csv',
           old/'metrics/paired_gains.csv',old/'diagnostics/development_cna.csv']+[old/f'clustering/{k}.npy' for k in ['dtw','correlation','level','composite']]
    before={p:sha(p) for p in paths}
    selected=json.loads(paths[0].read_text());order=pd.read_csv(paths[1],dtype={'facility':str}).facility.tolist();idx={f:i for i,f in enumerate(order)}
    elig=pd.read_csv(paths[2],dtype={'target':str,'peer':str}).set_index(['target','peer'])
    parts={}
    for k in ['dtw','correlation','level','composite']:
        a=np.load(old/f'clustering/{k}.npy');assert a.shape==(len(order),len(order))
        if k!='composite':
            tri=a[np.triu_indices(len(a),1)];a=(a-tri.min())/(tri.max()-tri.min())
        parts[k]=a
    rows=[]
    for row in selected:
        t=row['target']
        for peer in row['peer_ids']:
            d={k:float(a[idx[t],idx[peer]]) for k,a in parts.items()}
            assert np.isclose(d['composite'],elig.loc[t,peer].distance)
            assert np.isclose(d['composite'],.25*d['dtw']+.10*d['correlation']+.65*d['level'])
            rows.append(dict(target=t,peer=peer,**d))
    pairs=pd.DataFrame(rows);pairs.to_csv(out/'week12_selected_peer_distances.csv',index=False)
    means=pairs.groupby('target',as_index=False)[list(parts)].mean()
    g=pd.read_csv(paths[3],dtype={'target':str}).merge(means,on='target',validate='many_to_one')
    assert g.target.nunique()==15 and len(g)==45
    g.to_csv(out/'week12_similarity_and_gain.csv',index=False)
    h=g.query('horizon==1');rho={k:float(spearmanr(h[k],h.gain).statistic) for k in parts}
    fig,ax=plt.subplots(figsize=(9.5,3.05),layout='constrained')
    ax.scatter(h.composite,h.gain,c=np.where(h.gain>0,TEAL,ORANGE),s=49)
    ax.axhline(0,lw=1,c='#a7b4ba');ax.set(xlabel='Mean composite distance to selected peers (smaller = closer)',ylabel='Week 12 H1 MAE gain')
    for row in h.loc[h.target.isin(['106055','105149'])].itertuples():
        ax.annotate(row.target,(row.composite,row.gain),xytext=(6,4 if row.gain<0 else -9),textcoords='offset points')
    save(fig,figs/'05_week12_similarity.png')
    series=pd.read_csv(paths[4],index_col=0,parse_dates=True).loc['2024-01-01':'2024-06-30']
    fig,axes=plt.subplots(2,1,figsize=(10,4.0),sharex=True,sharey=True,layout='constrained')
    for ax,fid in zip(axes,['106055','105149']):
        peers=pairs.loc[pairs.target.eq(fid),'peer'].tolist();gain=h.set_index('target').loc[fid,'gain']
        ax.plot(series.index,series[fid],lw=1.2,c=NAVY,label=f'Target {fid}')
        for p,c in zip(peers,[TEAL,ORANGE]):ax.plot(series.index,series[p],lw=1,alpha=.8,c=c,label=f'Peer {p}')
        ax.legend(loc='upper right',ncol=3,fontsize=9);ax.set_title(f'{fid}: H1 gain {gain:+.3f}',loc='left')
        ax.set_ylabel('CNA min /\nresident-day')
    save(fig,figs/'06_week12_peer_histories.png')
    assert all(sha(p)==v for p,v in before.items())
    dump(out/'week12_similarity_audit.json',dict(h1_spearman=rho,pairs=len(pairs),targets=15,sources={str(p.relative_to(root)):v for p,v in before.items()}))
    return pairs,rho


def matched_benchmark(root, pred, summary):
    """Compare the saved fits on identical records, without fitting or tuning."""
    old=root/'week 12/visualizations'
    predictions=old/'predictions/daily_predictions.csv'
    metrics=old/'metrics/point_horizon.csv'
    baseline=pd.read_csv(predictions,dtype={'target':str},parse_dates=['date','origin'])
    baseline=baseline.loc[baseline.method.eq('Local')&baseline.date.between(*Q4)].rename(columns={'target':'facility'})
    saved=pd.read_csv(metrics).query("method=='Local'").set_index('horizon').sort_index()
    rf=pred.query("family=='Random forest' and scope=='Global'")
    keys=['facility','date','horizon']
    raw=rf.query("scenario=='raw'").set_index(keys).sort_index()
    assert raw.index.is_unique and raw.index.get_level_values('facility').nunique()==15
    result={}
    for name,f in [('week12_local_arx',baseline),('week13_global_rf_history',rf.query("scenario=='raw'")),
                   ('week13_global_rf_census',rf.query("scenario=='static'"))]:
        f=f.set_index(keys).sort_index()
        assert f.index.is_unique and f.index.equals(raw.index)
        assert f.origin.equals(raw.origin)
        np.testing.assert_allclose(f.actual,raw.actual,rtol=1e-12,atol=1e-12)
        e=(f.actual-f.prediction).abs()
        per_site=e.groupby(['facility','horizon']).agg(['size','mean'])
        assert per_site['size'].eq(88).all()
        macro=per_site['mean'].groupby('horizon').mean()
        pooled=e.groupby('horizon').mean()
        np.testing.assert_allclose(macro,pooled,rtol=1e-12)
        if name=='week12_local_arx':
            np.testing.assert_allclose(pooled,saved.mae,rtol=1e-12)
            np.testing.assert_array_equal(e.groupby('horizon').size(),saved.n)
        else:
            scenario='raw' if name.endswith('history') else 'static'
            np.testing.assert_allclose(macro,[summary.loc[('Random forest',scenario,'Global',h),'mae'] for h in (1,2,3)],rtol=1e-12)
        result[name]=[float(macro[h]) for h in (1,2,3)]
    return result,dict(facilities=15,target_dates_per_facility_per_horizon=88,target_dates=list(Q4),
                       matched_rows_per_model=len(raw),same_origins_and_actuals=True,
                       equal_facility_weights_and_pooled_mae_match=True,mae=result,
                       week12_prediction_sha256=sha(predictions),week12_summary_sha256=sha(metrics))


def build(root,week):
    out=week/'visualizations';figs=out/'figures';figs.mkdir(exist_ok=True);docs=week/'documents'
    protocol=json.loads((out/'protocol.json').read_text());ids=protocol['ids']
    verified=json.loads((out/'verification.json').read_text())
    lock=json.loads((out/'q4_model_lock.json').read_text());sel=json.loads((out/'q3_selection_lock.json').read_text());chosen=sel['chosen']
    assert sel['protocol_sha256']==sha(out/'protocol.json') and sel['candidate_scores_sha256']==sha(out/'q3_candidate_scores.csv')
    assert lock['selection_sha256']==sha(out/'q3_selection_lock.json') and verified['point_model_lock_sha256']==sha(out/'q4_model_lock.json')
    assert verified['prediction_sha256']==sha(out/'q4_predictions.csv.gz')
    assert sha(source(root,4))==verified['q4_sha256']
    assert all(sha(root/p)==v for p,v in protocol['train_inputs_sha256'].items())
    assert all(sha(out/'models'/m['path'])==m['sha256'] for m in lock['models'])
    assert all(m['training_rows']==(260 if m['scope']=='Local' else 3900) for m in lock['models'])
    pred=pd.read_csv(out/'q4_predictions.csv.gz',dtype={'facility':str},parse_dates=['date','origin'])
    keys=['family','scenario','scope','seed','facility','horizon']
    assert len(pred)==verified['prediction_rows'] and not pred.duplicated(keys+['date']).any()
    assert pred.groupby(keys).size().eq(88).all() and pred.groupby(keys).date.nunique().eq(88).all()
    assert set(pred.date)==set(pd.date_range(*Q4)) and (pred.date-pred.origin).dt.days.eq(pred.horizon).all()
    raw_q4,_=data(root,[4],ids)
    actual=pred[['facility','date','actual']].drop_duplicates().pivot(index='date',columns='facility',values='actual')
    np.testing.assert_allclose(actual,raw_q4.loc[actual.index,actual.columns],rtol=1e-12)
    q3=pd.read_csv(out/'q3_candidate_scores.csv');assert q3.n.eq(90).all()
    assert all(int(q3.query('family == @f').groupby('candidate').mae.mean().idxmin())==chosen[f] for f in FAMILIES)
    metric=score_rows(pred,keys); saved=pd.read_csv(out/'q4_metrics_facility_seed.csv',dtype={'facility':str})
    pd.testing.assert_frame_equal(metric,saved,check_exact=False,rtol=1e-10)
    summary=pd.read_csv(out/'q4_summary.csv').set_index(['family','scenario','scope','horizon'])
    agg=metric.groupby(['family','scenario','scope','horizon'])[['mae','mape']].mean()
    pd.testing.assert_frame_equal(agg,summary,check_exact=False,rtol=1e-10)
    gain=pd.read_csv(out/'q4_gains.csv',dtype={'facility':str})
    np.testing.assert_allclose(gain.gain,gain.Local-gain.Global,atol=1e-10)
    counts=metric.query("scenario=='raw'").groupby(['family','scope','horizon','seed']).mae.mean().unstack('scope')
    counts['gain']=counts.Local-counts.Global
    counts.reset_index().to_csv(out/'seed_sensitivity.csv',index=False)
    diagram(figs/'01_local_global.png')
    dev,_=data(root,[1,2,3],ids)
    demo_id='106055';example=dev.loc[:'2024-01-15',demo_id]
    fig,ax=plt.subplots(figsize=(9.7,2.3),layout='constrained');ax.plot(range(1,15),example.iloc[:14],'-o',color=TEAL,label='14 observed CNA inputs')
    ax.scatter(15,example.iloc[14],marker='D',s=60,c=ORANGE,label='Next-day label (training only)')
    ax.axvspan(.6,14.45,color=TEAL,alpha=.07);ax.set(xticks=[1,4,7,10,14,15],xlabel='January 2024 day of month',ylabel='CNA min / resident-day');ax.legend(loc='best',fontsize=9)
    save(fig,figs/'02_window_example.png')
    vmax=float(gain.gain.abs().max());fig,axes=plt.subplots(3,1,figsize=(11.6,8.0),sharex=True,layout='constrained')
    for h,ax in enumerate(axes,1):
        p=gain.loc[gain.horizon.eq(h)].pivot(index='family',columns='facility',values='gain').reindex(index=FAMILIES,columns=ids)
        im=ax.imshow(p,cmap='RdBu',norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax),aspect='auto')
        ax.set_yticks(range(len(FAMILIES)),FAMILIES);ax.set_title(f'H{h}',loc='left',weight='bold')
        for i,row in enumerate(p.to_numpy()):
            for j,val in enumerate(row):ax.text(j,i,f'{val:+.1f}',ha='center',va='center',fontsize=8.7,color='white' if abs(val)>vmax*.58 else NAVY)
    axes[-1].set_xticks(range(15),ids,rotation=45,ha='right')
    fig.colorbar(im,ax=axes,label='Local minus Global MAE',shrink=.82)
    save(fig,figs/'03_all_target_gains.png')
    # Use the predeclared deterministic linear family so plots and reported MAEs
    # represent the same fitted forecasts, without seed averaging predictions.
    cs=gain.query("family=='Ridge AR' and horizon==1").sort_values(['gain','facility'])
    examples=[cs.iloc[-1],cs.iloc[0]]
    fig,axes=plt.subplots(2,1,figsize=(10.1,5.15),sharex=True,layout='constrained')
    for ax,r in zip(axes,examples):
        f=pred.query("family=='Ridge AR' and scenario=='raw' and horizon==1 and facility==@r.facility")
        local=f.query("scope=='Local'").sort_values('date'); glob=f.query("scope=='Global'").sort_values('date')
        ax.plot(local.date,local.actual,c=NAVY,lw=1.4,label='Observed')
        ax.plot(local.date,local.prediction,c=ORANGE,lw=1.05,label='Local')
        ax.plot(glob.date,glob.prediction,c=TEAL,lw=1.05,label='Global')
        ax.set_title(f'{r.facility} | Local {r.Local:.2f} · Global {r.Global:.2f} · Gain {r.gain:+.2f}',loc='left')
        ax.set_ylabel('CNA min /\nresident-day');ax.legend(ncol=3,loc='best',fontsize=9)
    save(fig,figs/'04_observed_vs_forecast.png')
    pairs,rho=week12_diagnostic(root,out,figs)
    def value(f,s,scope,h,metric='mae'):return float(summary.loc[(f,s,scope,h),metric])
    def line(f,s,scope,measure):return [f'{value(f,s,scope,h,measure):.2f}' for h in (1,2,3)]
    bench,bench_audit=matched_benchmark(root,pred,summary)
    arx=bench['week12_local_arx']; rf_raw=bench['week13_global_rf_history']; rf_static=bench['week13_global_rf_census']
    rf_local=[value('Random forest','raw','Local',h) for h in (1,2,3)]
    rf_counts=[int((gain.query("family=='Random forest' and horizon==@h").gain>0).sum()) for h in (1,2,3)]
    improved=sum(value(f,'raw','Local',1)>value(f,'raw','Global',1) for f in FAMILIES)
    lstm_seed=counts.loc[('LSTM',1),'gain']
    r=Report('Week 13 | Local versus Global CNA forecasts')
    r.page('Does pooling improve CNA forecasts?')
    r.p(f'1. Pooling helped Random Forest (RF) most. History-only H1 MAE fell from {rf_local[0]:.2f} to {rf_raw[0]:.2f}, with lower error at {rf_counts[0]}/15 facilities. Mean MAE also fell at H2 and H3 versus Local RF. Across families, {improved}/5 improved at H1.')
    r.p('2. Against the tuned Week 12 Local ARX baseline, the gains were smaller. History-only Global RF was slightly better at H1 and H2, while Local ARX remained slightly better at H3. See the matched reference table on page 3.')
    r.p(f'3. LSTM and CNN were tested in both Local and Global settings. Neither beat Global RF on mean MAE. The H1 gain from pooling for LSTM changed sign across seeds ({lstm_seed.min():+.2f} to {lstm_seed.max():+.2f}).')
    r.fig(figs/'01_local_global.png','Local and Global use the same input and label definitions. The difference is which facilities contribute examples and whether the parameters are shared.')
    r.table(['Approach','Information at forecast time','Training labels per initial fit'],[
        ('Local','Target CNA history','168 outcomes from that target'),('Week 12 peer features','Target history and one or two same-cluster peer histories','168 outcomes from that target'),('Global history only','Target CNA history','2,520 outcomes from all 15 targets')])
    r.equation(r'N_{\mathrm{global,\ initial}}=15(182-14)=2{,}520,\qquad N_{\mathrm{global,\ refit}}=15(274-14)=3{,}900')
    r.p('Each pooled row keeps its own facility and label. Overlapping windows are not independent. These are retrospective Q4 results for facilities already seen in training.')
    r.page('One window, one label')
    r.fig(figs/'02_window_example.png',f'Facility {demo_id}: Jan 1–14 are the input. The Jan 15 CNA value ({example.iloc[14]:.2f}) is the label. Moving forward one day makes the next example.')
    r.equation(r'y_{i,t}=60\,\frac{\mathrm{CNA\ hours}_{i,t}}{\mathrm{resident\ census}_{i,t}},\qquad x_{i,t}=[y_{i,t-13},\ldots,y_{i,t}]\ \longrightarrow\ y_{i,t+1}')
    r.p('Ridge and RF use 14 ordered lag columns; MLP sees the same values as a vector. LSTM sees [batch, 14 days, 1 channel]; CNN sees [batch, 1 channel, 14 days]. The last two preserve a time axis in the network.')
    r.table(['Stage','2024 dates and rule'],[('Initial fit','Jan–Jun. 168 windows per Local model; 2,520 pooled.'),('Selection','Jul 3–Sep 30. Shared setting per family minimizes paired Q3 MAE, averaged across horizons, facilities, scopes and seeds.'),('Final refit','Jan–Sep. 260 windows per Local model; 3,900 pooled.'),('Retrospective test','Oct 3–Dec 29: 88 common target dates at each horizon, matching Week 12.')])
    r.equation(r'\widehat y_{i,t+1\mid t}=f_\theta(y_{i,t-13},\ldots,y_{i,t}),\qquad \widehat y_{i,t+2\mid t}=f_\theta(y_{i,t-12},\ldots,y_{i,t},\widehat y_{i,t+1\mid t})')
    r.p('H3 repeats the shift using the H2 prediction. Within one origin, no future actuals enter. Scaling is fitted on training rows only. Q4 was loaded after settings and final model hashes were saved.')
    r.page('Local and Global accuracy by family')
    r.p('Each cell reports Local / Global. Both scopes use the same chosen setting within a family. Neural entries average metrics from three fits (seeds 17, 41 and 73); they are not errors from averaging predictions.')
    r.table(['Family','H1 MAE','H2 MAE','H3 MAE','H1 MAPE','H2 MAPE','H3 MAPE'],[[f]+[f'{value(f,"raw","Local",h,m):.2f} / {value(f,"raw","Global",h,m):.2f}' for m in ['mae','mape'] for h in (1,2,3)] for f in FAMILIES])
    r.html.append('<h2>Matched reference: Week 12 Local ARX</h2>');r.md.append('### Matched reference: Week 12 Local ARX')
    r.table(['Model','H1 MAE','H2 MAE','H3 MAE'],[
        ['Week 12 Local ARX (tuned)',*[f'{x:.3f}' for x in arx]],
        ['Week 13 Global RF - CNA history only',*[f'{x:.2f}' for x in rf_raw]],
        ['Week 13 Global RF - CNA history + Jan 1 census (exploratory)',*[f'{x:.2f}' for x in rf_static]]])
    r.p('All three rows use the same 15 facilities, 88 target dates per horizon (Oct 3–Dec 29, 2024), origins, actuals, and MAE calculation. History-only RF is slightly better at H1–H2 and slightly worse at H3 versus ARX. RF with census has lower MAE at all three, but adds a feature and is exploratory on the same already examined Q4. This cross-model reference does not isolate the effect of pooling.')
    r.equation(r'\mathrm{MAE}_{h}=\frac{1}{15\cdot88}\sum_{i=1}^{15}\sum_{d\in\mathcal{D}}\left|y_{i,d}-\widehat y_{i,d\mid d-h}\right|')
    r.p('MAE is in CNA minutes per resident-day. MAPE is mean absolute percentage error, excluding actuals at or below 1. For neural models, metrics are averaged across seeds.')
    label={'Ridge AR':'Ridge penalty','Random forest':'Min. samples per leaf','MLP':'Hidden width','LSTM':'Hidden width','CNN':'Number of filters'}
    r.table(['Family','Tuned on Q3','Candidates','Chosen','H1 gain range across seeds'],[(f,label[f],' / '.join(map(str,GRID[f])),chosen[f],
             f'{counts.loc[(f,1),"gain"].min():+.2f} to {counts.loc[(f,1),"gain"].max():+.2f}' if f in ['MLP','LSTM','CNN'] else 'One fixed run') for f in FAMILIES])
    r.p('RF uses 80 trees. Neural models use 30 epochs of AdamW, batch size 64, and MSE on standardized labels. Equal epochs give Global more optimizer steps, so the contrast is not a pure sample-size effect.')
    r.page('Where pooling helped and where it hurt')
    r.fig(figs/'03_all_target_gains.png','Each cell is Local minus Global MAE, in CNA minutes per resident-day. Positive (blue) means Global helped; negative (red) means it hurt. Gains are averaged over paired seeds and rounded here to one decimal.')
    r.equation(r'\Delta_{i,h}=\mathrm{MAE}^{\mathrm{Local}}_{i,h}-\mathrm{MAE}^{\mathrm{Global}}_{i,h},\qquad \Delta_{i,h}>0\ \Longleftrightarrow\ \mathrm{Global\ has\ lower\ error}')
    r.p(f'Start with the Random Forest row in each panel: Global has lower MAE at {rf_counts[0]}/15 facilities at H1, {rf_counts[1]}/15 at H2, and {rf_counts[2]}/15 at H3. Use the facility IDs to see which cells reverse sign across horizons.')
    r.page('Two Ridge AR facility examples')
    r.fig(figs/'04_observed_vs_forecast.png','Largest and smallest retrospective H1 gain within Ridge AR, not cases from the best-performing RF model. Both panels show all 88 paired Q4 dates. They illustrate why mean MAE should be read alongside facility-level results.')
    for a,tag in zip(examples,['Largest','Smallest']):r.p(f'{tag} Ridge AR gain: {a.facility}, {a.Local:.2f} Local versus {a.Global:.2f} Global MAE ({a.gain:+.2f}).')
    r.equation(r'\widehat y_{i,t+1}=\max(0,\ b+\sum_{k=0}^{13}w_k y_{i,t-k})')
    r.p('This is the Ridge predictor written on the original scale. The Local fit has its own coefficients for each facility; the Global fit shares coefficients. This is not an ARMA fit.')
    r.page('History representation and facility characteristics')
    r.p('The tested 1D CNN has one CNA channel and a 14-day window. A length-3 filter moves along ordered days. Multiple signals or multiple windows were discussed but not tested. MLP, LSTM, and CNN all receive the same 14 observations in the primary comparison.')
    r.equation(r'z_{k,j}=\mathrm{ReLU}(b_k+\sum_{r=-1}^{1}w_{k,r}\,\widetilde x_{j+r}),\qquad j=1,\ldots,14')
    r.p('Here j indexes days, k indexes filters, and the standardized input is zero-padded by one position at each edge.')
    r.table(['MLP scope','Raw H1/H2/H3 MAE','Raw + summaries H1/H2/H3 MAE'],[(s,' / '.join(line('MLP','raw',s,'mae')),' / '.join(line('MLP','engineered',s,'mae'))) for s in ['Local','Global']])
    r.equation(r'e_{i,t}=[\mathrm{mean}_{7},\mathrm{mean}_{14},\mathrm{SD}_{7},\max_{7}-\min_{7}],\qquad s_i=\mathrm{resident\ census}_{i,\ \mathrm{Jan\ 1}}')
    r.p('The four window summaries enter the MLP output head. The raw-selected width and seeds stay fixed.')
    r.p('In this run, the summaries lowered Local MLP MAE at all three horizons but raised Global MLP MAE at all three. The sequence models did not displace Global Random Forest on mean MAE.')
    r.table(['Global family','History only H1/H2/H3 MAE','+ Jan 1 census H1/H2/H3 MAE'],[(f,' / '.join(line(f,'raw','Global','mae')),' / '.join(line(f,'static','Global','mae'))) for f in FAMILIES])
    r.p('The only static facility characteristic tested was Jan 1 resident census, fixed per facility. It measures occupancy, not bed capacity. Bed capacity, ownership, and quality were not tested because their availability at forecast time was not verified. The census results are exploratory on the same Q4 and use the history-only Q3 settings. The study does not reproduce public release delays.')
    r.page('Week 12 follow-up: similarity versus gain')
    r.fig(figs/'05_week12_similarity.png','One point per target. Distance is averaged across the peers that Week 12 actually selected. Week 12 forecasting gain is Local MAE minus peer-feature Sharing MAE.')
    r.table(['Distance component','Composite','Level','DTW','Correlation'],[['Spearman rho (H1)',*(f'{rho[k]:+.2f}' for k in ['composite','level','dtw','correlation'])]])
    r.equation(r'd_{\mathrm{composite}}=0.65d_{\mathrm{level}}+0.25d_{\mathrm{DTW}}+0.10d_{\mathrm{corr}}')
    r.p('The distance components are normalized. A negative rho would mean lower distance tends to go with higher gain. This is descriptive, not a test of causation.')
    r.p(f'The composite association is near zero ({rho["composite"]:+.2f}). The level component points in the hypothesized direction ({rho["level"]:+.2f}), but DTW points the other way. These results do not give a consistent “closer is better” pattern.')
    r.page('Peer distances and interpretation')
    r.fig(figs/'06_week12_peer_histories.png','Observed CNA for the requested gain and loss cases and their selected peers. Both panels use Jan–Jun and the same display scale.')
    subset=pairs.loc[pairs.target.isin(['106055','105149'])]
    r.table(['Target','Peer','Composite','Level','DTW','Correlation'],[(p.target,p.peer,*(f'{getattr(p,k):.4f}' for k in ['composite','level','dtw','correlation'])) for p in subset.itertuples()])
    r.p('The component columns are normalized and unweighted; the composite applies the stated weights. Exact distances for all selected peer pairs and all 15 target means are saved with the results. The two cases were selected for their Week 12 gain and loss, not as a controlled test of distance.')
    r.p('Facility 105149 had the closer peer by composite distance, yet its forecasts worsened. Facility 106055 improved despite a larger composite distance. Across 15 targets there was no consistent relationship. These cases do not establish why the effects differed.')
    r.p('The main comparison tests pooling among facilities already present in training. Q4 is retrospective and these results do not establish performance in later quarters or unseen facilities. The small Q3 grid and three neural seeds are useful checks, not an exhaustive architecture search or a confidence interval.')
    r.p('No new interval, statewide, fine-tuning, adaptation or Bayesian experiments were run. A next experiment should be chosen using the facility-level results and repeated on a new assessment period, rather than tuning to this Q4 ranking.')
    r.save(docs)
    dump(out/'report_checks.json',dict(predictions_reconciled=True,model_file_hashes_verified=len(lock['models']),
         q3_choices_recomputed=True,all_primary_gains=len(gain),mape_excluded_rows=int((pred.actual<=1).sum()),
         case_ids=[a.facility for a in examples],week12_peer_pairs=len(pairs),week12_inputs_unchanged=True,
         matched_week12_week13_benchmark=bench_audit))
    print('Report built and saved results reconciled.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--week',type=Path,required=True)
    a=p.parse_args();build(a.root.resolve(),a.week.resolve())
