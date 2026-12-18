"""Scientific figures and case diagnostics from saved Week 12 predictions."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/week12-matplotlib')
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from week12_core import metrics,write_json
COLORS={'Local':'#1b737b','Sharing':'#bd553d','Validation gate':'#72549d'}
def save(fig,path): fig.savefig(path,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
def build_readable_interval_figure(out):
    """Larger print layout of the same H1 interval metrics; no recalculation."""
    cohort=pd.read_csv(out/'diagnostics/cohort.csv',dtype={'provider_id':str})
    interval=pd.read_csv(out/'metrics/interval_facility.csv',dtype={'target':str})
    ids=cohort.provider_id.tolist()
    fig,axes=plt.subplots(1,3,figsize=(10.6,9.2),sharey=True,layout='constrained')
    for ax,column,title in zip(axes,['coverage','mean_width','mis'],['Coverage (%)','Mean width','MIS (lower is better)']):
        paired=[]
        for offset,method in [(-.14,'Local'),(.14,'Sharing')]:
            g=interval.loc[interval.method.eq(method)&np.isclose(interval.level,.9)&interval.horizon.eq(1)].set_index('target').reindex(ids)
            values=g[column].to_numpy()*(100 if column=='coverage' else 1)
            ax.scatter(values,np.arange(15)+offset,s=55,color=COLORS[method],label=method,zorder=3)
            paired.append(values)
        for i,(left,right) in enumerate(zip(*paired)):
            ax.plot([left,right],[i-.14,i+.14],color='#bdc8d0',lw=1.2,zorder=1)
        if column=='coverage':
            ax.axvline(90,color='#657a87',ls='--',lw=1.4)
            ax.set_xlim(60,103);ax.set_xticks([60,80,100])
        ax.set_title(title,loc='left',fontsize=12.5,pad=10)
        ax.set_xlabel('Dashed line = 90%' if column=='coverage' else 'CNA minutes per\nresident-day',fontsize=12)
        ax.set_yticks(range(15),[f'{r.provider_id} | {r.size_group}' for r in cohort.itertuples()],fontsize=12.5)
        ax.tick_params(axis='x',labelsize=12)
        ax.grid(axis='x',alpha=.2)
        for boundary in [4.5,9.5]:ax.axhline(boundary,color='#d7dfe3',lw=1)
    axes[0].invert_yaxis()
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,fontsize=12.5,frameon=False)
    save(fig,out/'figures/08_interval_targets_h1_readable.png')
    print('Built the larger H1 interval figure from unchanged saved metrics.',flush=True)
def build_review(out):
    """Add review diagnostics without replacing any original metric or forecast."""
    cohort=pd.read_csv(out/'diagnostics/cohort.csv',dtype={'provider_id':str})
    ids=cohort.provider_id.tolist()
    selected=json.loads((out/'selection/selected.json').read_text())
    gains=pd.read_csv(out/'metrics/paired_gains.csv',dtype={'target':str}).query('horizon == 1').set_index('target')
    rows=[]
    for r in selected:
        gain=float(gains.loc[r['target'],'gain'])
        rows.append(dict(target=r['target'],q3_decision='Use sharing' if r['validation_gate_uses_sharing'] else 'Keep local',
                         local_q3_mae=r['local_validation_mae'],sharing_q3_mae=r['validation_mae'],
                         q3_gain=r['local_validation_mae']-r['validation_mae'],q4_h1_gain=gain,
                         q4_outcome='Sharing better' if gain>1e-8 else 'Sharing worse' if gain< -1e-8 else 'Tie'))
    detail=pd.DataFrame(rows)
    detail.to_csv(out/'diagnostics/gate_target_outcomes.csv',index=False)
    counts=pd.crosstab(detail.q3_decision,detail.q4_outcome).reindex(index=['Use sharing','Keep local'],columns=['Sharing better','Sharing worse'],fill_value=0)
    counts.rename_axis('Q3 decision').reset_index().to_csv(out/'metrics/gate_decision_table.csv',index=False)
    interval=pd.read_csv(out/'metrics/interval_facility.csv',dtype={'target':str})
    for horizon in [1,2,3]:
        fig,axes=plt.subplots(1,3,figsize=(12,6.8),sharey=True,layout='constrained')
        for ax,column,title in zip(axes,['coverage','mean_width','mis'],['Coverage (%)','Mean width','MIS (lower is better)']):
            paired=[]
            for offset,method in [(-.13,'Local'),(.13,'Sharing')]:
                g=interval.loc[interval.method.eq(method)&np.isclose(interval.level,.9)&interval.horizon.eq(horizon)].set_index('target').reindex(ids)
                values=g[column].to_numpy()*(100 if column=='coverage' else 1)
                ax.scatter(values,np.arange(15)+offset,s=38,color=COLORS[method],label=method,zorder=3)
                paired.append(values)
            for i,(left,right) in enumerate(zip(*paired)):
                ax.plot([left,right],[i-.13,i+.13],color='#bfc8cd',lw=1,zorder=1)
            if column=='coverage':
                ax.axvline(90,color='#657a87',ls='--',lw=1.3)
                ax.set_xlim(60,102);ax.set_xticks([60,70,80,90,100])
            ax.set_title(title,loc='left',fontsize=12)
            ax.set_xlabel('Percent; dashed line = 90%' if column=='coverage' else 'CNA minutes per resident-day',fontsize=10)
            ax.set_yticks(range(15),[f'{r.provider_id} | {r.size_group}' for r in cohort.itertuples()],fontsize=10)
            ax.grid(axis='x',alpha=.2)
            for boundary in [4.5,9.5]:ax.axhline(boundary,color='#d7dfe3',lw=1)
            ax.legend(loc='lower right',fontsize=9)
        axes[0].invert_yaxis()
        fig.suptitle(f'H{horizon}: similar pooled coverage hides differences between targets\n90% intervals | Nov 3-Dec 29, 2024 | 57 assessment days per target',fontsize=14)
        save(fig,out/'figures'/f'07_interval_targets_h{horizon}.png')
    print('Added the validation-gate table and 90% interval diagnostics for all 15 targets.',flush=True)
    build_readable_interval_figure(out)
def build(out):
    figdir=out/'figures'
    cohort=pd.read_csv(out/'diagnostics/cohort.csv',dtype={'provider_id':str});ids=cohort.provider_id.tolist()
    selected=json.loads((out/'selection/selected.json').read_text());lookup={r['target']:r for r in selected}
    targets=pd.read_csv(out/'clustering/target_membership.csv',dtype={'target':str})
    daily=pd.read_csv(out/'predictions/daily_predictions.csv',dtype={'target':str},parse_dates=['date','origin'])
    q4=daily.loc[daily.horizon.eq(1)&daily.date.between('2024-10-03','2024-12-29')].copy();q4['period']='Q4'
    dev=pd.read_csv(out/'diagnostics/development_predictions.csv',dtype={'target':str},parse_dates=['date'])
    all_periods=pd.concat([dev,q4],ignore_index=True)
    pm=metrics(all_periods,['target','size_group','method','period']);pm.to_csv(out/'metrics/period_h1.csv',index=False)
    points=pd.read_csv(out/'metrics/point_horizon.csv');gains=pd.read_csv(out/'metrics/paired_gains.csv',dtype={'target':str})
    # Primary comparison and a secondary, Q3-only no-sharing gate.
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,col,title in zip(axes,['mae','mape'],['Peer histories do not lower average MAE','MAPE: the same matched target dates']):
        for method,color in COLORS.items():
            g=points.loc[points.method.eq(method)].sort_values('horizon')
            ax.plot(g.horizon,g[col],marker='o',color=color,lw=2,ls='--' if method=='Validation gate' else '-',label=method)
        ax.set_xticks([1,2,3],['H1','H2','H3']);ax.set_title(title,loc='left',fontsize=12)
        ax.set_ylabel('CNA minutes per resident-day' if col=='mae' else 'Percent (actual > 1)',fontsize=11);ax.grid(alpha=.2);ax.legend(fontsize=10)
    save(fig,figdir/'01_horizon_comparison.png')
    gainmap=gains.pivot(index='target',columns='horizon',values='gain').reindex(ids)
    lim=float(np.abs(gainmap.to_numpy()).max())
    fig,ax=plt.subplots(figsize=(9,7),layout='constrained');im=ax.imshow(gainmap,cmap='BrBG',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks([0,1,2],['H1','H2','H3'],fontsize=12)
    cl=targets.set_index('target').cluster
    ax.set_yticks(range(15),[f'{r.provider_id} | {r.size_group} | C{cl[r.provider_id]}' for r in cohort.itertuples()],fontsize=10)
    for i in range(15):
        for j in range(3):
            v=gainmap.iloc[i,j];ax.text(j,i,f'{v:+.3f}',ha='center',va='center',fontsize=11,color='white' if abs(v)>.6*lim else '#183746')
    for split in [4.5,9.5]:ax.axhline(split,color='white',lw=2)
    ax.set_title('Peer histories help some targets and hurt others\nGain = Local MAE minus Sharing MAE',loc='left',fontsize=14,pad=12)
    fig.colorbar(im,ax=ax,label='MAE gain (CNA minutes per resident-day)',shrink=.85)
    save(fig,figdir/'02_target_horizon_gains.png')
    primary=pm.loc[pm.method.isin(['Local','Sharing'])];vmax=float(primary.mae.max())
    fig,axes=plt.subplots(1,3,figsize=(12,7),sharey=True,layout='constrained')
    for ax,period in zip(axes,['Training','Validation','Q4']):
        tab=primary.loc[primary.period.eq(period)].pivot(index='target',columns='method',values='mae').reindex(index=ids,columns=['Local','Sharing'])
        im=ax.imshow(tab,cmap='YlOrRd',vmin=0,vmax=vmax,aspect='auto')
        ax.set_xticks([0,1],['Local','Sharing'],fontsize=12);ax.set_title(period+' H1 MAE',fontsize=14)
        ax.set_yticks(range(15),[f'{r.provider_id} | {r.size_group}' for r in cohort.itertuples()],fontsize=10)
        for i in range(15):
            for j in range(2):
                v=tab.iloc[i,j];ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=11,color='white' if v>.6*vmax else '#183746')
        for split in [4.5,9.5]:ax.axhline(split,color='white',lw=2)
    fig.colorbar(im,ax=axes,label='Absolute MAE (CNA minutes per resident-day)',shrink=.85)
    fig.suptitle('The same targets and model columns, from training to Q4',fontsize=15)
    save(fig,figdir/'03_training_validation_q4.png')
    # One plot per target; cases are explicitly descriptive, not selected models.
    for fid in ids:
        g=all_periods.loc[all_periods.target.eq(fid)&all_periods.method.isin(['Local','Sharing'])]
        lo=min(g.actual.min(),g.prediction.min());hi=max(g.actual.max(),g.prediction.max());pad=max(3,(hi-lo)*.06)
        fig,axes=plt.subplots(3,1,figsize=(11,8.1),sharey=True)
        for ax,period in zip(axes,['Training','Validation','Q4']):
            block=g.loc[g.period.eq(period)];actual=block[['date','actual']].drop_duplicates().sort_values('date')
            ax.plot(actual.date,actual.actual,color='#243b48',lw=1.5,label='Actual')
            for method in ['Local','Sharing']:
                part=block.loc[block.method.eq(method)].sort_values('date');ax.plot(part.date,part.prediction,color=COLORS[method],lw=1.25,label=method)
            ax.set_ylim(lo-pad,hi+pad);ax.grid(alpha=.18);ax.tick_params(labelsize=12)
            ax.set_ylabel('CNA minutes per\nresident-day',fontsize=12)
            ax.xaxis.set_major_locator(mdates.MonthLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
            ax.set_title(f'{fid} | {lookup[fid]["size_group"]} | {period} H1'+(' (in-sample)' if period=='Training' else ' (Q3 selection)' if period=='Validation' else ' (Jan-Sep refit)'),loc='left',fontsize=12)
            ax.set_xlabel('2024 target date',fontsize=12)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.955),fontsize=12)
        fig.suptitle(f'{fid}: actual staffing, local forecasts and peer-informed forecasts',fontsize=14,y=.998)
        fig.tight_layout(h_pad=1.5,rect=[0,0,1,.89]);save(fig,figdir/'appendix'/f'{fid}_periods.png')
    h1=gains.loc[gains.horizon.eq(1)].sort_values(['gain','target'])
    cases=[dict(kind='largest_h1_gain',target=h1.iloc[-1].target,gain=float(h1.iloc[-1].gain)),dict(kind='largest_h1_loss',target=h1.iloc[0].target,gain=float(h1.iloc[0].gain))]
    # Target/peer example uses the largest Q3 improvement, chosen without Q4.
    peer_example=max(selected,key=lambda r:r['local_validation_mae']-r['validation_mae'])
    fid=peer_example['target'];development=pd.read_csv(out/'diagnostics/development_cna.csv',index_col=0,parse_dates=True).iloc[:182]
    members=[fid]+peer_example['peer_ids'];fig,axes=plt.subplots(2,1,figsize=(11,6.2),sharex=True,layout='constrained')
    for member,color in zip(members,['#243b48','#1b737b','#9a639b']):
        y=development[member];smooth=y.rolling(7,min_periods=7).mean()
        axes[0].plot(y.index,smooth,color=color,lw=1.7,label=('Target ' if member==fid else 'Peer ')+member)
        standardized=(y-y.mean())/y.std(ddof=0);axes[1].plot(y.index,standardized.rolling(7,min_periods=7).mean(),color=color,lw=1.7)
    axes[0].set_ylabel('7-day mean CNA minutes\nper resident-day',fontsize=12);axes[1].set_ylabel('7-day mean of training\nstandardized CNA',fontsize=12)
    for ax in axes:ax.grid(alpha=.2);ax.tick_params(labelsize=11)
    axes[0].legend(ncol=3,fontsize=11);axes[1].set_xlabel('Jan-Jun 2024 (clustering period)',fontsize=12)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator());axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    fig.suptitle(f'{fid} borrows history from its selected same-cluster peers\nSmoothed curves are for display; clustering uses daily observations',fontsize=14)
    save(fig,figdir/'04_target_and_peers.png')
    iv=pd.read_csv(out/'metrics/interval_horizon.csv');fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,col,title in zip(axes,['coverage','mean_width','mis'],['90% coverage','Mean interval width','Mean interval score (lower is better)']):
        for method in ['Local','Sharing']:
            g=iv.loc[iv.method.eq(method)&iv.level.eq(.9)].sort_values('horizon')
            ax.plot(g.horizon,g[col]*(100 if col=='coverage' else 1),'o-',color=COLORS[method],label=method,lw=2)
        if col=='coverage':ax.axhline(90,color='#7b858c',ls='--',lw=1)
        ax.set_xticks([1,2,3],['H1','H2','H3']);ax.set_title(title,loc='left',fontsize=11);ax.grid(alpha=.2);ax.legend(fontsize=10)
        ax.set_ylabel('Percent' if col=='coverage' else 'CNA minutes per resident-day',fontsize=10)
    save(fig,figdir/'05_interval_comparison.png')
    intervals=pd.read_csv(out/'predictions/interval_predictions.csv',dtype={'target':str},parse_dates=['date'])
    fid=cases[1]['target'];b=intervals.loc[intervals.target.eq(fid)&intervals.level.eq(.9)&intervals.horizon.eq(1)&intervals.method.isin(['Local','Sharing'])]
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,sharey=True,layout='constrained')
    for ax,method in zip(axes,['Local','Sharing']):
        g=b.loc[b.method.eq(method)].sort_values('date');coverage=float(g.covered.mean())
        ax.fill_between(g.date,g.lower,g.upper,color=COLORS[method],alpha=.2,label='90% interval')
        ax.plot(g.date,g.actual,color='#243b48',lw=1.3,label='Actual');ax.plot(g.date,g.prediction,color=COLORS[method],lw=1.3,label='Point forecast')
        ax.scatter(g.loc[~g.covered,'date'],g.loc[~g.covered,'actual'],color='#aa3344',s=18,label='Outside interval',zorder=5)
        ax.set_title(f'{fid} | {method} H1 | coverage {g.covered.sum()}/{len(g)} = {coverage:.1%}',loc='left',fontsize=12)
        ax.set_ylabel('CNA minutes per\nresident-day',fontsize=11);ax.grid(alpha=.18);ax.legend(ncol=4,fontsize=9,loc='upper right')
    axes[1].set_xlabel('Assessment dates: Nov 3-Dec 29, 2024',fontsize=12)
    axes[1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2));axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    save(fig,figdir/'06_local_sharing_prediction_bands.png')
    # Descriptive subgroup summaries, not evidence of a causal moderator.
    joined=gains.merge(targets[['target','cluster']],on='target',validate='many_to_one')
    for group in ['size_group','cluster']:
        joined.groupby([group,'horizon']).agg(targets=('target','size'),mean_gain=('gain','mean'),median_gain=('gain','median'),
                 minimum_gain=('gain','min'),maximum_gain=('gain','max'),benefit=('gain',lambda a:int((a>1e-8).sum()))).reset_index().to_csv(out/'metrics'/f'gains_by_{group}.csv',index=False)
    summaries=[]
    for h,g in gains.groupby('horizon'):
        summaries.append(dict(horizon=int(h),better=int((g.gain>1e-8).sum()),same=int((g.gain.abs()<=1e-8).sum()),worse=int((g.gain< -1e-8).sum()),mean_gain=float(g.gain.mean()),
                              gate_better=int((g.gate_gain>1e-8).sum()),gate_same=int((g.gate_gain.abs()<=1e-8).sum()),gate_worse=int((g.gate_gain< -1e-8).sum())))
    pd.DataFrame(summaries).to_csv(out/'metrics/benefit_counts.csv',index=False)
    write_json(out/'diagnostics/report_examples.json',dict(point_cases=cases,peer_example_target=peer_example['target'],
                  peer_example_selection='Largest Q3 H1 MAE improvement, not Q4',point_case_selection='Largest and smallest Q4 H1 Local-minus-Sharing MAE gain, not best model family',
                  band_target=fid,band_selection='Same target as the largest Q4 H1 loss case; descriptive',shared_heatmap_vmax=vmax))
    print('Built all requested comparisons, matched period heatmaps, 15 target plots and interval bands.',flush=True)
    build_review(out)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);mode=p.add_mutually_exclusive_group();mode.add_argument('--review-only',action='store_true');mode.add_argument('--readable-interval-only',action='store_true');a=p.parse_args()
    (build_readable_interval_figure if a.readable_interval_only else build_review if a.review_only else build)(a.results)
