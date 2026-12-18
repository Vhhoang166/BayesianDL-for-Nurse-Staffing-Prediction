"""Week 11 plots; reads saved outputs and does not fit or select forecasting models."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/week11-matplotlib')
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

FAMILIES=['ARX','SARIMAX','RF','MLP']
COLORS=dict(zip(FAMILIES,['#147d76','#8061a8','#318657','#d45745']))

def save(fig,path):
    fig.savefig(path,dpi=165,bbox_inches='tight',facecolor='white'); plt.close(fig)

def facility_plot(results,cohort,daily,fid,families,destination,title,information_sets=None):
    information_sets=information_sets or ['CNA-only','Expanded']
    f=cohort.loc[cohort.provider_id.eq(fid)].iloc[0]
    frame=daily.loc[daily.facility.eq(fid)&daily.family.isin(families)&daily.information_set.isin(information_sets)]
    lo=min(frame.actual.min(),frame.prediction.min()); hi=max(frame.actual.max(),frame.prediction.max())
    padding=max((hi-lo)*.06,3.)
    fig,axes=plt.subplots(3,1,figsize=(11,8.2),sharey=True)
    for ax,period in zip(axes,['Training','Validation','Q4']):
        g=frame.loc[frame.period.eq(period)]
        actual=g[['date','actual']].drop_duplicates('date').sort_values('date')
        ax.plot(actual.date,actual.actual,color='#203645',lw=1.6,label='Actual',zorder=5)
        for family in families:
            for info,style in [('CNA-only','--'),('Expanded','-')]:
                if info not in information_sets: continue
                part=g.loc[g.family.eq(family)&g.information_set.eq(info)].sort_values('date')
                ax.plot(part.date,part.prediction,color=COLORS[family],ls=style,lw=1.15,label=f'{family}, {info}')
        ax.set_ylim(lo-padding,hi+padding); ax.tick_params(labelsize=13)
        ax.set_ylabel('CNA minutes per\nresident-day',fontsize=13)
        ax.set_xlabel('2024 target date',fontsize=13)
        ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        ax.grid(alpha=.18)
        note={'Training':'Jan-Jun fitted H1 (in-sample)','Validation':'Jul-Sep H1 from Jan-Jun fit (tuning period)','Q4':'Oct 3-Dec 29 H1, frozen Jan-Sep refit'}[period]
        ax.set_title(f'{fid} | {f.size_group} | {note}',loc='left',fontsize=13)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.96),fontsize=13)
    fig.suptitle(title,fontsize=15,y=.998)
    fig.tight_layout(h_pad=1.5,rect=[0,0,1,.885]); save(fig,destination)

def build(results):
    cohort=pd.read_csv(results/'diagnostics/cohort.csv',dtype={'provider_id':str})
    points=pd.read_csv(results/'metrics/common_targets_horizon.csv')
    paired=pd.read_csv(results/'metrics/paired_information_gain.csv',dtype={'facility':str})
    selections=json.loads((results/'selection/selected_models.json').read_text())
    figdir=results/'figures'
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),layout='constrained')
    for ax,metric,title in zip(axes,['mae','mape'],['Mean absolute error','MAPE, actual > 1 only']):
        for family in FAMILIES:
            for info,style in [('CNA-only','--'),('Expanded','-')]:
                g=points.loc[points.family.eq(family)&points.information_set.eq(info)].sort_values('horizon')
                ax.plot(g.horizon,g[metric],marker='o',ls=style,lw=2,color=COLORS[family])
        ax.set_xticks([1,2,3],['H1','H2','H3']); ax.grid(alpha=.2)
        ax.set_ylabel('CNA minutes per resident-day' if metric=='mae' else 'Percent',fontsize=11)
        ax.set_title(title,loc='left',fontsize=13); ax.tick_params(labelsize=11)
    handles=[Line2D([0],[0],color=COLORS[f],lw=2,label=f) for f in FAMILIES]
    handles += [Line2D([0],[0],color='#354955',ls=style,label=info) for info,style in [('CNA-only','--'),('Expanded','-')]]
    fig.legend(handles=handles,ncol=6,loc='upper center',bbox_to_anchor=(.5,1.12),fontsize=11)
    fig.suptitle('The new models are compared at the same horizons and target dates',fontsize=15,y=1.2)
    save(fig,figdir/'01_point_forecast_comparison.png')
    for h in [1,2,3]:
        tab=paired.loc[paired.horizon.eq(h)].pivot(index='facility',columns='family',values='improvement_cna_minus_expanded').reindex(index=cohort.provider_id,columns=FAMILIES)
        limit=max(float(np.abs(tab.to_numpy()).max()),.01)
        fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
        im=ax.imshow(tab,cmap='BrBG',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(4),FAMILIES,fontsize=12)
        ax.set_yticks(range(15),[f'{r.provider_id}  {r.size_group}' for r in cohort.itertuples()],fontsize=10)
        for r in range(15):
            for c in range(4):
                value=tab.iloc[r,c]; ax.text(c,r,f'{value:+.2f}',ha='center',va='center',fontsize=12,color='white' if abs(value)>.6*limit else '#263b47')
        for split in [4.5,9.5]: ax.axhline(split,color='white',lw=2)
        ax.set_title(f'H{h}: where the expanded candidate pool helps or hurts\nPositive = lower MAE with expanded histories',loc='left',fontsize=14,pad=14)
        fig.colorbar(im,ax=ax,label='CNA-only MAE minus Expanded MAE (minutes per resident-day)',shrink=.8)
        save(fig,figdir/f'02_h{h}_information_gain.png')
    dev=pd.concat([pd.read_csv(path,dtype={'facility':str},parse_dates=['date']) for path in sorted((results/'diagnostics').glob('*_development_predictions.csv'))],ignore_index=True)
    pred=pd.read_csv(results/'predictions/q4_daily_predictions.csv',dtype={'facility':str},parse_dates=['date'])
    q4=pred.loc[pred.horizon.eq(1)&pred.information_set.ne('Baseline')&pred.date.between('2024-10-03','2024-12-29')].copy(); q4['period']='Q4'
    daily=pd.concat([dev,q4],ignore_index=True)
    for fid in cohort.provider_id:
        for group,families in [('statistical',['ARX','SARIMAX']),('nonlinear',['RF','MLP'])]:
            facility_plot(results,cohort,daily,fid,families,figdir/'appendix'/f'{fid}_{group}.png',f'{fid}: CNA-only versus expanded-history models')
    h1=paired.loc[paired.horizon.eq(1)].sort_values('improvement_cna_minus_expanded')
    examples=[]
    rf_best=h1.loc[h1.family.eq('RF')].iloc[-1]
    for kind,row in [('largest_improvement',h1.iloc[-1]),('largest_deterioration',h1.iloc[0]),('rf_example',rf_best)]:
        fid,family=row.facility,row.family
        filename=f'03_{kind}_{fid}_{family}.png'
        gain=float(row.improvement_cna_minus_expanded)
        message='largest observed improvement' if kind=='largest_improvement' else 'largest observed RF improvement' if kind=='rf_example' else 'largest observed deterioration' if gain<0 else 'smallest observed improvement'
        facility_plot(results,cohort,daily,fid,[family],figdir/filename,f'{fid}, {family}: {message} at H1')
        examples.append(dict(kind=kind,facility=fid,family=family,gain=gain,cna_mae=float(row['CNA-only']),expanded_mae=float(row.Expanded),figure=filename))
    source_rows=[]
    for record in selections:
        for name in record['feature_names']:
            # Prefixes can contain underscores, so use the saved dictionary as the source of truth.
            source_rows.append(dict(facility=record['facility'],family=record['family'],information_set=record['information_set'],feature=name))
    dictionary=pd.read_csv(results/'diagnostics/candidate_feature_dictionary.csv')
    source_table=pd.DataFrame(source_rows).merge(dictionary[['feature','source']],on='feature',validate='many_to_one')
    source_table.to_csv(results/'diagnostics/selected_features_long.csv',index=False)
    counts=source_table.loc[source_table.information_set.eq('Expanded')].groupby(['family','source']).size().unstack(fill_value=0).reindex(FAMILIES)
    counts.to_csv(results/'metrics/expanded_selected_feature_counts.csv')
    intervals=pd.read_csv(results/'metrics/interval_overall.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for family in FAMILIES:
        g=intervals.loc[intervals.family.eq(family)&intervals.information_set.eq('Expanded')].sort_values('level')
        axes[0].plot(g.level*100,g.coverage*100,'o-',color=COLORS[family],label=family)
        axes[1].plot(g.level*100,g.mean_width,'o-',color=COLORS[family],label=family)
    axes[0].plot([80,95],[80,95],'--',color='#79858b',label='Nominal level')
    for ax in axes:
        ax.set_xlabel('Nominal interval level (%)',fontsize=11); ax.set_xticks([80,90,95]); ax.grid(alpha=.2); ax.legend(fontsize=10)
    axes[0].set_ylabel('Observed coverage (%)'); axes[1].set_ylabel('Mean width (CNA minutes per resident-day)')
    axes[0].set_title('Check coverage, do not assume it',loc='left',fontsize=13)
    axes[1].set_title('Higher coverage usually needs wider intervals',loc='left',fontsize=13)
    fig.suptitle('Intervals use October residuals and later November-December targets',fontsize=14)
    save(fig,figdir/'04_interval_coverage_and_width.png')
    (results/'diagnostics/report_examples.json').write_text(json.dumps(examples,indent=2))
    from week11_report_diagnostics import build as build_diagnostics
    build_diagnostics(results)
    print('Built Week 11 main figures and 30 facility appendix plots from saved results.',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('results',type=Path); a=p.parse_args(); build(a.results)
