"""Diagnostic figures from replayed development predictions and frozen Q4 outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from run_week10_5 import MODELS, LABEL

COLORS = dict(zip(MODELS, ['#999999','#c39838','#16746d','#7a50a0','#1e6fbd','#dc6838','#aa5787','#359451','#c28a1a','#634ea5','#d13142']))
GROUPS = {'statistical':['Persistence','Seasonal naive (7-day)','AutoReg','SARIMA'],
          'linear_and_kernel':['AutoReg','Ridge','Lasso','SVR'],
          'trees':['AutoReg','Decision Tree','Random Forest','Gradient Boosting'],
          'neural':['AutoReg','Random Forest','MLP']}

def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def heatmap(ax, table, facilities, title, vmax, models=MODELS):
    values = table.reindex(index=facilities.provider_id, columns=models).to_numpy()
    im = ax.imshow(values, cmap='YlGnBu', vmin=0, vmax=vmax, aspect='auto')
    ax.set_xticks(range(len(models)), [LABEL[m] for m in models], rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(facilities)), [f'{r.provider_id}  {r.size_group}' for r in facilities.itertuples()], fontsize=9)
    for r in range(len(facilities)):
        for c in range(len(models)):
            ax.text(c,r,f'{values[r,c]:.2f}',ha='center',va='center',fontsize=7.7,color='white' if values[r,c]>.56*vmax else '#203747')
    for split in [4.5,9.5]: ax.axhline(split,color='white',lw=2)
    ax.set_title(title, fontsize=12, loc='left', pad=14)
    return im

def trajectory(path, facility, daily, models, subtitle):
    frame = daily.loc[daily.facility.eq(facility.provider_id)]
    actual = frame[['date','actual']].drop_duplicates('date')
    lo = min(actual.actual.min(), frame.loc[frame.model.isin(models),'prediction'].min())
    hi = max(actual.actual.max(), frame.loc[frame.model.isin(models),'prediction'].max())
    pad = max((hi-lo)*.08,3)
    fig, axes = plt.subplots(3,1,figsize=(11,9),sharey=True)
    for ax, period in zip(axes,['Training','Validation','Q4']):
        d = frame.loc[frame.period.eq(period)]
        a = d[['date','actual']].drop_duplicates('date').sort_values('date')
        ax.plot(a.date,a.actual,color='#172f40',lw=1.7,label='Actual',zorder=5)
        for name in models:
            part = d.loc[d.model.eq(name)].sort_values('date')
            ax.plot(part.date,part.prediction,color=COLORS[name],lw=1.1,alpha=.87,label=LABEL[name])
        ax.set_ylim(lo-pad,hi+pad)
        ax.set_ylabel('CNA minutes per\nresident-day',fontsize=14)
        ax.tick_params(labelsize=14)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        ax.xaxis.set_minor_locator(mdates.DayLocator(interval=14))
        ax.grid(alpha=.18)
        note = {'Training':'Jan-Jun initial fit; fitted H1 (in-sample)',
                'Validation':'Jul-Sep rolling H1; Jan-Jun parameters (tuning period)',
                'Q4':'Oct 1-Dec 22 saved rolling H1; Jan-Sep final refit'}[period]
        ax.set_title(f'{facility.provider_id} | {facility.size_group} | {note}',loc='left',fontsize=13)
        ax.set_xlabel('2024 target date',fontsize=14)
    fig.suptitle(subtitle,fontsize=16,y=.99)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,fontsize=14,loc='upper center',bbox_to_anchor=(.5,.955))
    fig.tight_layout(h_pad=2.5,rect=[0,0,1,.885])
    save(fig,path)

def create_figures(results, facilities, daily, metrics, q4, predictions):
    figdir = results/'figures'
    vmax = float(metrics.mae.max())
    fig, axes = plt.subplots(3,1,figsize=(13,18),layout='constrained')
    for ax, period in zip(axes,['Training','Validation','Q4']):
        table = metrics.loc[metrics.period.eq(period)].pivot(index='facility',columns='model',values='mae')
        subtitle={'Training':'Training: Jan 15-Jun 30, initial Jan-Jun fit (in-sample)',
                  'Validation':'Validation: Jul 1-Sep 30, same initial fit (used for tuning)',
                  'Q4':'Q4: Oct 10-Dec 22, saved forecasts from final Jan-Sep refit'}[period]
        im = heatmap(ax,table,facilities,subtitle,vmax)
        separate, saxs = plt.subplots(2,1,figsize=(9,12),layout='constrained')
        for sax, group in zip(saxs,[MODELS[:6],MODELS[6:]]):
            si = heatmap(sax,table,facilities,'',vmax,models=group)
            for text in sax.texts: text.set_fontsize(12)
            sax.tick_params(axis='y',labelsize=11)
            sax.tick_params(axis='x',labelsize=10)
        separate.suptitle(subtitle,fontsize=14)
        separate.colorbar(si,ax=saxs,label='Absolute H1 MAE (CNA minutes per resident-day)',shrink=.6)
        save(separate,figdir/f'01_{period.lower()}_h1_absolute_mae.png')
    fig.colorbar(im,ax=axes,label='Absolute H1 MAE (CNA minutes per resident-day)',shrink=.4)
    fig.suptitle('Training, validation and Q4 errors answer different questions',fontsize=16)
    save(fig,figdir/'01_matched_train_validation_q4_h1.png')
    hvmax = float(q4.loc[q4.horizon.isin([1,2,3])].mae.max())
    fig,axes=plt.subplots(3,1,figsize=(13,18),layout='constrained')
    for ax,h in zip(axes,[1,2,3]):
        table=q4.loc[q4.horizon.eq(h)].pivot(index='facility',columns='model',values='mae')
        im=heatmap(ax,table,facilities,f'Saved Q4 H{h}: same Oct 10-Dec 22 target dates',hvmax)
        if h > 1:
            separate, saxs = plt.subplots(2,1,figsize=(9,12),layout='constrained')
            for sax, group in zip(saxs,[MODELS[:6],MODELS[6:]]):
                si=heatmap(sax,table,facilities,'',hvmax,models=group)
                for text in sax.texts: text.set_fontsize(12)
                sax.tick_params(axis='y',labelsize=11)
                sax.tick_params(axis='x',labelsize=10)
            separate.suptitle(f'Saved Q4 H{h}: Oct 10-Dec 22 target dates',fontsize=14)
            separate.colorbar(si,ax=saxs,label='Absolute MAE (CNA minutes per resident-day)',shrink=.6)
            save(separate,figdir/f'02_q4_h{h}_absolute_mae.png')
    fig.colorbar(im,ax=axes,label='Absolute MAE (CNA minutes per resident-day)',shrink=.4)
    fig.suptitle('Compare H1 first, then H2 and H3',fontsize=16)
    save(fig,figdir/'02_q4_h1_h2_h3.png')
    aggregate=q4.groupby(['facility','model']).mae.mean().unstack()
    fig,axes=plt.subplots(2,1,figsize=(13,12),layout='constrained')
    im=heatmap(axes[0],aggregate,facilities,'Q4 H1-H10 aggregate: absolute MAE, not H1 alone',float(aggregate.max().max()))
    fig.colorbar(im,ax=axes[0],label='Absolute aggregate MAE',shrink=.6)
    gaps=aggregate.sub(aggregate.min(axis=1),axis=0)
    im=heatmap(axes[1],gaps,facilities,'Extra error relative to each row winner: zero is not a perfect forecast',float(gaps.max().max()))
    fig.colorbar(im,ax=axes[1],label='Extra aggregate MAE',shrink=.6)
    save(fig,figdir/'03_aggregate_absolute_and_gap.png')
    for suffix,tab,label,title in [('absolute',aggregate,'Absolute aggregate MAE','Q4 H1-H10 aggregate: not H1 alone'),
                                  ('gap',gaps,'Extra aggregate MAE','Zero gap means row winner, not zero forecast error')]:
        separate,saxs=plt.subplots(2,1,figsize=(9,12),layout='constrained')
        vmax_here=float(tab.max().max())
        for sax,group in zip(saxs,[MODELS[:6],MODELS[6:]]):
            si=heatmap(sax,tab,facilities,'',vmax_here,models=group)
            for text in sax.texts: text.set_fontsize(12)
            sax.tick_params(axis='y',labelsize=11)
            sax.tick_params(axis='x',labelsize=10)
        separate.suptitle(title,fontsize=14)
        separate.colorbar(si,ax=saxs,label=label,shrink=.6)
        save(separate,figdir/f'03_aggregate_{suffix}.png')
    for facility in facilities.itertuples():
        for group,models in GROUPS.items():
            trajectory(figdir/'appendix'/f'{facility.provider_id}_{group}.png',facility,daily,models,f'{facility.provider_id}: actual and one-step fitted/predicted staffing')
    pivot=metrics.pivot(index=['facility','model'],columns='period',values='mae')
    h1=metrics.loc[metrics.period.eq('Q4')].pivot(index='facility',columns='model',values='mae')
    winners=h1.idxmin(axis=1)
    ar_ids=winners[winners.eq('AutoReg')].index
    ar_id=max(ar_ids,key=lambda fid: h1.loc[fid].nsmallest(2).iloc[1]-h1.loc[fid,'AutoReg'])
    linear_id=(h1.AutoReg-h1[['Ridge','Lasso']].min(axis=1)).idxmax()
    nonlinear_ids=winners[winners.isin(['Random Forest','Gradient Boosting','Decision Tree','SVR','MLP'])].index
    nonlinear_id=max(nonlinear_ids,key=lambda fid:h1.loc[fid,'AutoReg']-h1.loc[fid,winners[fid]])
    tie_id=min(h1.index,key=lambda fid:h1.loc[fid].nsmallest(2).diff().iloc[1])
    over=pivot.loc[pivot.index.get_level_values('model').isin(['Decision Tree','Random Forest','Gradient Boosting','MLP'])]
    ratios=np.minimum(over.Validation/over.Training.clip(lower=.01),over.Q4/over.Training.clip(lower=.01))
    over_id,over_model=ratios.idxmax()
    descriptions=[('ar_winner',ar_id,'AutoReg','AR has the lowest saved Q4 H1 error here'),
                  ('regularized_linear',linear_id,h1.loc[linear_id,['Ridge','Lasso']].idxmin(),'A regularized linear model improves on AR here'),
                  ('nonlinear',nonlinear_id,winners[nonlinear_id],'A nonlinear model improves on AR here'),
                  ('near_tie',tie_id,winners[tie_id],'The two lowest Q4 H1 errors are almost tied'),
                  ('training_gap',over_id,over_model,'A good training fit does not guarantee future accuracy')]
    cases=[]
    for number,(kind,fid,focal,title) in enumerate(descriptions,start=4):
        facility=facilities.loc[facilities.provider_id.eq(fid)].iloc[0]
        runnerup=h1.loc[fid].sort_values().index[1]
        if kind in ['regularized_linear','near_tie']:
            candidates=['AutoReg',focal,'Ridge','Lasso','SVR']
        elif kind=='training_gap':
            candidates=['AutoReg',focal,winners[fid],'Random Forest','MLP']
        else:
            candidates=['AutoReg',focal,runnerup,'Random Forest','MLP','Persistence']
        chosen=list(dict.fromkeys(candidates))
        chosen=chosen[:5]
        filename=f'{number:02d}_{kind}_{fid}.png'
        trajectory(figdir/filename,facility,daily,chosen,f'{fid}: {title}')
        case=dict(kind=kind,facility=fid,focal_model=focal,models=chosen,title=title,figure=filename)
        cases.append(case)
    # The same origin and targets make the two forecast modes directly visible.
    fid=ar_id
    origin=pd.Timestamp('2024-11-01')
    targetdates=pd.date_range(origin+pd.Timedelta(days=1),periods=10)
    fixed=predictions.loc[predictions.facility.eq(fid)&predictions.model.eq('AutoReg')&predictions.forecast_origin.eq(origin)].sort_values('date')
    rolling=predictions.loc[predictions.facility.eq(fid)&predictions.model.eq('AutoReg')&predictions.horizon.eq(1)&predictions.date.isin(targetdates)].sort_values('date')
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,sharey=True,layout='constrained')
    for ax,d,title in [(axes[0],rolling,'Daily H1: each new actual enters the next day\'s input'),(axes[1],fixed,'Fixed origin Nov 1: H2-H10 use earlier predictions, not future actuals')]:
        ax.plot(d.date,d.actual,'o-',color='#172f40',label='Actual future')
        ax.plot(d.date,d.prediction,'o-',color=COLORS['AutoReg'],label='AR(p) forecast')
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_ylabel('CNA minutes per resident-day',fontsize=9)
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        ax.set_xlabel('2024 target date')
    fig.suptitle(f'{fid}: identical targets, different information available at each prediction',fontsize=13)
    save(fig,figdir/'09_daily_h1_vs_fixed_origin.png')
    return cases
