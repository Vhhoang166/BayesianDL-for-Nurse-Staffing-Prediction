"""Additional Week 11 diagnostics from saved predictions only; never loads models."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
FAMILIES = ['ARX', 'SARIMAX', 'RF', 'MLP']
PERIODS = ['Training', 'Validation', 'Q4']
INPUTS = ['CNA-only', 'Expanded']

def load_daily(results):
    dev = pd.concat([pd.read_csv(p, dtype={'facility': str}, parse_dates=['date'])
                     for p in sorted((results/'diagnostics').glob('*_development_predictions.csv'))], ignore_index=True)
    pred = pd.read_csv(results/'predictions/q4_daily_predictions.csv', dtype={'facility': str}, parse_dates=['date'])
    q4 = pred.loc[pred.horizon.eq(1) & pred.information_set.isin(INPUTS)
                  & pred.date.between('2024-10-03', '2024-12-29')].copy()
    q4['period'] = 'Q4'
    return pd.concat([dev, q4], ignore_index=True)

def period_metrics(daily):
    rows=[]
    for keys, g in daily.groupby(['facility','family','information_set','period']):
        e = g.prediction - g.actual
        rows.append(dict(zip(['facility','family','information_set','period'],keys),
                         n=len(g),mae=float(e.abs().mean()),rmse=float(np.sqrt((e**2).mean())),
                         bias=float(e.mean()),actual_mean=float(g.actual.mean()),
                         predicted_mean=float(g.prediction.mean()),actual_std=float(g.actual.std(ddof=0)),
                         start=g.date.min().date().isoformat(),end=g.date.max().date().isoformat()))
    return pd.DataFrame(rows)

def build(results):
    from week11_plots import COLORS, save, facility_plot, plt, mdates
    cohort = pd.read_csv(results/'diagnostics/cohort.csv', dtype={'provider_id':str})
    daily = load_daily(results)
    metrics = period_metrics(daily)
    metrics.to_csv(results/'diagnostics/h1_period_metrics.csv', index=False)
    figdir = results/'figures'
    for example in json.loads((results/'diagnostics/report_examples.json').read_text()):
        fid,family=example['facility'],example['family']
        facility_plot(results,cohort,daily,fid,[family],figdir/example['figure'],
                      f'{fid}, {family}: CNA-only and expanded across the three periods')
    cols = [(info,family) for info in INPUTS for family in FAMILIES]
    vmax = float(metrics.mae.max())
    for period in PERIODS:
        tab = metrics.loc[metrics.period.eq(period)].pivot(index='facility',columns=['information_set','family'],values='mae')
        tab = tab.reindex(index=cohort.provider_id,columns=pd.MultiIndex.from_tuples(cols))
        fig,ax=plt.subplots(figsize=(11.4,7.1),layout='constrained')
        im=ax.imshow(tab,aspect='auto',cmap='YlOrRd',vmin=0,vmax=vmax)
        ax.set_xticks(range(8),[family for info,family in cols],fontsize=11)
        ax.set_yticks(range(len(cohort)),[f'{r.provider_id} | {r.size_group}' for r in cohort.itertuples()],fontsize=10)
        ax.axvline(3.5,color='#172c3b',lw=2)
        for split in [4.5,9.5]: ax.axhline(split,color='#fff',lw=2)
        for r in range(len(tab)):
            for c in range(8):
                value=tab.iloc[r,c]
                ax.text(c,r,f'{value:.2f}',ha='center',va='center',fontsize=10,
                        color='white' if value>.59*vmax else '#172c3b')
        ax.text(.25,1.025,'CNA-only',ha='center',transform=ax.transAxes,fontsize=12,fontweight='bold')
        ax.text(.75,1.025,'Expanded search',ha='center',transform=ax.transAxes,fontsize=12,fontweight='bold')
        notes={'Training':'Jan-Jun fitted values: low error here is not a forecast result',
               'Validation':'Jul-Sep predictions: the period used to choose inputs and settings',
               'Q4':'Oct 3-Dec 29 forecasts: frozen models refit on Jan-Sep'}
        fig.suptitle(f'{period} H1 MAE | {notes[period]}',fontsize=13)
        fig.colorbar(im,ax=ax,shrink=.84,label='Absolute H1 MAE (CNA minutes per resident-day)')
        save(fig,figdir/f'05_h1_{period.lower()}_absolute_mae.png')
    comparisons=[]
    for fid in ['105250','105631']:
        filename=f'06_expanded_ARX_MLP_{fid}.png'
        facility_plot(results,cohort,daily,fid,['ARX','MLP'],figdir/filename,
                      f'{fid}: the expanded ARX-MLP ranking is not the same everywhere',information_sets=['Expanded'])
        comparisons.append(dict(facility=fid,figure=filename))
    intervals=pd.read_csv(results/'predictions/prediction_intervals.csv',dtype={'facility':str},parse_dates=['date'])
    # A post hoc illustration of local undercoverage, not a new model choice.
    eligible=intervals.loc[intervals.information_set.eq('Expanded')&intervals.family.isin(['RF','MLP'])
                           &intervals.horizon.eq(1)&np.isclose(intervals.level,.9)]
    coverage=eligible.groupby(['facility','family']).covered.mean().reset_index()
    chosen=coverage.sort_values(['covered','facility','family']).iloc[0]
    band=eligible.loc[eligible.facility.eq(chosen.facility)&eligible.family.eq(chosen.family)].sort_values('date')
    n=len(band); covered=int(band.covered.sum())
    size=cohort.set_index('provider_id').loc[chosen.facility,'size_group']
    fig,ax=plt.subplots(figsize=(11,4.7),layout='constrained')
    ax.fill_between(band.date,band.lower,band.upper,color=COLORS[chosen.family],alpha=.18,label='Nominal 90% interval')
    ax.plot(band.date,band.prediction,color=COLORS[chosen.family],lw=1.7,label='H1 point prediction')
    ax.plot(band.date,band.actual,color='#203645',lw=1.7,label='Actual')
    ax.scatter(band.loc[~band.covered,'date'],band.loc[~band.covered,'actual'],color='#ad2634',s=25,label='Outside interval',zorder=5)
    ax.set_title(f'{chosen.facility} | {size} | Expanded {chosen.family} H1\nA pooled coverage near 92% can still hide local misses: {covered}/{n} days covered ({covered/n:.1%})',loc='left',fontsize=13)
    ax.set_ylabel('CNA minutes per resident-day',fontsize=12)
    ax.set_xlabel('Assessment target date, Nov 3-Dec 29, 2024',fontsize=12)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.tick_params(labelsize=11); ax.grid(alpha=.18);ax.legend(ncol=2,fontsize=10)
    save(fig,figdir/'07_facility_90_percent_interval.png')
    metadata=dict(comparisons=comparisons,heatmap_vmin=0,heatmap_vmax=vmax,
                  band=dict(facility=str(chosen.facility),family=chosen.family,information_set='Expanded',horizon=1,level=.9,
                            n=n,covered=covered,coverage=covered/n,mean_width=float(band.width.mean()),mis=float(band.interval_score.mean()),
                            selection='Lowest observed H1 90% coverage among the 30 expanded RF/MLP facility results; ties sorted by facility and family.',
                            figure='07_facility_90_percent_interval.png'))
    (results/'diagnostics/report_diagnostics.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Built 360 period H1 metrics, three matched-scale heatmaps, two ARX-MLP cases and one saved-interval band. No models loaded.')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);build(p.parse_args().results)
