"""Step 8: summarize the one-time Apr-Jun 2026 test (reads step 7 outputs only).

Nothing here is used to choose or change a method. Produces:
  - test_main_table.csv: MAE/RMSE by method and horizon, with validation MAE and ranks;
  - test_groups.csv: MAE by size, ownership, star rating (home counts included);
  - test_local_global.csv: one-home vs all-homes gains with better/tie/worse counts
    (+-0.5 minutes) and a paired Wilcoxon p-value (supporting only; homes share days);
  - test_intervals.csv: coverage, width and interval score by method/level/horizon,
    and the number of homes whose own coverage is below the target level;
  - test_rules.csv: the three locked selection rules vs the best single method;
  - figures: interval coverage by group, validation vs test ranking.

Run: python3 "week 15/code/09_test_analysis.py"
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from common import ROOT, cohort_ids, cohort_meta

TEST = ROOT / 'week 15/visualizations/test'
VAL = ROOT / 'week 15/visualizations/validation'
FIG = ROOT / 'week 15/visualizations/figures'
TIE = 0.5
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def wmean(df, col, w='n'):
    return (df[col] * df[w]).sum() / df[w].sum()


def main():
    ids = cohort_ids()
    meta = cohort_meta(ids)
    fm = pd.read_csv(TEST / 'test_by_facility.csv.gz', dtype={'PROVNUM': str})
    pm = pd.read_csv(TEST / 'test_point_accuracy.csv')
    vm = pd.read_csv(VAL / 'validation_main_table.csv').set_index('method')

    # Main table with validation comparison.
    t = pm.pivot(index='method', columns='horizon', values=['MAE', 'RMSE'])
    t.columns = [f'test {m} H{h}' for m, h in t.columns]
    for h in (1, 3, 7):
        t[f'validation MAE H{h}'] = vm[f'MAE H{h}']
        t[f'test rank H{h}'] = t[f'test MAE H{h}'].rank().astype(int)
        t[f'validation rank H{h}'] = t[f'validation MAE H{h}'].rank().astype(int)
    rho = {h: float(spearmanr(t[f'validation MAE H{h}'], t[f'test MAE H{h}']).statistic) for h in (1, 3, 7)}
    t = t.reindex(vm.index)
    t.to_csv(TEST / 'test_main_table.csv')

    # Groups.
    d = fm.merge(meta, left_on='PROVNUM', right_index=True)
    rows = []
    for col in ('size_group', 'ownership', 'rating'):
        g = d.assign(ae=d.mae * d.n_pairs).groupby(['method', 'horizon', col])
        r = g.agg(homes=('PROVNUM', 'nunique'), ae=('ae', 'sum'), n=('n_pairs', 'sum')).reset_index()
        r['MAE'] = r.ae / r.n
        rows.append(r.drop(columns=['ae', 'n']).rename(columns={col: 'group'}).assign(grouping=col))
    pd.concat(rows).to_csv(TEST / 'test_groups.csv', index=False)

    # One-home vs all-homes.
    lg = []
    for fam in ('Ridge', 'RF', 'MLP', 'LSTM'):
        for scope in ('Global shared scaling', 'Global per-home scaling'):
            for h in (1, 3, 7):
                a = fm[(fm.method == f'{fam} | Local') & (fm.horizon == h)].set_index('PROVNUM').mae
                b = fm[(fm.method == f'{fam} | {scope}') & (fm.horizon == h)].set_index('PROVNUM').mae
                gain = (a - b).dropna()
                lg.append({'family': fam, 'scope': scope, 'horizon': h, 'homes': len(gain),
                           'mean_gain': gain.mean(), 'median_gain': gain.median(),
                           'better': int((gain > TIE).sum()), 'near_tie': int(gain.abs().le(TIE).sum()),
                           'worse': int((gain < -TIE).sum()), 'wilcoxon_p': float(wilcoxon(gain).pvalue)})
    pd.DataFrame(lg).to_csv(TEST / 'test_local_global.csv', index=False)

    # Intervals.
    iv = pd.read_csv(TEST / 'test_intervals_by_facility.csv.gz', dtype={'PROVNUM': str})
    ip = (iv.groupby(['candidate', 'level', 'horizon'])
            .apply(lambda x: pd.Series({'homes': x.PROVNUM.nunique(), 'coverage': wmean(x, 'coverage'),
                                        'width': wmean(x, 'width'), 'interval_score': wmean(x, 'interval_score'),
                                        'homes_below_target': int((x.coverage < x.name[1] - 1e-9).sum()),
                                        'homes_below_target_by_10pts': int((x.coverage < x.name[1] - 0.10).sum())}),
                   include_groups=False).reset_index())
    ip.to_csv(TEST / 'test_intervals.csv', index=False)
    ig = iv.merge(meta, left_on='PROVNUM', right_index=True)
    gcov = []
    for col in ('size_group', 'ownership', 'rating'):
        r = (ig.groupby(['candidate', 'level', 'horizon', col])
               .apply(lambda x: pd.Series({'homes': x.PROVNUM.nunique(), 'coverage': wmean(x, 'coverage'),
                                           'width': wmean(x, 'width')}), include_groups=False).reset_index())
        gcov.append(r.rename(columns={col: 'group'}).assign(grouping=col))
    pd.concat(gcov).to_csv(TEST / 'test_interval_groups.csv', index=False)

    # Rules.
    rules = pd.read_csv(TEST / 'test_selection_rules.csv')
    best_single = pm.loc[pm.groupby('horizon').MAE.idxmin(), ['horizon', 'method', 'MAE']]
    rules.to_csv(TEST / 'test_rules.csv', index=False)

    # Figure: 90% coverage by size group for three methods.
    sel = ['RF | Global shared scaling', 'LSTM | Global shared scaling', 'Ridge | Global shared scaling']
    gc = pd.concat(gcov)
    gc = gc[(gc.level == 0.9) & gc.candidate.isin(sel)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, facecolor=SURFACE,
                             gridspec_kw={'width_ratios': [3, 3, 6]})
    order = {'size_group': ['<=100 beds', '101-120 beds', '>120 beds'],
             'ownership': ['For profit', 'Non profit', 'Government'],
             'rating': ['1 star', '2 star', '3 star', '4 star', '5 star', 'missing']}
    names = {'size_group': 'Size', 'ownership': 'Ownership', 'rating': 'Star rating'}
    colors = {1: '#86b6ef', 3: '#2a78d6', 7: '#104281'}
    for ax, col in zip(axes, ('size_group', 'ownership', 'rating')):
        ax.set_facecolor(SURFACE)
        x0 = gc[(gc.grouping == col) & (gc.candidate == 'RF | Global shared scaling')]
        groups = [g for g in order[col] if g in set(x0.group)]
        for k, h in enumerate((1, 3, 7)):
            s = x0[x0.horizon == h].set_index('group').reindex(groups)
            # Dots, not bars: the axis does not start at zero.
            ax.scatter(np.arange(len(groups)) + (k - 1) * 0.2, 100 * s.coverage, s=55, color=colors[h],
                       edgecolor=SURFACE, linewidth=1.5, label=f'{h} day{"s" * (h > 1)} ahead', zorder=4)
        n = s.homes.astype(int)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f'{g.replace("<=", "≤")}\n(n={n[g]})' for g in groups], fontsize=8.5, color=INK2)
        ax.axhline(90, color=INK, lw=1, ls='--', zorder=3)
        ax.set_ylim(70, 100)
        ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
        ax.tick_params(axis='y', colors=INK2, labelsize=9)
        ax.set_title(names[col], loc='left', fontsize=10.5, color=INK)
    axes[0].set_ylabel('Coverage (%)', fontsize=9, color=INK2)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=9, loc='upper right', ncol=3, bbox_to_anchor=(0.995, 0.86))
    fig.suptitle('Test (Apr–Jun 2026): coverage of the 90% prediction interval',
                 x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.text(0.01, 0.885, 'Pooled random forest. Dashed line: nominal 90%.',
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(FIG / '02_test_coverage_by_group.png', dpi=200, facecolor=SURFACE)
    plt.close(fig)

    summary = {'rank_correlation_validation_vs_test': rho,
               'best_single_method_on_test': best_single.to_dict('records')}
    (TEST / 'test_summary.json').write_text(json.dumps(summary, indent=2, default=float) + '\n')
    print(json.dumps(summary, indent=1, default=float))
    print(pd.DataFrame(lg).round(3).to_string(index=False))
    print(ip[(ip.level == 0.9)].round(3).to_string(index=False))
    print(rules.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
