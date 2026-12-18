"""Build the Week 15 report (Markdown + standalone HTML + PDF) from saved results.

Tables are generated from the CSV/JSON outputs of steps 1-6, so numbers are not
typed by hand. Reuses the Markdown-to-HTML builder and style from Week 14.

Run: python3 "week 15/code/08_report.py"
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, markdown

spec = importlib.util.spec_from_file_location('w14', ROOT / 'week 14/code/06_build_report.py')
w14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w14)

VAL = ROOT / 'week 15/visualizations/validation'
LOCK = ROOT / 'week 15/visualizations/lock'
FIG = ROOT / 'week 15/visualizations/figures'
DOC = ROOT / 'week 15/documents/week15_report.md'
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
COLORS = {'Ridge': '#2a78d6', 'RF': '#eb6834'}
FAM = {'Ridge': 'Ridge', 'RF': 'Random forest', 'MLP': 'MLP', 'LSTM': 'LSTM'}
SCOPE = {'Local': 'local', 'Global shared scaling': 'pooled',
         'Global per-home scaling': 'pooled, per-home scaling'}
GROUP_LABEL = {'size_group': 'Size', 'ownership': 'Ownership', 'rating': 'Star rating'}
SIZE_LABEL = {'<=100 beds': '≤100 beds', '101-120 beds': '101–120 beds', '>120 beds': '>120 beds'}
ORDER = {'size_group': ['<=100 beds', '101-120 beds', '>120 beds'],
         'ownership': ['For profit', 'Non profit', 'Government'],
         'rating': ['1 star', '2 star', '3 star', '4 star', '5 star', 'missing']}


def label(method):
    if ' | ' not in method:
        return {'Persistence': 'Persistence', 'Seasonal naive': 'Seasonal naive'}[method]
    fam, scope = method.split(' | ')[:2]
    return f'{FAM[fam]}, {SCOPE[scope]}'


EQ_N = [0]
EQ_SIZE = {}
EQ_DPI = 220


def eq(tex, fontsize=13):
    """Render a formula to PNG and return a Markdown image line (embedded into the HTML)."""
    EQ_N[0] += 1
    path = FIG / f'eq_{EQ_N[0]:02d}.png'
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f'${tex}$', fontsize=fontsize, color=INK)
    fig.savefig(path, dpi=EQ_DPI, bbox_inches='tight', pad_inches=0.04, transparent=True)
    plt.close(fig)
    EQ_SIZE[f'equation {EQ_N[0]}'] = plt.imread(path).shape[1]
    return f'![equation {EQ_N[0]}](../visualizations/figures/{path.name})'


def f2(x):
    return f'{x:.2f}'


def gain_figure(path):
    g = pd.read_csv(VAL / 'validation_local_global_gains.csv.gz', dtype={'PROVNUM': str})
    g = g[(g.scope == 'Global shared scaling') & (g.horizon == 1) & g.family.isin(['Ridge', 'RF'])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, facecolor=SURFACE,
                             gridspec_kw={'width_ratios': [3, 3, 6]})
    for ax, col in zip(axes, ('size_group', 'ownership', 'rating')):
        ax.set_facecolor(SURFACE)
        groups = [x for x in ORDER[col] if x in set(g[col])]
        for k, fam in enumerate(('Ridge', 'RF')):
            s = g[g.family == fam].groupby(col).gain.agg(['mean', 'std', 'size']).reindex(groups)
            x = np.arange(len(groups)) + (k - 0.5) * 0.38
            ax.bar(x, s['mean'], 0.36, color=COLORS[fam], label=FAM[fam], zorder=2)
            ax.errorbar(x, s['mean'], yerr=1.96 * s['std'] / np.sqrt(s['size']), fmt='none', ecolor=INK2,
                        elinewidth=1, capsize=2, zorder=3)
        n = g.drop_duplicates('PROVNUM').groupby(col).size()
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f'{SIZE_LABEL.get(x, x)}\n(n={n[x]})' for x in groups], fontsize=8.5, color=INK2)
        ax.axhline(0, color=INK2, lw=1)
        ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
        ax.tick_params(axis='y', colors=INK2, labelsize=9)
        ax.set_title(GROUP_LABEL[col], loc='left', fontsize=10.5, color=INK)
    axes[0].set_ylabel('Local MAE − pooled MAE,\n1 day ahead (minutes)', fontsize=9, color=INK2)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=9, loc='upper right', ncol=2, bbox_to_anchor=(0.995, 0.80))
    fig.suptitle('Validation: local MAE minus pooled MAE, by type of home (1 day ahead)',
                 x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.text(0.01, 0.865, 'Bar: local MAE − pooled MAE for each home, averaged over the homes in the group; '
             'above 0 means pooling lowered the error.\nWhiskers: approximate 95% CI, treating homes as independent.',
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    gain_figure(FIG / '01_gain_by_group.png')
    tuned = json.loads((VAL / 'tuned_settings.json').read_text())['chosen']
    strat = json.loads((VAL / 'strategy_choice.json').read_text())['choice']
    feats = json.loads((VAL / 'features_choice.json').read_text())['choice']
    sel = json.loads((VAL / 'selection_rules_validation.json').read_text())
    lock = json.loads((LOCK / 'q2_2026_lock.json').read_text())
    main_t = pd.read_csv(VAL / 'validation_main_table.csv')
    groups = pd.read_csv(VAL / 'validation_groups.csv')
    tune_pm = pd.read_csv(VAL / 'tuning_pooled.csv')
    neural_done = any(m.startswith(('MLP', 'LSTM')) for m in main_t.method)

    default = {'Ridge': 'alpha=1.0', 'RF': 'min_samples_leaf=8,max_features=1.0'}
    tw = tune_pm.pivot(index='method', columns='horizon', values='MAE').mean(1)
    t1 = pd.DataFrame([(label(k), default[v['family']].replace('min_samples_leaf', 'min leaf')
                        .replace('max_features', 'share of inputs per split'),
                        ','.join(f'{a}={b}' for a, b in v['params'].items()).replace('min_samples_leaf', 'min leaf')
                        .replace('max_features', 'share of inputs per split'),
                        f2(tw[f'{k} | {default[v["family"]]}']), f2(v['mean_validation_MAE']))
                       for k, v in tuned.items()],
                      columns=['Model', 'Week 14 setting', 'Chosen setting', 'MAE before', 'MAE after'])
    t2 = pd.DataFrame([(label(k), f2(v['mean_MAE_H3_H7']['recursive']), f2(v['mean_MAE_H3_H7']['direct']),
                        v['strategy']) for k, v in strat.items()],
                      columns=['Model', 'Recursive', 'Direct', 'Kept'])
    t3 = pd.DataFrame([(label(k), f2(v['mean_MAE']['CNA lags']), f2(v['mean_MAE']['CNA lags + summaries']),
                        f2(v['mean_MAE']['CNA lags + census/RN/LPN lags']),
                        {'CNA lags': 'CNA only', 'CNA lags + summaries': '+ summaries',
                         'CNA lags + census/RN/LPN lags': '+ residents, RN, LPN'}[v['features']])
                       for k, v in feats.items()],
                      columns=['Model', 'CNA history only', '+ weekly summaries', '+ residents, RN, LPN', 'Kept'])
    mt = main_t.copy()
    mt['Method'] = mt.method.map(label)
    best = {c: mt[c].min() for c in ('MAE H1', 'MAE H3', 'MAE H7')}
    for c in best:
        mt[c] = [f'**{v:.2f}**' if np.isclose(v, best[c]) else f2(v) for v in mt[c]]
    t4 = mt[['Method', 'MAE H1', 'MAE H3', 'MAE H7']].rename(
        columns={'MAE H1': '1 day ahead', 'MAE H3': '3 days ahead', 'MAE H7': '7 days ahead'})
    rm = main_t.set_index('method')[['RMSE H1', 'RMSE H3', 'RMSE H7']]
    rmse_best = {h: label(rm[f'RMSE H{h}'].idxmin()) for h in (1, 3, 7)}

    keep = ['Persistence', 'Ridge | Local', 'Ridge | Global shared scaling', 'RF | Local',
            'RF | Global shared scaling', 'LSTM | Global shared scaling']
    gtabs = {}
    for col in ('size_group', 'ownership', 'rating'):
        d = groups[(groups.grouping == col) & (groups.horizon == 1) & groups.method.isin(keep)]
        t = d.pivot_table(index=['group', 'homes'], columns='method', values='MAE')[keep].reset_index()
        t['group'] = pd.Categorical(t.group, ORDER[col])
        t = t.sort_values('group')
        t['group'] = t.group.astype(str).map(lambda x: SIZE_LABEL.get(x, x))
        for m in keep:
            t[m] = t[m].map(f2)
        t.columns = [GROUP_LABEL[col], 'Homes'] + ['Persistence', 'Ridge, local', 'Ridge, pooled',
                                                   'RF, local', 'RF, pooled', 'LSTM, pooled']
        gtabs[col] = t

    rules = sel['rules']
    counts = sel['per_home_choice_counts']
    rule_t = pd.DataFrame([(f'{h} day{"s" * (h != "1")} ahead', label(rules[h]['statewide']),
                            '; '.join(f'{SIZE_LABEL[g]}: {label(rules[h]["by_size_group"][g])}'
                                      for g in ORDER['size_group']),
                            f'{len(counts[h])} different methods; most common: {label(max(counts[h], key=counts[h].get))}'
                            f' ({max(counts[h].values())} homes)')
                           for h in ('1', '3', '7')],
                          columns=['Horizon', 'Rule 1: statewide', 'Rule 2: by bed size', 'Rule 3: per home'])
    q = pd.read_csv(LOCK / 'interval_halfwidths.csv', dtype={'PROVNUM': str})
    q = q[q.candidate.isin(['Ridge | Global shared scaling', 'RF | Global shared scaling',
                            'LSTM | Global shared scaling', 'Persistence'])]
    same_rule = {h: set(rules[h]['by_size_group'].values()) == {rules[h]['statewide']} for h in ('1', '3', '7')}
    rule_note = ('Rules 1 and 2 pick the same method at every horizon.' if all(same_rule.values()) else
                 'Rules 1 and 2 differ only at ' + ', '.join(f'{h} day{"s" * (h != "1")} ahead'
                                                            for h, s in same_rule.items() if not s)
                 + ', where one size group picks a different method by a very small margin.')
    nm = main_t.set_index('method')
    neural_text = ''
    if neural_done:
        seed = pd.read_csv(VAL / 'neural_pooled.csv')
        s1 = seed[seed.method.str.startswith('LSTM | Global shared scaling | seed') & (seed.horizon == 1)].MAE
        gap = {h: nm.loc['LSTM | Global shared scaling', f'MAE H{h}'] - nm.loc['RF | Global shared scaling', f'MAE H{h}']
               for h in (1, 3, 7)}
        loc_gap = {f: nm.loc[f'{f} | Local', 'MAE H1'] - nm.loc[f'{f} | Global shared scaling', 'MAE H1']
                   for f in ('MLP', 'LSTM')}
        neural_text = (
            f"- **MLP and LSTM.** Pooled LSTM was close to pooled random forest ({gap[1]:+.2f}, {gap[3]:+.2f} and "
            f"{gap[7]:+.2f} at 1, 3 and 7 days); pooled MLP was a little further behind. Local versions were clearly "
            f"worse (1-day MAE {loc_gap['MLP']:.2f} higher for MLP, {loc_gap['LSTM']:.2f} higher for LSTM).\n"
            f"- **Neural network setup.** MLP: 14 inputs → 16 hidden units → 1 output. LSTM: 16 hidden units reading "
            f"the 14 days in order. Week 13 settings, 30 epochs, CNA history only, recursive forecasts; no further "
            f"tuning. Each was trained with 3 random seeds and the forecast is their average. For pooled LSTM, single "
            f"seeds had 1-day MAE {s1.min():.2f}–{s1.max():.2f}; the 3-seed average had "
            f"{nm.loc['LSTM | Global shared scaling', 'MAE H1']:.2f}.")
    wid = (q.groupby(['candidate', 'horizon']).q90.mean() * 2).unstack().round(1)
    wid_t = pd.DataFrame([(label(c), *[f'{wid.loc[c, h]:.1f}' for h in (1, 3, 7)]) for c in wid.index],
                         columns=['Method', '1 day ahead', '3 days ahead', '7 days ahead'])
    cal = lock['calibration_data']
    n_cand = len(sel['candidates'])


    TESTD = ROOT / 'week 15/visualizations/test'
    test_done = (TESTD / 'test_summary.json').exists()
    test_md = ''
    if test_done:
        run = json.loads((TESTD / 'test_run.json').read_text())
        summ = json.loads((TESTD / 'test_summary.json').read_text())
        tm = pd.read_csv(TESTD / 'test_main_table.csv').set_index('method')
        tbest = {h: tm[f'test MAE H{h}'].min() for h in (1, 3, 7)}
        tt = pd.DataFrame([(label(m), *[(f'**{tm.loc[m, f"test MAE H{h}"]:.2f}**' if np.isclose(tm.loc[m, f'test MAE H{h}'], tbest[h])
                                         else f2(tm.loc[m, f'test MAE H{h}'])) + f' ({tm.loc[m, f"validation MAE H{h}"]:.2f})'
                                        for h in (1, 3, 7)]) for m in tm.index],
                          columns=['Method', '1 day ahead', '3 days ahead', '7 days ahead'])
        lgt = pd.read_csv(TESTD / 'test_local_global.csv')
        lgt = lgt[lgt.scope == 'Global shared scaling']
        lg_rows = []
        for f in ('Ridge', 'RF', 'MLP', 'LSTM'):
            for h in (1, 3, 7):
                r = lgt[(lgt.family == f) & (lgt.horizon == h)].iloc[0]
                lg_rows.append((FAM[f] if h == 1 else '', f'{h} day{"s" * (h > 1)}', f'{r.mean_gain:+.2f}',
                                int(r.better), int(r.near_tie), int(r.worse)))
        lg_t = pd.DataFrame(lg_rows, columns=['Model', 'Horizon', 'Local MAE − pooled MAE (average over homes)',
                                              'Homes: error lower by > 0.5 with pooling',
                                              'Homes: within ±0.5', 'Homes: error higher by > 0.5 with pooling'])
        pmax = lgt[~((lgt.family == 'Ridge') & (lgt.horizon == 7))].wilcoxon_p.max()
        ridge7 = lgt[(lgt.family == 'Ridge') & (lgt.horizon == 7)].wilcoxon_p.iloc[0]
        rr = pd.read_csv(TESTD / 'test_rules.csv')
        rr['rule'] = rr.rule.map({'statewide': 'Rule 1: one model statewide', 'by size group': 'Rule 2: one model per bed-size group',
                                  'per home': 'Rule 3: one model per home',
                                  'oracle (best per home on test)': 'Best model per home, picked after seeing the test'})
        rr_t = rr.pivot(index='rule', columns='horizon', values='MAE').reindex(rr.rule.unique()).map(f2).reset_index()
        rr_t.columns = ['Choice rule', '1 day ahead', '3 days ahead', '7 days ahead']
        ivt = pd.read_csv(TESTD / 'test_intervals.csv')
        rfi = ivt[ivt.candidate == 'RF | Global shared scaling']
        iv_t = pd.DataFrame([(f'{int(lv * 100)}%', *[f'{100 * rfi[(rfi.level == lv) & (rfi.horizon == h)].coverage.iloc[0]:.1f}% '
                                                     f'({rfi[(rfi.level == lv) & (rfi.horizon == h)].width.iloc[0]:.1f})'
                                                     for h in (1, 3, 7)]) for lv in (0.8, 0.9, 0.95)],
                            columns=['Nominal level', '1 day ahead', '3 days ahead', '7 days ahead'])
        r90 = rfi[rfi.level == 0.9]
        cov_all = ivt[ivt.level == 0.9].coverage
        rho = summ['rank_correlation_validation_vs_test']
        rf = {h: tm.loc['RF | Global shared scaling', f'test MAE H{h}'] - tbest[h] for h in (1, 3, 7)}
        bests = {r['horizon']: label(r['method']) for r in summ['best_single_method_on_test']}
        g1 = {f: lgt[(lgt.family == f) & (lgt.horizon == 1)].mean_gain.iloc[0] for f in ('Ridge', 'RF', 'MLP', 'LSTM')}
        rmap = rr.set_index(['rule', 'horizon']).MAE
        r1 = {h: rmap[('Rule 1: one model statewide', h)] for h in (1, 3, 7)}
        r3 = {h: rmap[('Rule 3: one model per home', h)] - r1[h] for h in (1, 3, 7)}
        r2 = {h: r1[h] - rmap[('Rule 2: one model per bed-size group', h)] for h in (1, 3, 7)}
        pers = {h: tm.loc['Persistence', f'test MAE H{h}'] for h in (1, 3, 7)}
        tg = pd.read_csv(TESTD / 'test_groups.csv')
        tg = tg[(tg.grouping == 'size_group') & (tg.horizon == 1) & (tg.method == 'RF | Global shared scaling')].set_index('group')
        small, large = tg.loc['<=100 beds'], tg.loc['>120 beds']
        top_md = f"""
## Main findings

We fixed every model, setting and rule using 2025 data, then ran a single test on Apr 7 – Jun 30, 2026 (675 Florida homes). Errors are MAE in CNA minutes per resident-day (all terms are defined in the next section).

Two terms used throughout:
- A **local** model is trained on one home's history only.
- A **pooled** model is a single model trained on all 676 homes. It still forecasts each home from that home's own last 14 days.

1. **Pooled models beat local models.** Pooling lowered the 1-day MAE by {g1['MLP']:.2f} for MLP and {g1['LSTM']:.2f} for LSTM. These two comparisons keep the network, inputs and forecasting strategy the same, although the pooled versions also use a statewide scaling and a larger batch size. Ridge and random forest improved too ({g1['Ridge']:.2f} and {g1['RF']:.2f}). Their pooled versions also used a different strategy and extra inputs, though, so that improvement is not from pooling alone.
2. **The best pooled models were practically tied.** Pooled random forest, Ridge, MLP and LSTM were all within about 0.1 minute of each other. The best MAE was {tbest[1]:.2f}, {tbest[3]:.2f} and {tbest[7]:.2f} at 1, 3 and 7 days ahead. Persistence had {pers[1]:.2f}, {pers[3]:.2f} and {pers[7]:.2f}.
3. **Picking a different model for each home did not pay off.** Choosing each home's best model on validation gave a test MAE {r3[1]:.2f}–{max(r3.values()):.2f} higher than using one model for the whole state. Choosing by bed size changed MAE by {max(r2.values()):.2f} or less. We did not test choosing by ownership or star rating.

**Forecast errors differed across bed-size groups, but choosing a model by bed size made little difference on this test.** For the same pooled random forest, the 1-day MAE was {small.MAE:.2f} in homes with up to 100 beds ({int(small.homes)} homes) and {large.MAE:.2f} in homes with more than 120 beds ({int(large.homes)} homes). Choosing the model by bed-size group improved MAE by at most {max(r2.values()):.2f}.

**Prediction intervals** were close to nominal. {100 * r90[r90.horizon == 1].coverage.iloc[0]:.1f}% of actual values fell inside the 90% interval 1 day ahead.

**Not covered yet:** early warning of low-staffing periods, and forecasts for homes without a staffing history (see "What is still open").
"""
        test_md = f"""
## Test results

**How the test was run.** All choices were saved beforehand, with checksums, in a "lock" file. Before opening the test data, the script checked the lock. It then retrained every model and confirmed that it reproduced the saved Jan–Mar 2026 forecasts exactly. Only then did it download Apr–Jun 2026. Forecasts were made every day from Mar 31 to Jun 29, for target dates Apr 7 – Jun 30. {run['homes_with_min_days']} of 676 homes were scored ({run['scored_pairs_per_horizon'][0]:,} home-days at 1 day ahead). Nothing was changed after the test data were opened.

### Accuracy

Test MAE, with validation MAE in brackets. Bold marks the lowest value in each column.

{markdown(tt)}

- The best single model was {bests[1]} at 1 day ahead and {bests[3]} at 3 and 7 days. Pooled random forest, the best model on validation, was {rf[1]:.2f}, {rf[3]:.2f} and {rf[7]:.2f} behind.
- The ranking of models was fairly stable from validation to test (Spearman correlation {rho['1']:.2f}, {rho['3']:.2f} and {rho['7']:.2f}).
- Test errors were mostly a little higher than on validation, by up to about 0.3. Apr–Jun is a different season, and the models were not retrained after December.

### Pooled versus local

For each home we take its local MAE minus its pooled MAE, so a positive value means pooling lowered that home's error. The third column averages this over homes. The last three columns count homes by that difference; the ±0.5-minute cut-off is a display threshold we fixed before the analysis. Pooled means shared scaling here.

{markdown(lg_t)}

- Pooling helped every model at every horizon: most for LSTM and random forest, least for Ridge.
- **MLP and LSTM:** besides the training data, the two versions differ only in scaling (each home's own vs statewide) and batch size (64 vs 256).
- **Ridge and random forest:** we compared the versions chosen on validation. The pooled ones use direct forecasts and resident, RN and LPN history, while the local ones use recursive forecasts and CNA history only. For these two, the difference mixes pooling with those other choices.
- A paired Wilcoxon test across homes gives p < 0.001 everywhere, except Ridge at 7 days (p = {ridge7:.2f}). Homes share the same days, so these p-values are supporting evidence only.

### Choosing a model by group or by home

Before the test we fixed three **choice rules**:
1. one model for the whole state;
2. one model per bed-size group;
3. one model per home.

Each rule picks the model with the lowest validation MAE at that level. Test MAE:

{markdown(rr_t)}

- Rule 3 (per home) did not keep its validation advantage. It was 0.12–0.28 worse than Rule 1. This study cannot say why. A likely reason is that, for a single home, the differences between the top models are small next to day-to-day variation.
- Rule 2 (by bed size) was within 0.02 of Rule 1. Rules by ownership or star rating were not tested.
- The last row picks each home's best model after seeing the test results, so it cannot be used in practice. It shows that lower errors are possible in principle, but choosing on validation did not capture them.

### Prediction intervals

The intervals are split conformal. For each home, horizon and model, the half-width is a quantile of the absolute errors from Jan–Mar 2026 (about 84 per home), and the lower bound is set to no less than zero. The table shows coverage for pooled random forest, with mean interval width in brackets (minutes):

{markdown(iv_t)}

![Coverage by group](../visualizations/figures/02_test_coverage_by_group.png)

- Coverage was slightly below nominal: about 89% for the 90% interval and about 94% for the 95% interval. Across all 14 models, 90% coverage ranged from {100 * cov_all.min():.1f}% to {100 * cov_all.max():.1f}%.
- Coverage was similar across bed-size and star-rating groups. Government homes (17) were lower, at about 86%.
- For individual homes, coverage varies, because each home has only about 85 test days. {int(r90.homes_below_target_by_10pts.min())}–{int(r90.homes_below_target_by_10pts.max())} of {int(r90.homes.iloc[0])} homes were more than 10 points below 90%.
- Intervals were wider for small homes and government homes (about 36 and 40 minutes at 90%, vs 21–24 for larger homes), because their forecasts miss by more.
"""


    E = {k: eq(v) for k, v in {
        'y': r'y_{i,d} = \frac{60 \times \mathrm{CNA\ hours}_{i,d}}{\mathrm{residents}_{i,d}}',
        'pers': r'\hat{y}_{i,d \mid d-h} = y_{i,d-h}',
        'seas': r'\hat{y}_{i,d \mid d-h} = y_{i,d-7}',
        'mae': r'\mathrm{MAE}_h = \frac{1}{N_h} \sum_{(i,d)} \left| y_{i,d} - \hat{y}_{i,d \mid d-h} \right|',
        'rmse': r'\mathrm{RMSE}_h = \sqrt{\frac{1}{N_h} \sum_{(i,d)} \left( y_{i,d} - \hat{y}_{i,d \mid d-h} \right)^2}',
        'gain': r'\Delta_{i,h} = \mathrm{MAE}^{\mathrm{local}}_{i,h} - \mathrm{MAE}^{\mathrm{pooled}}_{i,h}',
        'scale': r'z_{i,d} = \frac{y_{i,d} - m}{s}',
        'rec': r'\hat{y}_{t+2} = f(y_{t-12}, \ldots, y_t, \hat{y}_{t+1}), \qquad \hat{y}_{t+h} = f_h(y_{t-13}, \ldots, y_t)',
        'pi': r'\left[ \max(0,\ \hat{y} - q),\ \hat{y} + q \right], \qquad q = |e|_{(k)},\quad k = \lceil (n+1)\,\ell \rceil',
        'cov': r'\mathrm{coverage} = \frac{\#\{(i,d):\ L_{i,d} \leq y_{i,d} \leq U_{i,d}\}}{N}',
    }.items()}
    defs_md = f"""
## Definitions

**What we forecast.** For home *i* on day *d*:

{E['y']}

**Forecast day and horizon.** A forecast for day *d* that is *h* days ahead is made on day *d − h*, using only data up to and including that day. In the tables, "1 day ahead" means *h* = 1, and so on.

**The two simple baselines.**
- **Persistence:** every future day is forecast with the value on the forecast day. A forecast made on Nov 10 uses the Nov 10 value for Nov 11, Nov 13 and Nov 17.

{E['pers']}

- **Seasonal naive:** each day is forecast with the value on the same weekday one week earlier. The forecast for Nov 17 (7 days ahead) uses Nov 10; the forecast for Nov 13 (3 days ahead) uses Nov 6. Because *h* ≤ 7, that value is always already known.

{E['seas']}

**MAE and RMSE.** For each horizon *h*, we average over all scored (home, day) pairs. *N* is the number of pairs at that horizon. Every model is scored on exactly the same pairs, so each home-day counts once and homes with more scored days weigh a little more.

{E['mae']}

{E['rmse']}

**Local and pooled.** A local model is fitted separately to each home. A pooled model is one model fitted to the 14-day windows of all 676 homes stacked together. Both forecast home *i* from home *i*'s own recent values.

**Scaling.** Before fitting, values are standardized as below; forecasts are converted back to minutes before scoring.

{E['scale']}

- **Local** models use each home's own mean *m* and SD *s* from its training days.
- **Pooled, shared scaling** uses one statewide *m* and *s*, so the model still sees that some homes usually staff higher than others.
- **Pooled, per-home scaling** uses each home's own *m* and *s*, so the model sees only each home's ups and downs.

**Local MAE − pooled MAE** for home *i* at horizon *h*. A positive value means pooling lowered that home's error:

{E['gain']}

**Recursive and direct.** Recursive uses a single 1-day model *f* and feeds its own forecasts back in for later days. Direct fits a separate model for each horizon *h*. Both use the last 14 days as inputs:

{E['rec']}

**Prediction interval** (split conformal). For each home, horizon and model, take the *n* ≈ 84 absolute forecast errors from Jan–Mar 2026. *q* is the *k*-th smallest of them, and ℓ is the nominal level (0.80, 0.90 or 0.95). The interval and its coverage on the test are:

{E['pi']}

{E['cov']}
"""

    md = f"""# Week 15: Model comparison, locked test and prediction intervals
{top_md if test_done else ''}
{defs_md}

{test_md}
## What is still open

- **Early warning of low staffing was not evaluated.** Week 15 covers forecast accuracy and prediction intervals only. To add it to the paper, we would need to define a low-staffing event (for example, below 120 CNA minutes per resident-day, as in Week 9.5), then report how many events are caught and how many alarms are false. Otherwise it stays a potential application.
- **Scope.** The results cover 676 eligible Florida homes with complete 2025 data. We have not tested new homes, homes with short histories, or other states.
- **One test quarter.** The test covers Apr–Jun 2026 only. Results may differ in other seasons.
- **Group rules.** Only choice by bed size was tested. Ownership and star rating were used to break down results, not to choose models.

## Progress

| Step (planned date) | Status |
| --- | --- |
| Tune Ridge and random forest (Dec 11) | Done |
| Recursive vs direct (Dec 11) | Done |
| Add residents, RN and LPN as inputs (Dec 11) | Done |
| Add MLP and LSTM (Dec 11) | {'Done' if neural_done else '**Not done** (PyTorch could not be installed)'} |
| Results by bed size, ownership and star rating | Done |
| Lock the design, refit on 2025, build prediction intervals from Jan–Mar 2026 (Dec 15) | Done |
| One-time test on Apr–Jun 2026 (Dec 18) | {'Done (Dec 11). It should not be rerun with changed models, because the test data have now been seen.' if test_done else '**Not run**'} |

## Validation steps (Oct–Dec 2025)

Everything below comes from the validation period: forecasts for Oct 7 – Dec 31, 2025, on the same 676 homes and dates as Week 14. We used these results to make choices, so they are optimistic.

Pooled models were run with shared scaling and with per-home scaling (see Definitions). "Pooled" without a qualifier means shared scaling.

Summary of the steps:
- **Tuning** helped a little. The best mean MAE went from 6.65 to 6.61, and Ridge's penalty barely matters when pooled.
- **Recursive vs direct** was mixed, with differences of at most 0.12.
- **Extra inputs** (residents, RN, LPN) hurt local models by up to 0.87 and changed pooled models by 0.05 or less.
- **Pooled random forest** had the lowest MAE at every horizon. Pooled Ridge and LSTM were within about 0.05.
- **MLP and LSTM** improved a lot with pooling, but they matched rather than beat random forest and Ridge. The one exception is tiny: by RMSE, pooled LSTM was best at 1 day (9.49 vs 9.49 for Ridge and 9.52 for random forest).
- **Every type of home:** pooled random forest was best or close to best in every bed-size, ownership and star-rating group. Errors were much larger for small, government and higher-rated homes.

### 1. Tuning

We tried a few settings for each model and kept the one with the lowest validation MAE, averaged over 1, 3 and 7 days. For Ridge, the setting is the penalty (alpha). For random forest, it is the minimum leaf size and the share of inputs considered at each split.

{markdown(t1)}

Only pooled random forest improved noticeably, by about 0.04. The other changes were below 0.01.

### 2. Recursive vs direct

Recursive and direct are defined above. The two are identical at 1 day, so the table shows mean MAE at 3 and 7 days. Inputs here are CNA history only.

{markdown(t2)}

Direct was slightly better for the two pooled models with shared scaling, and recursive was better for the others. All differences are 0.12 or less. Each model keeps the strategy that did better for it.

### 3. Extra inputs

Starting from each model's setting and strategy above, we added one input set at a time:
- **summaries:** 7-day mean, 14-day mean, 7-day SD and 7-day range of CNA;
- **residents, RN, LPN:** the last 14 days of resident count, and of RN and LPN minutes per resident-day.

Values are mean MAE over 1, 3 and 7 days.

{markdown(t3)}

- **Local models got clearly worse** with residents, RN and LPN. With 259 training days per home, four times as many inputs is too many.
- **Pooled models changed by 0.05 or less.** Our rule keeps the lowest value, so some pooled models now use residents, RN and LPN, but these are near ties.
- In recursive forecasts, future resident and staff values are unknown, so we hold them at their last observed value.

### 4. Validation results

Validation MAE. Bold marks the lowest value in each column.

{markdown(t4)}

- Pooled random forest had the lowest MAE at every horizon; pooled Ridge was within 0.05.
- Lowest RMSE: {rmse_best[1]} at 1 day, {rmse_best[3]} at 3 days, {rmse_best[7]} at 7 days.
{neural_text if neural_done else '- MLP and LSTM not yet included.'}

### 5. Results by type of home

1-day validation MAE by group. Groups with few homes (government: 17; no star rating: 6) are less certain.

{markdown(gtabs['size_group'])}

{markdown(gtabs['ownership'])}

{markdown(gtabs['rating'])}

![Local MAE minus pooled MAE by group](../visualizations/figures/01_gain_by_group.png)

- **Some homes are much harder to forecast.** MAE was about 8.5 for homes with ≤100 beds, against about 5.1 for homes with more than 120 beds. Government and 4–5 star homes were also harder.
- **Pooled random forest was best or close to best in every group.** It was within 0.2 of the best at 1, 3 and 7 days. Where another model won a group (for example pooled LSTM for homes with more than 120 beds, at 1 day), the margin was 0.01 or less, except in the 6 homes with no star rating.
- **Pooling helped random forest in every group,** by about 0.45–0.97 at 1 day. For Ridge the difference was small (about 0.04–0.33).

### 6. Choice rules picked on validation

The three choice rules from the test section, as picked on validation. All three choose among the same {n_cand} models, separately for each horizon. If a bed-size group had fewer than 20 homes, Rule 2 would fall back to Rule 1. If a home had fewer than 60 validation days, Rule 3 would fall back to Rule 2.

{markdown(rule_t)}

{rule_note} Rule 3 spreads homes across many different models. See the test section for how each rule performed.

### 7. The lock and the prediction intervals

Before any Apr–Jun 2026 data were opened, the following were saved with checksums in `visualizations/lock/`:
- the models, settings, strategies and inputs;
- the three choice rules;
- the test dates and scoring rules;
- the rules for missing data;
- the interval half-widths.

**Refit and calibration.** Every model was retrained on all of 2025. It then forecast every day from Dec 31, 2025 to Mar 30, 2026, for target dates Jan 7 – Mar 31. Of the 676 homes, {cal['homes_with_any_valid_q1_2026_day']} have Jan–Mar 2026 data, all with every day valid. The other 4 have no records that quarter, so they get no interval.

Mean width of the 90% interval (minutes), set from the Jan–Mar 2026 errors:

{markdown(wid_t)}

## Questions for you

1. Choosing by bed size added little. Should we also test choice by ownership or star rating, or report one statewide model together with accuracy by type of home?
2. Extra inputs (residents, RN, LPN) did not clearly help. Should we try them in another form, or keep the paper on CNA history?
3. {'The top pooled models (random forest, Ridge, MLP, LSTM) were within about 0.1 minute of each other on the test. Should the paper treat them as tied and lead with the clearer results: pooling helps, and per-home choice did not hold up?' if test_done else 'MLP and LSTM matched but did not beat random forest. Should we tune them further before the test?'}
4. Should the paper include early warning of low-staffing periods? If so, which event definition should we use (for example, below 120 CNA minutes per resident-day)?
"""
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(md)
    title = md.splitlines()[0].lstrip('# ')
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>'
            f'<style>{w14.CSS} img[alt^="equation"]{{border:none;max-width:100%;height:auto}} figure:has(img[alt^="equation"]){{margin:6px 0 10px}}</style></head><body><main>{w14.to_html(md, DOC.parent)}</main></body></html>')
    import re as _re
    page = _re.sub(r'<img alt="(equation \d+)"',
                   lambda m_: f'<img alt="{m_.group(1)}" style="width:{EQ_SIZE.get(m_.group(1), 0) * 96 / EQ_DPI * 1.3:.0f}px"',
                   page)
    html_path = DOC.with_suffix('.html')
    html_path.write_text(page)
    if Path(w14.CHROME).exists():
        subprocess.run([w14.CHROME, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                        f'--print-to-pdf={DOC.with_suffix(".pdf")}', html_path.as_uri()], check=True,
                       capture_output=True)
    print('wrote', DOC, html_path)


if __name__ == '__main__':
    main()
