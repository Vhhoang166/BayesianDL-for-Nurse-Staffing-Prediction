"""Build the benchmark v3 report (Markdown + standalone HTML + PDF) from saved results.

Tables come straight from the outputs of 10, 11 and 12; the short interpretations are written
from those numbers. Reuses the Week 14 Markdown-to-HTML builder.
Run: week 15/code/run_v3.sh 14_v3_report.py
"""
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from bench.data import GROUP_ORDER
from common import ROOT, markdown

spec = importlib.util.spec_from_file_location('w14', ROOT / 'week 14/code/06_build_report.py')
w14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w14)

V = ROOT / 'week 15/visualizations/v3'
DOC = ROOT / 'week 15/documents/week15_benchmark_v3.md'
TASK_SHORT = {'1-day point (MAE)': '1-day MAE', '7-day point (MAE)': '7-day MAE',
              '1-day 90% interval (Winkler)': '1-day interval', '7-day 90% interval (Winkler)': '7-day interval'}
GROUP_NAME = {'size_group': 'Size', 'ownership': 'Ownership', 'quality': 'Overall rating',
              'staffing_quality': 'Staffing rating', 'region': 'Region', 'urbanicity': 'Urban/rural'}


def disp(c):
    return c.replace(' | ', ', ')  # '|' would break Markdown tables


def f2(x):
    return f'{x:.2f}'


def main():
    tuned = json.loads((V / 'validation/tuned.json').read_text())['chosen']
    strat = json.loads((V / 'validation/strategy.json').read_text())['choice']
    feats = json.loads((V / 'validation/features.json').read_text())
    lock = json.loads((V / 'final/lock_v3.json').read_text())
    cands = dict(lock['candidates'])
    add = json.loads((V / 'final/lock_v3_addendum.json').read_text())
    cands[add['candidate']] = {'family': add['family'], 'scope': add['scope']}
    pt = pd.read_csv(V / 'analysis/point_metrics.csv')
    ipt = pd.read_csv(V / 'analysis/interval_metrics.csv')
    ranks = pd.read_csv(V / 'analysis/ranks.csv')
    rec = pd.read_csv(V / 'analysis/recommendations.csv')
    summ = json.loads((V / 'analysis/summary.json').read_text())
    scr = json.loads((V / 'validation/feature_screening.json').read_text())
    scr_t = pd.read_csv(V / 'validation/feature_screening.csv')
    from bench.data import homes
    hm = homes()
    n_tampa = int(hm.county.isin(['Hillsborough', 'Pinellas', 'Pasco', 'Hernando']).sum())
    fmh = pd.read_csv(V / 'analysis/metrics_by_home.csv.gz', dtype={'PROVNUM': str})
    fmh = fmh[fmh.period == 'P2'].merge(hm, left_on='PROVNUM', right_index=True)
    def grp_mae(col, g, hz):
        s_ = fmh[(fmh[col] == g) & (fmh.horizon == hz)]
        s_ = s_.assign(wm=s_.mae * s_.n).groupby('candidate')[['wm', 'n']].sum()
        return (s_.wm / s_.n).sort_values()

    # --- validation tables
    models = sorted({v['model'] for v in tuned.values()}, key=lambda m: list(tuned).index(f'{m}|local'))
    t_tune = pd.DataFrame([(m, f2(tuned[f'{m}|local']['mean_MAE']), f2(tuned[f'{m}|pooled']['mean_MAE']),
                            strat[f'{m}|local']['strategy'], strat[f'{m}|pooled']['strategy']) for m in models],
                          columns=['Model', 'Local MAE', 'Pooled MAE', 'Local strategy', 'Pooled strategy'])
    fs = pd.DataFrame({k: v for k, v in feats['scores'].items()}).map(f2).reset_index()
    fs.columns = ['Feature set', 'Pooled Ridge', 'Pooled RF and XGBoost (mean)']
    imp = feats['importance']['scaled_MAE_increase_when_block_shuffled']
    imp_t = pd.DataFrame([(k, f'{v:+.4f}') for k, v in sorted(imp.items(), key=lambda kv: -kv[1])],
                         columns=['Feature block shuffled', 'Increase in (scaled) MAE'])

    # --- 2026 point results
    w = pt.pivot_table(index='candidate', columns=['period', 'horizon'], values='MAE')
    order = w[('P2', 1)].sort_values().index
    fam = {c: cands[c]['family'] for c in cands}
    best = {col: w[col].min() for col in w.columns}
    def cell(c, col):
        v = w.loc[c, col]
        return f'**{v:.2f}**' if np.isclose(v, best[col]) else f2(v)
    t_main = pd.DataFrame([(i + 1, disp(c), fam[c], *[cell(c, ('P2', h)) for h in (1, 3, 7)], cell(c, ('P1', 1)), cell(c, ('P1', 7)))
                           for i, c in enumerate(order)],
                          columns=['#', 'Model', 'Family', 'Apr–Jun 1 day', 'Apr–Jun 3 days', 'Apr–Jun 7 days',
                                   'Jan–Mar 1 day', 'Jan–Mar 7 days'])
    rel = pt[(pt.period == 'P2') & (pt.horizon == 1)].set_index('candidate').loc[order[:12]]
    t_rel = pd.DataFrame([(disp(c), f2(r.MAE), f2(r.RMSE), f'{r.ME:+.2f}', f'{r["MAPE %"]:.1f}', f'{r["sMAPE %"]:.1f}', f2(r.MASE))
                          for c, r in rel.iterrows()], columns=['Model', 'MAE', 'RMSE', 'Bias (ME)', 'MAPE %', 'sMAPE %', 'MASE'])
    # best per family
    p2 = pt[(pt.period == 'P2')]
    fam_best = []
    for f_ in ['Baseline', 'Statistical', 'Linear', 'Tree/ensemble', 'Neural network', 'Foundation model']:
        s = p2[(p2.family == f_) & (p2.horizon == 1)].sort_values('MAE').iloc[0]
        s7 = p2[(p2.family == f_) & (p2.horizon == 7)].sort_values('MAE').iloc[0]
        fam_best.append((f_, disp(s.candidate), f2(s.MAE), disp(s7.candidate), f2(s7.MAE)))
    t_fam = pd.DataFrame(fam_best, columns=['Family', 'Best at 1 day', 'MAE', 'Best at 7 days', 'MAE'])
    # pooled vs local
    pl = []
    for m in ['OLS', 'Ridge', 'Lasso', 'ElasticNet', 'CART', 'Bagging', 'RF', 'ExtraTrees', 'HGB', 'XGBoost', 'MLP',
              'LSTM', 'GRU', 'CNN', 'Transformer']:
        lo, po = w.loc[f'{m} | local'], w.loc[f'{m} | pooled']
        pl.append((m, f2(lo[('P2', 1)]), f2(po[('P2', 1)]), f'{lo[("P2", 1)] - po[("P2", 1)]:+.2f}',
                   f2(lo[('P2', 7)]), f2(po[('P2', 7)]), f'{lo[("P2", 7)] - po[("P2", 7)]:+.2f}'))
    t_pl = pd.DataFrame(pl, columns=['Model', 'Local 1d', 'Pooled 1d', 'Local − pooled 1d', 'Local 7d', 'Pooled 7d',
                                     'Local − pooled 7d'])
    n_better = sum(float(r[3]) > 0 for r in pl) + sum(float(r[6]) > 0 for r in pl)
    tmods = [r[0] for r in pl]
    nb = {per: sum(w.loc[f'{m} | local', (per, h)] > w.loc[f'{m} | pooled', (per, h)] for m in tmods for h in (1, 3, 7))
          for per in ('P1', 'P2')}
    n_pairs = 3 * len(tmods)
    val_lp = [(m, tuned[f'{m}|local']['mean_MAE'], tuned[f'{m}|pooled']['mean_MAE']) for m in models]
    n_val_lp = sum(lo > po for _, lo, po in val_lp)
    n_algos = len({c.split(' | ')[0] for c in cands})
    ctxj = V / 'ablation/chronos_context.json'
    ctx = json.loads(ctxj.read_text())['MAE'] if ctxj.exists() else None
    homes_pt = int(pt[pt.period == 'P2'].homes.max())
    homes_iv = int(ipt[ipt.level == 0.9].homes.max())
    if ctx:
        q2 = ctx['Apr–Jun 2026']
        trained = [c for c in w.index if c != 'Chronos-Bolt (zero-shot)']
        c28 = q2['last 28 days'][0]
        n_beat28 = int((w.loc[trained, ('P2', 1)] < c28).sum())
        pooled_worse28 = [c for c in trained if 'pooled' in c and w.loc[c, ('P2', 1)] >= c28]
        ctx_sentence = (f"When we gave Chronos only the last 28 days, its 1-day MAE in Apr–Jun went up to {q2['last 28 days'][0]:.2f} "
                        f"(last 14 days: {q2['last 14 days'][0]:.2f}), compared with {q2['all history'][0]:.2f} with all history. "
                        f"With 28 days, {n_beat28} of the {len(trained)} other models did better, including every pooled model except "
                        f"pooled {', '.join(c.split(' | ')[0] for c in pooled_worse28) or 'none'}. So its observed advantage was sensitive to the "
                        f"amount of history available. The other models were not given an equally long history, so this does not "
                        f"show how much of the lead comes from the model itself.")
        crow = []
        for per, r in ctx.items():
            for k in ('all history', 'last 28 days', 'last 14 days'):
                crow.append((per, f'Chronos-Bolt, {k}', *[f2(v) for v in r[k]]))
            if 'best trained model' in r:
                names_ = r['best trained model (name)']
                crow.append((per, 'Best trained model (' + ', '.join(sorted({disp(n) for n in names_})) + ')',
                             *[f2(v) for v in r['best trained model']]))
        t_ctx = pd.DataFrame(crow, columns=['Period', 'Model, input', '1 day', '3 days', '7 days'])
        ctx_section = f"""### Check: Chronos with less history

Chronos reads all past data, while the other models see the last 14 or 28 days (ARIMA, SARIMA and ETS run over the whole series). To see whether its lead comes from the model itself or from the extra history, we ran it again with only the last 28 or 14 days. We did not choose anything from this check. For 2026, MAE is on the same home-days as above. For validation, it is on all home-days with a valid actual value. That is a different set from the rest of this report, so the validation rows only compare the Chronos runs with each other. "Best trained model" is the model with the lowest MAE among the 39 models in lock v3 at each horizon, so it can be a different model at each horizon.

{markdown(t_ctx)}
"""
    else:
        ctx_sentence, ctx_section = '', ''

    # --- recommendations
    rec['near_tie'] = rec['gap 2nd'] < 0.01 * rec['best value']
    rec['label'] = rec.apply(lambda r: f"{disp(r.best)} (+{r['gap 2nd']:.2f}{', near tie' if r.near_tie else ''})", axis=1)
    # Homes scored for point forecasts / for intervals (intervals need 60 Jan-Mar errors, so a few homes drop out).
    hp = rec[rec.task.str.contains('point')].groupby(['grouping', 'group']).homes.max()
    hi = rec[rec.task.str.contains('interval')].groupby(['grouping', 'group']).homes.max()
    n_homes = hp.astype(str) + ' / ' + hi.reindex(hp.index).astype(str)
    n_tie = int(rec.near_tie.sum())
    rural_gaps = rec[rec.group == 'Non-metro']['gap 2nd']
    rt = rec.pivot_table(index=['grouping', 'group'], columns='task', values='label', aggfunc='first')
    rt = rt[[t for t in TASK_SHORT if t in rt.columns]].rename(columns=TASK_SHORT)
    rt.insert(0, 'homes', n_homes.reindex(rt.index))
    rt = rt.reset_index()
    pos = {(c, g): (i, k) for i, (c, order) in enumerate(GROUP_ORDER.items()) for k, g in enumerate(order)}
    rt = rt.iloc[sorted(range(len(rt)), key=lambda i: pos[(rt.grouping[i], rt.group[i])])]
    rt['grouping'] = rt.grouping.map(GROUP_NAME)
    assert not rt.isna().any().any()
    rt.columns = ['Grouping', 'Group', 'Homes (point / interval)'] + list(rt.columns[3:])
    best_counts = rec.groupby('task').best.agg(lambda s: s.value_counts().to_dict())

    # --- intervals
    iv = ipt[(ipt.level == 0.9)]
    iv_rows = []
    for h in (1, 7):
        s = iv[iv.horizon == h].sort_values('Winkler').head(6)
        for _, r in s.iterrows():
            iv_rows.append((f'{h} day{"s" * (h > 1)}', disp(r.candidate), f'{r["coverage %"]:.1f}', f2(r.width),
                            f'{r["normalized width %"]:.1f}', f2(r.Winkler)))
    t_iv = pd.DataFrame(iv_rows, columns=['Horizon', 'Model', 'Coverage %', 'Width', 'Width / mean %', 'Winkler'])
    cov = ipt.groupby('level')['coverage %'].agg(['min', 'max'])

    cd1, cd7 = summ['friedman_nemenyi']['P2 H1'], summ['friedman_nemenyi']['P2 H7']
    chron = 'Chronos-Bolt (zero-shot)'
    trained = [c for c in w.index if c != chron]
    kf = {}
    for per in ('P1', 'P2'):
        for h in (1, 7):
            bt = w.loc[trained, (per, h)].idxmin()
            kf[(per, h)] = (w.loc[chron, (per, h)], bt, w.loc[bt, (per, h)])
    ivc = iv.set_index(['candidate', 'horizon'])
    best_iv1 = iv[iv.horizon == 1].sort_values('Winkler').iloc[:2]
    local_best = rec['local best'].value_counts()
    n_chron = int((rec.best == chron).sum())
    lm = rec[(rec.grouping == 'staffing_quality') & rec.group.isin(['Low (1-2 stars)', 'Medium (3 stars)'])].best
    _lm = sorted({b.split(' | ')[0] for b in lm})
    low_mid_best = ', '.join(_lm[:-1]) + ' or ' + _lm[-1] if len(_lm) > 1 else _lm[0]
    sg = {g: {hz: grp_mae('staffing_quality', g, hz) for hz in (1, 7)} for g in ('Low (1-2 stars)', 'Medium (3 stars)', 'High (4-5 stars)')}
    rural = rec[(rec.group == 'Non-metro')]
    r1 = ranks[(ranks.period == 'P2') & (ranks.horizon == 1)].sort_values('mean_rank')
    tied1 = r1[r1.mean_rank <= r1.mean_rank.min() + cd1['nemenyi_CD']].candidate.tolist()
    r7 = ranks[(ranks.period == 'P2') & (ranks.horizon == 7)].sort_values('mean_rank')
    tied7 = r7[r7.mean_rank <= r7.mean_rank.min() + cd7['nemenyi_CD']].candidate.tolist()
    pairs = summ['scored_pairs']

    gname = {'Lags': 'CNA lags', 'Rolling statistics': 'Rolling statistics', 'Calendar': 'Calendar',
             'Frequency': 'Frequency', 'Other staff / residents': 'Residents, RN, LPN', 'Home characteristics': 'Home characteristics'}
    t_scr_g = pd.DataFrame([(gname[g], scr['pool_by_group'][g], int((scr_t.group == g).sum() - scr_t[scr_t.group == g].redundant_with.notna().sum()),
                             scr['selected_by_group'][g]) for g in gname],
                           columns=['Feature group', 'In pool', 'After redundancy filter', 'Selected'])
    t_scr_g.loc[len(t_scr_g)] = ['Total', scr['pool_size'], scr['after_redundancy_filter'], scr['k_selected']]
    top = scr_t.sort_values('importance_rank').head(10)
    t_scr = pd.DataFrame([(int(r.importance_rank), r.feature, gname[r.group], r.meaning, f"{r.spearman_with_target:+.2f}",
                           f"{r.permutation_importance:.4f}") for _, r in top.iterrows()],
                         columns=['Rank', 'Feature', 'Group', 'Meaning', 'Spearman with target', 'Permutation importance'])
    t_scr_v = pd.DataFrame([(k.replace(' | ', ', '), f2(v['1']), f2(v['3']), f2(v['7']), f2(v['mean']))
                            for k, v in scr['validation_MAE'].items()],
                           columns=['Model, features', '1 day', '3 days', '7 days', 'Mean'])

    gain = [d["F0 lags"] - d["All sets"] for d in feats["scores"].values()]

    # --- selection rules (18_v3_selection_rules.py) and Week 15 (v2) rules
    RULE_NAME = {'One choice for all homes': 'One choice for all homes', 'By size_group': 'By bed size',
                 'By ownership': 'By ownership', 'By quality': 'By overall rating',
                 'By staffing_quality': 'By staffing rating', 'By region': 'By region',
                 'By urbanicity': 'By urban or rural', 'Each home separately': 'Each home separately',
                 'Hindsight best per home (not a usable rule)': 'Hindsight best per home (not a usable rule)'}
    rules = pd.read_csv(V / 'analysis/selection_rules.csv')
    rj = json.loads((V / 'analysis/selection_rules.json').read_text())
    pcols = ['P1 1', 'P1 3', 'P1 7', 'P2 1', 'P2 3', 'P2 7']
    def rule_table(cset):
        r = rules[rules.candidates == cset].set_index('rule')
        return pd.DataFrame([(RULE_NAME[k], *[f2(r.loc[k, c]) for c in pcols]) for k in RULE_NAME],
                            columns=['Rule (chosen on Oct–Dec 2025)', 'Jan–Mar 1 day', 'Jan–Mar 3 days', 'Jan–Mar 7 days',
                                     'Apr–Jun 1 day', 'Apr–Jun 3 days', 'Apr–Jun 7 days'])
    SET39, SET40 = 'Main lock (39 models, without Chronos)', 'All 40 models'
    t_rule39, t_rule40 = rule_table(SET39), rule_table(SET40)
    grp_rules = [k for k in RULE_NAME if k.startswith('By ')]
    diffs, ph_d = [], []
    for cset in (SET39, SET40):
        r = rules[rules.candidates == cset].set_index('rule')
        diffs += [r.loc[g, c] - r.loc['One choice for all homes', c] for g in grp_rules for c in pcols]
        ph_d += [r.loc['Each home separately', c] - r.loc['One choice for all homes', c] for c in pcols]
    d_lo, d_hi, ph_lo, ph_hi = min(diffs), max(diffs), min(ph_d), max(ph_d)
    pick39 = sorted({disp(v) for v in rj['picks'][SET39]['statewide'].values()})
    v2r = pd.read_csv(ROOT / 'week 15/visualizations/test/test_rules.csv').pivot(index='rule', columns='horizon', values='MAE')
    V2NAME = {'statewide': 'One choice for all homes', 'by size group': 'By bed size',
              'per home': 'Each home separately', 'oracle (best per home on test)': 'Hindsight best per home (not a usable rule)'}
    t_v2 = pd.DataFrame([(V2NAME[k], *[f2(v2r.loc[k, h]) for h in (1, 3, 7)]) for k in V2NAME],
                        columns=['Rule (Week 15, 14 models)', 'Apr–Jun 1 day', 'Apr–Jun 3 days', 'Apr–Jun 7 days'])
    # per-home gain of pooling
    phg = pd.read_csv(V / 'analysis/per_home_gain.csv')
    t_gain = pd.DataFrame([({'RF': 'Random forest'}.get(r.model, r.model), f'{r.horizon} day{"s" * (r.horizon > 1)}',
                            f2(r.median_gain), f'{r.median_gain_pct:.1f}%', r.better, r.about_same, r.worse)
                           for r in phg.itertuples()],
                          columns=['Model', 'Horizon', 'Median gain (minutes)', 'Median gain (%)', 'Homes better',
                                   'About the same', 'Homes worse'])
    g = phg.set_index(['model', 'horizon'])
    n_ph = int(phg.homes.iloc[0])
    # validation: direct vs recursive (pooled), shared vs per-home scaling
    sm = rj['strategy_mean_MAE']
    pmods = [m for m in models]
    t_strat = pd.DataFrame([(m, f2(sm[f'pooled|{m}']['recursive 3d']), f2(sm[f'pooled|{m}']['direct 3d']),
                             f2(sm[f'pooled|{m}']['recursive 7d']), f2(sm[f'pooled|{m}']['direct 7d'])) for m in pmods],
                           columns=['Pooled model', 'Recursive 3 days', 'Direct 3 days', 'Recursive 7 days', 'Direct 7 days'])
    dgain = {m: [sm[f'pooled|{m}'][f'recursive {h}d'] - sm[f'pooled|{m}'][f'direct {h}d'] for h in (3, 7)] for m in pmods}
    n_direct = sum(all(x > 0 for x in v) for v in dgain.values())
    dg_all = [x for m, v in dgain.items() if all(y > 0 for y in v) for x in v]
    lgain = {m: [sm[f'local|{m}'][f'recursive {h}d'] - sm[f'local|{m}'][f'direct {h}d'] for h in (3, 7)] for m in pmods}
    n_local_rec = sum(all(x < 0 for x in v) for v in lgain.values())
    scm = rj['scaling_mean_MAE']
    t_scale = pd.DataFrame([({'RF': 'Random forest'}.get(m, m), f2(scm[f'{m}|pooled|All sets']['mean']),
                             f2(scm[f'{m}|pooled-home|All sets']['mean']), f2(scm[f'{m}|pooled|F0 lags']['mean']),
                             f2(scm[f'{m}|pooled-home|F0 lags']['mean'])) for m in ('Ridge', 'RF', 'XGBoost')],
                           columns=['Pooled model', 'Shared scaling, all features', 'Per-home scaling, all features',
                                    'Shared scaling, CNA lags', 'Per-home scaling, CNA lags'])
    sc_gap = [scm[f'{m}|pooled-home|All sets']['mean'] - scm[f'{m}|pooled|All sets']['mean'] for m in ('Ridge', 'RF', 'XGBoost')]
    uniform = [RULE_NAME[gname_] for gname_ in grp_rules
               if all(rules[(rules.candidates == cset) & (rules.rule == gname_)][c].iloc[0]
                      <= rules[(rules.candidates == cset) & (rules.rule == 'One choice for all homes')][c].iloc[0]
                      for cset in (SET39, SET40) for c in pcols)]
    uniform_txt = ('no grouping was better in every period and horizon' if not uniform
                   else 'only ' + ', '.join(uniform).lower() + ' was never worse')
    md = f"""# Week 15 (v3): Comparing {len(cands)} forecasting models

## What changed since Week 14

This version widens the comparison on four things (models, error measures, how data are shared, and features) and looks at which models work for which homes and tasks. It adds the following.

| Topic | Week 15 | This version (v3) |
| --- | --- | --- |
| Models | Ridge, random forest, MLP, LSTM, and 2 simple baselines | {len(cands)} setups of {n_algos} methods: 3 baselines; ARIMA, SARIMA, ETS; OLS, Ridge, Lasso, Elastic Net; CART, bagging, random forest, extra trees, gradient boosting, XGBoost; MLP, LSTM, GRU, 1-D CNN, Transformer; Chronos-Bolt (a pretrained model, used as is) |
| Data use | one model per home (local) or one model for all homes (pooled), with shared or per-home scaling | same; per-home scaling kept for Ridge, random forest and XGBoost |
| Features | CNA lags; summaries; residents, RN, LPN | six groups: CNA lags, rolling averages and spreads, calendar (day of week, holidays), weekly cycle, residents/RN/LPN, home characteristics; plus a check of which features matter |
| Error measures | MAE, RMSE; interval coverage, width and score | also bias, MAPE, sMAPE, MASE, relative width; average rank, Friedman and Nemenyi tests |
| Horizons and strategy | 1, 3, 7 days; recursive or direct | same, chosen for each model |
| Groups of homes | size, ownership, star rating | size, ownership, star-rating tiers (1–2, 3, 4–5 stars) for both the CMS staffing rating and the overall rating, region (North, Central, South), urban or rural |
| Test periods | Apr–Jun 2026 | Jan–Mar 2026 and Apr–Jun 2026 |

![Pipeline](../visualizations/figures/v3_00_pipeline.png)

How we used the two 2026 quarters. Before making any 2026 forecasts, we fixed the v3 setup of the 39 main models and saved it (lock v3). For the linear and tree models, the settings, features and forecasting strategy were chosen on Oct–Dec 2025 (validation). ARIMA, SARIMA and ETS choose their orders for each home by AIC on the training data. The neural networks use fixed settings carried over from Week 13. The baselines have no settings. Then we refit the models on all of 2025. These are the choices for v3; Apr–Jun 2026 had already been seen in the earlier round (below).

- Jan–Mar 2026: we did not choose anything on it, so its point errors are a fair test. We also used its errors to set the width of the prediction intervals, so we do not judge intervals on it.
- Apr–Jun 2026: used to score both point forecasts and intervals. We had already looked at it once, for the 14 Week 15 models, so it is not a fully fresh test.
- Chronos-Bolt was added after lock v3. We saved its settings in a separate file before making its 2026 forecasts.
- Added after the 2026 results were seen: the staffing-rating groups, the per-home gain figure and the v3 test of selection rules. They reuse the saved forecasts and change no model. The rule test uses the same three kinds of rule as Week 15, but Week 15 grouped homes only by bed size; the other groupings were added in v3.

## Main points

1. Pooling data across homes is a good starting point. Pooled setups beat local ones in {nb['P2']} of {n_pairs} model-and-horizon pairs in Apr–Jun and {nb['P1']} of {n_pairs} in Jan–Mar. That counts pairs, not homes. Home by home in Apr–Jun, pooled Ridge was better than local Ridge for {int(g.loc[('Ridge', 1)].better)} of {n_ph} homes at 1 day (median gain {g.loc[('Ridge', 1)].median_gain:.2f} minutes, {g.loc[('Ridge', 1)].median_gain_pct:.1f}%), and pooled random forest was better for {int(g.loc[('RF', 1)].better)} (median gain {g.loc[('RF', 1)].median_gain:.2f}, {g.loc[('RF', 1)].median_gain_pct:.1f}%). At 7 days the counts were {int(g.loc[('Ridge', 7)].better)} and {int(g.loc[('RF', 7)].better)}. On validation, the pooled versions had lower mean MAE for {n_val_lp} of {len(val_lp)} model types when both versions used the same CNA-lag inputs and recursive forecasting.
2. The top pooled models were close. Among the trained models, pooled linear models (OLS, Ridge) were best in Apr–Jun, and pooled tree and boosting models were best in Jan–Mar, with gaps of a few hundredths of a minute.
3. Choosing a model by type of home did not clearly help. As in Week 15, we picked models on Oct–Dec 2025 in three ways (one choice for all homes, one per group of homes, one per home) and scored each rule in 2026. Choosing by group (bed size, ownership, overall or staffing rating, region, urban or rural) changed MAE by {d_lo:+.2f} to {d_hi:+.2f} minutes compared with one choice for all homes, and {uniform_txt}. Choosing separately for each home was worse by {ph_lo:.2f} to {ph_hi:.2f}. Week 15 found the same with its 14 models.
4. Some data choices mattered more than others (validation). Using all six feature groups lowered pooled MAE by about {min(gain):.2f}–{max(gain):.2f} compared with lags alone. Statewide (shared) scaling beat per-home scaling for pooled Ridge, random forest and XGBoost by {min(sc_gap):.2f}–{max(sc_gap):.2f}. Direct forecasts beat recursive ones for {n_direct} of {len(pmods)} pooled models at 3 and 7 days, but only by {min(dg_all):.2f}–{max(dg_all):.2f}.
5. Chronos-Bolt, a pretrained model used as is, had the lowest MAE as run, but its advantage was sensitive to how much history it was given. Its 1-day MAE was {kf[('P2', 1)][0]:.2f} in Apr–Jun and {kf[('P1', 1)][0]:.2f} in Jan–Mar, compared with {kf[('P2', 1)][2]:.2f} ({disp(kf[('P2', 1)][1])}) and {kf[('P1', 1)][2]:.2f} ({disp(kf[('P1', 1)][1])}) for the best other models, and its 1-day 90% interval score in Apr–Jun was also the best ({best_iv1.iloc[0].Winkler:.2f} vs {best_iv1.iloc[1].Winkler:.2f}). But the models did not see the same amount of history. Chronos reads each home's whole history. The pooled linear and tree models see at most the last 28 days, and the local linear and tree models and the neural networks the last 14 days (ARIMA, SARIMA and ETS run over each home's whole series). {ctx_sentence}
6. Prediction intervals were close to their target for every model: the 90% intervals covered {cov.loc[0.9, 'min']:.1f}% to {cov.loc[0.9, 'max']:.1f}% of actual values.
7. Early warning of low-staffing periods remains a possible use of these forecasts. We have not yet measured how well it catches real low-staffing periods or how often it gives false alarms.

## Main results (2026)

Each horizon has {pairs['P1'][0]:,} scored home-days in Jan–Mar and {pairs['P2'][0]:,} in Apr–Jun. All models are scored on the same home-days.

### Best model in each family (Apr–Jun MAE)

{markdown(t_fam)}

### All {len(cands)} models, sorted by Apr–Jun 1-day MAE

Bold marks the lowest value in each column.

{markdown(t_main)}

![Ranking](../visualizations/figures/v3_01_rank_all_models.png)

The table sorts models by MAE over all home-days. The figure sorts them by their average rank across homes, so each home counts the same. The two orders differ near the top. Among the trained models, pooled linear models have the lowest MAE over all home-days and a lower RMSE than the tree models. Pooled tree models ranked better on average across individual homes.

The Friedman test shows that the models are not all equal (p < 0.001 at every horizon). By the Nemenyi test, these models are not clearly different from the best one:
- 1 day ahead: {'; '.join(map(disp, tied1))}.
- 7 days ahead: {'; '.join(map(disp, tied7))}.

### Bias and relative errors (Apr–Jun, 1 day ahead, top 12)

{markdown(t_rel)}

{ctx_section}
### Local and pooled setups chosen on validation (Apr–Jun MAE)

{markdown(t_pl)}

Each row compares the final local and pooled setups of one model type. They differ in more than the training data. The local linear and tree models use CNA lags and recursive forecasts. The pooled ones use all feature groups and mostly direct forecasts, each with its own tuned settings. The local and pooled neural networks differ in training data, scaling and batch size. So the table shows which setup works better in practice, not the effect of pooling alone. Across 1, 3 and 7 days, the pooled setup had lower MAE in {nb['P2']} of {n_pairs} pairs in Apr–Jun and {nb['P1']} of {n_pairs} in Jan–Mar.

On validation, the pooled versions had lower mean MAE for {n_val_lp} of {len(val_lp)} model types when both versions used the same CNA-lag inputs and recursive forecasting (tuning table below). Scaling and tuned settings still differed, so this is close to, but not exactly, the effect of pooling alone.

### Gain from pooling for each home (Apr–Jun 2026)

The counts above are of model-and-horizon pairs, not homes. The figure and table show how much each home gained from the pooled model, for Ridge and random forest. "About the same" means the two MAEs were within 1% of that home's local MAE.

![Gain for each home](../visualizations/figures/v3_02_per_home_gain.png)

{markdown(t_gain)}

## Does choosing a model by type of home help?

This is the practical question behind the group results: if we pick a model in advance based on the type of home, are later forecasts better? We used the same three kinds of rule as Week 15; Week 15 grouped homes only by bed size, and v3 also groups them by ownership, rating, region and urban or rural. For each horizon, we picked the model with the lowest MAE on Oct–Dec 2025 (validation): one choice for all homes, one choice for each group of homes, or one choice for each home. Then we scored each rule on Jan–Mar and Apr–Jun 2026. "Hindsight best per home" picks each home's best model on the test period itself; it cannot be used in practice and only shows a lower limit.

Week 15 (v2), 14 models, as reported then:

{markdown(t_v2)}

Benchmark v3, the 39 models of the main lock (without Chronos-Bolt). One choice for all homes picked {', '.join(pick39)} at every horizon:

{markdown(t_rule39)}

Benchmark v3, all 40 models. Here Chronos-Bolt was the one choice for all homes at every horizon:

{markdown(t_rule40)}

Seven pooled models (OLS, Lasso, Elastic Net, CART, bagging, extra trees, gradient boosting) had no saved validation forecast with their final settings, so we made those forecasts with the locked settings before running the rules; no new choices were made. Choosing by group changed MAE by {d_lo:+.2f} to {d_hi:+.2f} minutes compared with one choice for all homes, in both directions, and {uniform_txt}. Choosing for each home was worse by {ph_lo:.2f} to {ph_hi:.2f}, likely because about 86 validation days per home are too few to pick reliably among many models.

## Which model came first in each type of home (descriptive, Apr–Jun 2026)

These rankings describe one quarter; the rule test above is the fairer check of whether choosing by type of home helps. Chronos-Bolt came first in {n_chron} of {len(rec)} group-and-task cells, and in {n_tie} cells the top two were within 1% of each other. By CMS staffing rating, Chronos-Bolt's lead came from homes with 4–5 stars (1-day MAE {sg['High (4-5 stars)'][1].iloc[0]:.2f} vs {sg['High (4-5 stars)'][1].iloc[1]:.2f}); in homes with 1–2 or 3 stars, pooled {low_mid_best} came first, depending on the task. Rural homes favored pooled gradient boosting or XGBoost, but there are only {int(hp.loc[('urbanicity', 'Non-metro')])} of them and the gaps were small (as little as {rural_gaps.min():.3f}).

Each cell shows the model that came first and how far ahead it was of the second. "Near tie" means the gap was under 1% of the best value. These rankings come from one quarter. They are not tested recommendations, and small groups or near ties should not decide a model choice. Home counts are shown separately for point forecasts and intervals (statewide {homes_pt} / {homes_iv}), because a home needs at least 60 Jan–Mar errors to get an interval. MAE and the 90% interval (Winkler) score are in minutes. Star ratings are grouped into 1–2, 3 and 4–5 stars and are shown for both the CMS staffing rating and the overall rating (Provider Info, Sep 2025). We added the staffing-rating groups on Dec 12, after seeing the 2026 results; they only regroup the same forecasts and do not change any model. Urban or rural uses the USDA 2023 rural–urban codes of each home's county. For example, the {n_tampa} homes in the Tampa Bay area (Hillsborough, Pinellas, Pasco, Hernando) are all in the metro group.

{markdown(rt)}

## Prediction intervals (Apr–Jun 2026, 90%)

The six models with the best Winkler score at each horizon:

{markdown(t_iv)}

Across all {len(cands)} models, the 90% intervals covered {cov.loc[0.9, 'min']:.1f}% to {cov.loc[0.9, 'max']:.1f}% of actual values, and the 95% intervals covered {cov.loc[0.95, 'min']:.1f}% to {cov.loc[0.95, 'max']:.1f}%.

## Validation steps (Oct–Dec 2025)

### Tuning and forecasting strategy (CNA lags only; mean MAE over 1, 3 and 7 days)

{markdown(t_tune)}

### Direct vs recursive forecasts (pooled models, CNA lags only, validation MAE)

At 1 day the two are the same.

{markdown(t_strat)}

Direct forecasts were better for {n_direct} of {len(pmods)} pooled models at both 3 and 7 days, by {min(dg_all):.2f}–{max(dg_all):.2f} minutes. For local models, recursive forecasts were better for {n_local_rec} of {len(pmods)}, so the local models keep recursive forecasts.

### Shared vs per-home scaling (pooled models, validation, mean MAE over 1, 3 and 7 days)

{markdown(t_scale)}

Scaling all homes with one statewide mean and spread was better than scaling each home separately, by {min(sc_gap):.2f}–{max(sc_gap):.2f} minutes with all features. The final benchmark keeps the per-home versions of Ridge, random forest and XGBoost as separate candidates.

### Features (pooled models; one group added at a time, then all)

{markdown(fs)}

Used in the final pooled models: linear, {feats['linear']}; trees, {feats['trees']}.

Checking feature groups. We fitted a pooled XGBoost model (1 day ahead) on Jan–Jun 2025 and tested it on Jul–Sep 2025, so no validation data were used. We shuffled one feature group at a time and measured how much the scaled MAE went up:

{markdown(imp_t)}

Checking single features. On the same split, we measured for every feature (a) its Spearman correlation with the next-day value and (b) how much the error went up when it was shuffled (permutation importance), and ranked the features by (b). Going down that ranking, we dropped a feature if its Spearman correlation with a feature already kept was above 0.95. Then we kept the smallest top set whose error was within 0.5% of using all features. The full list, with a plain meaning for each feature, is in `visualizations/v3/validation/feature_screening.csv`.

{markdown(t_scr_g)}

Top 10 features by permutation importance:

{markdown(t_scr)}

Validation check (Oct–Dec 2025 MAE, same settings as the final pooled models):

{markdown(t_scr_v)}

The {scr['k_selected']} selected features do as well as the full set at 1 day but worse at 7 days, because we chose them using 1-day forecasts. So the final models keep all {scr['pool_size']} features. The smaller set is still useful if someone wants a simpler 1-day model.

## AI use

- Feature list. We drafted the list of {scr['pool_size']} candidate features with help from a generative AI tool, checked it ourselves, and then tested the features with the statistics above. The idea is that AI suggests features and statistics pick them. We have not shown that AI-suggested features are better than ones an expert would choose.
- Pretrained model. Chronos-Bolt (small, from Amazon; Hugging Face version {add['revision'][:10]}) was added after lock v3 and used as is, with no training or tuning on our data. Its point forecast is the median of its forecast range, and its intervals use the same conformal method as every other model.

## Open questions

1. Which two or three results should go into the 6-page paper? Candidates: pooled vs local (with the per-home gain), the test of choosing a model by type of home, and the prediction intervals.
2. Should Chronos-Bolt be a main result or a side finding? If it stays in the main results, we should first run a fair test that gives strong rivals (pooled Ridge or OLS, and XGBoost) an equally long CNA history, fixed in advance and run on the same days and homes.
3. Is the AI-assisted feature step enough as the new element of the pipeline, or should we build a fully automatic version where an LLM suggests features from a data description?
4. Should early warning of low-staffing periods be tested in this paper (catch rate and false alarms), or left for later? The abstract mentions it as an expected use.
"""
    DOC.write_text(md)
    title = md.splitlines()[0].lstrip('# ')
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>'
            f'<style>{w14.CSS} table{{font-size:12.5px}}</style></head><body><main>{w14.to_html(md, DOC.parent)}</main></body></html>')
    html_path = DOC.with_suffix('.html')
    html_path.write_text(page)
    if Path(w14.CHROME).exists():
        subprocess.run([w14.CHROME, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                        f'--print-to-pdf={DOC.with_suffix(".pdf")}', html_path.as_uri()], check=True, capture_output=True)
        if not os.environ.get('KEEP_MD'):  # only the PDF is kept in documents/
            DOC.unlink(); html_path.unlink()
        print('wrote', DOC.with_suffix('.pdf'))
    else:
        print('Chrome not found; kept', DOC, html_path)


if __name__ == '__main__':
    main()
