"""Build the benchmark v3 report (Markdown + standalone HTML + PDF) from saved results.

Tables come straight from the outputs of 10, 11 and 12; the short interpretations are written
from those numbers. Reuses the Week 14 Markdown-to-HTML builder.
Run: week 15/code/run_v3.sh 14_v3_report.py
"""
import importlib.util
import json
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
                        f"pooled {', '.join(c.split(' | ')[0] for c in pooled_worse28) or 'none'}. So much of its lead comes from the "
                        f"longer history. We have not yet tested whether the other models also improve with more history.")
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
    low_mid_best = ', '.join(sorted({b.split(' | ')[0] for b in lm}))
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
    md = f"""# Week 15 (v3): Comparing {len(cands)} forecasting models

## What changed since the Week 14 meeting

Dr. Li asked for a wider comparison on four things (models, error measures, how data are shared, and features), and for advice on which models work for which homes and tasks. This version adds the following.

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

How we used the two 2026 quarters. We made every choice on Oct–Dec 2025 data and saved it (lock v3) before making any 2026 forecasts. Then we refit the models on all of 2025.

- Jan–Mar 2026: we did not choose anything on it, so its point errors are a fair test. We also used its errors to set the width of the prediction intervals, so we do not judge intervals on it.
- Apr–Jun 2026: used to score both point forecasts and intervals. We had already looked at it once, for the 14 Week 15 models, so it is not a fully fresh test.
- Chronos-Bolt was added after lock v3. We saved its settings in a separate file before making its 2026 forecasts.

## Main points

1. Chronos-Bolt, a pretrained model we used as is, had the lowest error. We did not train or tune it on our data. Its 1-day MAE was {kf[('P2', 1)][0]:.2f} in Apr–Jun 2026 and {kf[('P1', 1)][0]:.2f} in Jan–Mar 2026. The best of the other models had {kf[('P2', 1)][2]:.2f} ({disp(kf[('P2', 1)][1])}) and {kf[('P1', 1)][2]:.2f} ({disp(kf[('P1', 1)][1])}). At 7 days the gap is smaller: {kf[('P2', 7)][0]:.2f} vs {kf[('P2', 7)][2]:.2f} in Apr–Jun. Its 1-day 90% interval score was also the best ({best_iv1.iloc[0].Winkler:.2f} vs {best_iv1.iloc[1].Winkler:.2f}). But the models did not see the same amount of history. Chronos reads each home's whole history. The pooled linear and tree models see at most the last 28 days, and the local linear and tree models and the neural networks see the last 14 days. ARIMA, SARIMA and ETS run over each home's whole series, with settings fitted on 2025. {ctx_sentence}
2. Among the other models, the pooled ones did best, and the best pooled models were very close. Pooled linear models (OLS, Ridge) were best in Apr–Jun, and pooled tree and boosting models were best in Jan–Mar. The gaps were a few hundredths of a minute.
3. Pooled setups beat local ones in {nb['P2']} of {n_pairs} model-and-horizon pairs in Apr–Jun and {nb['P1']} of {n_pairs} in Jan–Mar (15 model types × 1, 3 and 7 days). The final local and pooled setups also differ in features, settings and strategy. On validation, the pooled versions had lower mean MAE for {n_val_lp} of {len(val_lp)} model types when both versions used the same CNA-lag inputs and recursive forecasting.
4. More features helped the pooled models. Using all six feature groups lowered validation MAE by about {min(gain):.2f}–{max(gain):.2f} compared with lags alone. Rolling averages and recent lags mattered most. A feature-by-feature check kept {scr['k_selected']} of the {scr['pool_size']} features. That smaller set did as well as the full set at 1 day but worse at 7 days, so the final models keep all features.
5. The best model changed little across types of homes. Chronos came first in {n_chron} of {len(rec)} group-and-task cells. Where it did not, a pooled linear or boosting model came first, usually by a small margin. In {n_tie} cells the top two were within 1% of each other. By CMS staffing rating, Chronos's lead came from homes with 4–5 stars (1-day MAE {sg['High (4-5 stars)'][1].iloc[0]:.2f} vs {sg['High (4-5 stars)'][1].iloc[1]:.2f} for the next model). In homes with 1–2 or 3 stars, pooled {low_mid_best} came first, depending on the task, and Chronos was within {max(sg[g][1]['Chronos-Bolt (zero-shot)'] - sg[g][1].iloc[0] for g in ('Low (1-2 stars)', 'Medium (3 stars)')):.2f} (1-day MAE) of them. In rural homes, pooled gradient boosting or XGBoost came first for every task, but there are only {int(hp.loc[('urbanicity', 'Non-metro')])} rural homes and the gaps are small (as little as {rural_gaps.min():.3f}), so this is not enough to suggest a separate model for them. If a home can only use its own data, ETS was the best local model in {int(local_best.get('ETS', 0))} of {len(rec)} cells.
6. Prediction intervals were close to their target for every model: the 90% intervals covered {cov.loc[0.9, 'min']:.1f}% to {cov.loc[0.9, 'max']:.1f}% of actual values.

## Main results (2026)

Each horizon has {pairs['P1'][0]:,} scored home-days in Jan–Mar and {pairs['P2'][0]:,} in Apr–Jun. All models are scored on the same home-days.

### Best model in each family (Apr–Jun MAE)

{markdown(t_fam)}

### All {len(cands)} models, sorted by Apr–Jun 1-day MAE

Bold marks the lowest value in each column.

{markdown(t_main)}

![Ranking](../visualizations/figures/v3_01_rank_all_models.png)

The table sorts models by MAE over all home-days. The figure sorts them by their average rank across homes, so each home counts the same. The two orders differ near the top. Among the trained models, pooled linear models have the lowest MAE over all home-days and a lower RMSE than the tree models, which means fewer large misses. Pooled tree models have a better average rank, which means they come first in more single homes.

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

## Best model by type of home and task (Apr–Jun 2026)

Each cell shows the model that came first and how far ahead it was of the second. "Near tie" means the gap was under 1% of the best value. These rankings come from one quarter. They are not tested recommendations, and small groups or near ties should not decide a model choice. Home counts are shown separately for point forecasts and intervals (statewide {homes_pt} / {homes_iv}), because a home needs at least 60 Jan–Mar errors to get an interval. MAE and the 90% interval (Winkler) score are in minutes. Star-rating tiers follow Dr. Li's split (1–2, 3, 4–5 stars) and are shown for both the CMS staffing rating and the overall rating (Provider Info, Sep 2025). We added the staffing-rating groups on Dec 12, after seeing the 2026 results; they only regroup the same forecasts and do not change any model. Urban or rural uses the USDA 2023 rural–urban codes of each home's county. For example, the {n_tampa} homes in the Tampa Bay area (Hillsborough, Pinellas, Pasco, Hernando) are all in the metro group.

{markdown(rt)}

## Prediction intervals (Apr–Jun 2026, 90%)

The six models with the best Winkler score at each horizon:

{markdown(t_iv)}

Across all {len(cands)} models, the 90% intervals covered {cov.loc[0.9, 'min']:.1f}% to {cov.loc[0.9, 'max']:.1f}% of actual values, and the 95% intervals covered {cov.loc[0.95, 'min']:.1f}% to {cov.loc[0.95, 'max']:.1f}%.

## Validation steps (Oct–Dec 2025)

### Tuning and forecasting strategy (CNA lags only; mean MAE over 1, 3 and 7 days)

{markdown(t_tune)}

### Features (pooled models; one group added at a time, then all)

{markdown(fs)}

Used in the final pooled models: linear, {feats['linear']}; trees, {feats['trees']}.

Checking feature groups. We fitted a pooled XGBoost model (1 day ahead) on Jan–Jun 2025 and tested it on Jul–Sep 2025, so no validation data were used. We shuffled one feature group at a time and measured how much the scaled MAE went up:

{markdown(imp_t)}

Checking single features. On the same split, we ranked every feature by (a) its Spearman correlation with the next-day value and (b) how much the error went up when it was shuffled (permutation importance). Going down that list, we dropped a feature if its Spearman correlation with a feature already kept was above 0.95. Then we kept the smallest top set whose error was within 0.5% of using all features. The full list, with a plain meaning for each feature, is in `visualizations/v3/validation/feature_screening.csv`.

{markdown(t_scr_g)}

Top 10 features by permutation importance:

{markdown(t_scr)}

Validation check (Oct–Dec 2025 MAE, same settings as the final pooled models):

{markdown(t_scr_v)}

The {scr['k_selected']} selected features do as well as the full set at 1 day but worse at 7 days, because we chose them using 1-day forecasts. So the final models keep all {scr['pool_size']} features. The smaller set is still useful if someone wants a simpler 1-day model.

## AI use and open items

- Feature list. We drafted the list of {scr['pool_size']} candidate features with help from a generative AI tool, checked it ourselves, and then tested the features with the statistics above. This follows Dr. Li's idea that AI can suggest features and statistics can pick them. We have not shown that AI-suggested features are better than ones an expert would choose. A fully automatic version, where an LLM suggests features from a data description, can be added if we decide to.
- Pretrained model. Chronos-Bolt (small, from Amazon; Hugging Face version {add['revision'][:10]}) was added after lock v3 and used as is, with no training or tuning on our data. Its point forecast is the median of its forecast range, and its intervals use the same conformal method as every other model.
- Early warning of low-staffing periods has not been tested yet.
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
        DOC.unlink(); html_path.unlink()  # only the PDF is kept in documents/
        print('wrote', DOC.with_suffix('.pdf'))
    else:
        print('Chrome not found; kept', DOC, html_path)


if __name__ == '__main__':
    main()
