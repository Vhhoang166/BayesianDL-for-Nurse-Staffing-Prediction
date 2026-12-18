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
        ctx_sentence = (f"With only the last 28 days as input, Chronos's 1-day MAE in Apr–Jun was {q2['last 28 days'][0]:.2f} "
                        f"(last 14 days: {q2['last 14 days'][0]:.2f}), compared with {q2['all history'][0]:.2f} with full "
                        f"history and {q2['best trained model'][0]:.2f} for the best trained model (see the context check below). "
                        f"So its lead depends on the long input: with a 28-day input, {n_beat28} of the {len(trained)} other models had a lower 1-day MAE, "
                        f"including every pooled model except pooled {', '.join(c.split(' | ')[0] for c in pooled_worse28) or 'none'}. "
                        f"Whether the machine-learning models would also gain from a longer input window is not yet tested.")
        crow = []
        for per, r in ctx.items():
            for k in ('all history', 'last 28 days', 'last 14 days'):
                crow.append((per, f'Chronos-Bolt, {k}', *[f2(v) for v in r[k]]))
            if 'best trained model' in r:
                names_ = r['best trained model (name)']
                crow.append((per, 'Best trained model (' + ', '.join(sorted({disp(n) for n in names_})) + ')',
                             *[f2(v) for v in r['best trained model']]))
        t_ctx = pd.DataFrame(crow, columns=['Period', 'Model, input', '1 day', '3 days', '7 days'])
        ctx_section = f"""### Context check: Chronos with a shorter input

Chronos reads all available history, while the pooled linear and tree models see at most the last 28 days and the local linear and tree models and the neural networks the last 14 days (ARIMA, SARIMA and ETS run over the full series). To see whether its lead comes from the model or from the longer input, we reran it with only the last 28 or 14 days. This is a check for interpretation, not a new candidate: nothing was chosen from it. For 2026, MAE is on the same pairs as above. For validation, it is on all pairs with a valid actual (a different set from the one used elsewhere in this report), so the validation rows only compare Chronos inputs with each other. "Best trained model" is the lowest MAE among the 39 models in lock v3 at each horizon (it can be a different model at each horizon).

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
    t_scr_g.loc[len(t_scr_g)] = ['**Total**', scr['pool_size'], scr['after_redundancy_filter'], scr['k_selected']]
    top = scr_t.sort_values('importance_rank').head(10)
    t_scr = pd.DataFrame([(int(r.importance_rank), r.feature, gname[r.group], r.meaning, f"{r.spearman_with_target:+.2f}",
                           f"{r.permutation_importance:.4f}") for _, r in top.iterrows()],
                         columns=['Rank', 'Feature', 'Group', 'Meaning', 'Spearman with target', 'Permutation importance'])
    t_scr_v = pd.DataFrame([(k.replace(' | ', ', '), f2(v['1']), f2(v['3']), f2(v['7']), f2(v['mean']))
                            for k, v in scr['validation_MAE'].items()],
                           columns=['Model, features', '1 day', '3 days', '7 days', 'Mean'])

    md = f"""# Week 15 (v3): Comprehensive benchmark of {len(cands)} forecasting models

## What changed after the Week 14 meeting

Dr. Li asked for a **comprehensive** comparison on four axes, plus guidance for decision makers on which models work for which homes and tasks. Benchmark v3 extends Week 15 as follows:

| Axis | Week 15 | Benchmark v3 |
| --- | --- | --- |
| Models | Ridge, random forest, MLP, LSTM (+2 baselines) | **{len(cands)} configurations, {n_algos} methods**: 3 baselines; ARIMA, SARIMA, ETS; OLS, Ridge, Lasso, Elastic Net; CART, bagging, random forest, extra trees, gradient boosting, XGBoost; MLP, LSTM, GRU, 1-D CNN, Transformer; Chronos-Bolt (zero-shot foundation model) |
| Data strategy | local, pooled (shared scaling), pooled (per-home scaling) | same three; per-home scaling kept for Ridge, random forest and XGBoost |
| Features | CNA lags; + summaries; + residents/RN/LPN | six groups: lags, rolling statistics, calendar (day of week, holidays), frequency (weekly cycle), other staff, home characteristics; plus a statistical screening of the pool |
| Metrics | MAE, RMSE; coverage, width, interval score | + bias, MAPE, sMAPE, MASE, normalized width; mean rank, Friedman test, Nemenyi critical difference |
| Horizons / strategy | 1, 3, 7 days; recursive vs direct | same, chosen per model |
| Groups | size, ownership, star rating | size, ownership, **quality tiers** (low 1–2 / medium 3 / high 4–5 stars) for both the **CMS staffing rating** and the overall rating, **region** (North / Central / South), **urban vs rural** |
| Evaluation periods | Apr–Jun 2026 | **Jan–Mar 2026 and Apr–Jun 2026** |

![Pipeline](../visualizations/figures/v3_00_pipeline.png)

**How the two 2026 quarters are used.** All v3 choices were made on the Oct–Dec 2025 validation period and saved (lock v3) before the 2026 forecasts were made; the models were refit on all of 2025.

- **Jan–Mar 2026** gives point-forecast errors outside the training period (nothing was selected on it). It is also the calibration period for the prediction intervals, so interval quality is **not** judged on it.
- **Apr–Jun 2026** is used to score both point forecasts and intervals. However, it had already been opened once, for the 14 Week 15 models, so it is not an untouched test period.
- Chronos-Bolt was added after lock v3 (in an addendum saved before its 2026 forecasts were made).

## Key findings

1. **A pretrained foundation model, used zero-shot, was the most accurate configuration as run.** Chronos-Bolt was not trained or tuned on our data. Its 1-day MAE was {kf[('P2', 1)][0]:.2f} in Apr–Jun 2026 and {kf[('P1', 1)][0]:.2f} in Jan–Mar 2026. The best trained model reached {kf[('P2', 1)][2]:.2f} ({disp(kf[('P2', 1)][1])}) and {kf[('P1', 1)][2]:.2f} ({disp(kf[('P1', 1)][1])}). At 7 days the margin is smaller: {kf[('P2', 7)][0]:.2f} vs {kf[('P2', 7)][2]:.2f} in Apr–Jun. It also had the best 90% interval score at 1 day ({best_iv1.iloc[0].Winkler:.2f} vs {best_iv1.iloc[1].Winkler:.2f}). This compares the configurations as run: Chronos reads each home's full history up to the forecast day, while the pooled linear and tree models use at most the last 28 days, the local linear and tree models and the neural networks the last 14 days, and ARIMA, SARIMA and ETS run over each home's full series with parameters fitted on 2025. {ctx_sentence}
2. **Among trained models, pooled configurations dominate,** and the best pooled models are nearly tied. Pooled linear models (OLS, Ridge) lead in Apr–Jun, and pooled boosting and tree ensembles lead in Jan–Mar, with gaps of a few hundredths of a minute.
3. **Pooled configurations beat one-model-per-home configurations** in {nb['P2']} of {n_pairs} model–horizon comparisons in Apr–Jun and {nb['P1']} of {n_pairs} in Jan–Mar (15 trainable model types × 1, 3, 7 days). The final pooled and local configurations also differ in features, settings and strategy. On validation, the pooled versions had lower mean MAE for {n_val_lp} of {len(val_lp)} model types when both versions used the same CNA-lag inputs and recursive forecasting.
4. **Richer features help pooled models.** Using all six feature groups lowered validation MAE by about 0.13–0.16 compared with lags alone. Rolling statistics and recent lags carry most of the signal. A one-feature-at-a-time screening kept {scr['k_selected']} of {scr['pool_size']} features, which matched the full set at 1 day but not at 7 days, so the final models keep the full set.
5. **Observed rankings vary little by type of home.** Chronos ranked first in {n_chron} of {len(rec)} group-by-task cells. Where it did not, pooled linear or boosting models ranked first, usually by a small margin. In {n_tie} cells the top two were within 1% of each other (near ties). By the **CMS staffing rating**, Chronos's advantage comes from homes rated 4–5 stars (1-day MAE {sg['High (4-5 stars)'][1].iloc[0]:.2f} vs {sg['High (4-5 stars)'][1].iloc[1]:.2f} for the runner-up). In homes rated 1–2 or 3 stars, pooled {low_mid_best} ranked first (depending on the task), and Chronos was within 1-day MAE {max(sg[g][1]['Chronos-Bolt (zero-shot)'] - sg[g][1].iloc[0] for g in ('Low (1-2 stars)', 'Medium (3 stars)')):.2f} of them. In rural (non-metro) homes, pooled gradient boosting / XGBoost ranked first for every task, but there are only {int(hp.loc[('urbanicity', 'Non-metro')])} such homes and the margins are small (as little as {rural_gaps.min():.3f}), so this is not enough to recommend a separate model for them. When a home can only use its own data, ETS was the best local model in {int(local_best.get('ETS', 0))} of {len(rec)} cells.
6. **Prediction intervals were close to nominal for every model:** 90% coverage ranged from {cov.loc[0.9, 'min']:.1f}% to {cov.loc[0.9, 'max']:.1f}%.

## Main results (2026)

Scored pairs per horizon: {pairs['P1'][0]:,} (Jan–Mar) and {pairs['P2'][0]:,} (Apr–Jun). Every model is scored on the same pairs.

### Best model in each family (Apr–Jun MAE)

{markdown(t_fam)}

### All {len(cands)} models, ranked by Apr–Jun 1-day MAE

Bold marks the lowest value in each column.

{markdown(t_main)}

![Ranking](../visualizations/figures/v3_01_rank_all_models.png)

The table ranks models by MAE over all home-days. The figure ranks them by their average rank across homes, which gives each home equal weight. The two orders differ in the top group. Among trained models, pooled linear models have the lowest MAE over all home-days and a lower RMSE (fewer large misses), while pooled tree ensembles have a better average rank, i.e. they do better in more of the individual homes.

The Friedman test rejects "all models equal" (p < 0.001 at every horizon). By the Nemenyi critical difference, these models are not significantly different from the best:
- **1 day ahead:** {'; '.join(map(disp, tied1))}.
- **7 days ahead:** {'; '.join(map(disp, tied7))}.

### Relative and bias metrics (Apr–Jun, 1 day ahead, top 12)

{markdown(t_rel)}

{ctx_section}
### Local and pooled configurations selected on validation (Apr–Jun MAE)

{markdown(t_pl)}

Each row compares the final local and pooled configurations of one model type. They differ in more than the training data: the local linear and tree models use CNA lags and recursive forecasts, while the pooled ones use all feature groups and (mostly) direct forecasts, each with its own tuned settings; the neural networks differ in training data, scaling and batch size. So the table shows which configuration works better in practice, not how much pooling alone helps. Across 1, 3 and 7 days, the pooled configuration had lower MAE in {nb['P2']} of {n_pairs} pairs in Apr–Jun and {nb['P1']} of {n_pairs} in Jan–Mar.

On validation, the pooled versions had lower mean MAE for {n_val_lp} of {len(val_lp)} model types when both versions used the same CNA-lag inputs and recursive forecasting (tuning table below). Scaling and tuned settings still differed between the two versions, so this is closer to, but not exactly, the effect of pooling alone.

## Observed rankings by type of home and task (Apr–Jun 2026)

Each cell gives the model that ranked first and its margin over the second; "near tie" marks margins under 1% of the best value. These are observed rankings in one quarter, not tested recommendations: small groups and near ties should not drive a model choice. Homes are counted separately for point forecasts and intervals (statewide {homes_pt} / {homes_iv}), because a home needs at least 60 Jan–Mar errors to get an interval. MAE and the 90% Winkler interval score are in minutes. Quality tiers follow Dr. Li's split (low 1–2, medium 3, high 4–5 stars) and are shown for both the CMS **staffing** rating and the **overall** rating (Provider Info, Sep 2025). The staffing-rating grouping was added on Dec 12 after the 2026 results; it only regroups the same forecasts and changes no model. Urban/rural uses the USDA 2023 rural–urban codes of the home's county; for example, the {n_tampa} homes in the Tampa Bay area (Hillsborough, Pinellas, Pasco, Hernando) are all in the metro group.

{markdown(rt)}

## Prediction intervals (Apr–Jun 2026, 90%)

Six best models by Winkler score at each horizon:

{markdown(t_iv)}

Across all {len(cands)} models, coverage ranged from {cov.loc[0.9, 'min']:.1f}% to {cov.loc[0.9, 'max']:.1f}% for the 90% interval, and from {cov.loc[0.95, 'min']:.1f}% to {cov.loc[0.95, 'max']:.1f}% for the 95% interval.

## Validation steps (Oct–Dec 2025)

### Tuning and multi-step strategy (CNA lags only; mean MAE over 1, 3, 7 days)

{markdown(t_tune)}

### Features (pooled models; one group added at a time, then all)

{markdown(fs)}

Kept for the final pooled models: linear — **{feats['linear']}**; trees — **{feats['trees']}**.

**Statistical screening of the feature pool.** We used a pooled XGBoost (1 day ahead), fitted on Jan–Jun 2025 and scored on Jul–Sep 2025, so validation was not used. Each feature block was shuffled in turn, and we measured how much the scaled MAE increased:

{markdown(imp_t)}

**Screening one feature at a time.** On the same split, every feature in the pool was ranked by (a) its Spearman correlation with the next-day target and (b) its permutation importance. Going down the importance ranking, a feature was dropped if its |Spearman| with an already kept feature was above 0.95 (redundant). We then kept the smallest top-k set whose hold-out error was within 0.5% of using all features. The full list, with a plain meaning for each feature, is in `visualizations/v3/validation/feature_screening.csv`.

{markdown(t_scr_g)}

Top 10 features by permutation importance:

{markdown(t_scr)}

Validation check (Oct–Dec 2025 MAE, same settings as the final pooled models):

{markdown(t_scr_v)}

The screened set of {scr['k_selected']} features matches the full set at 1 day but is worse at 7 days, because the screening was done for 1-day forecasts. The final (locked) pooled models therefore keep all {scr['pool_size']} features; the screening step stays in the pipeline as a way to obtain a smaller, easier-to-explain model for 1-day use.

## AI component and what is still open

- **Feature pool.** The candidate pool of {scr['pool_size']} features was drafted with the help of a generative-AI assistant, reviewed by us, and then screened statistically, one block and one feature at a time (above). This is the "generative AI informs the features, statistics select them" step Dr. Li suggested. It shows AI-assisted feature proposal inside the pipeline; we have not shown that AI-proposed features are better than a set chosen by an expert. A fully automated version, in which an LLM API proposes features from a data description, can be added if we decide to.
- **Pretrained foundation model.** Chronos-Bolt (small; Amazon; Hugging Face revision {add['revision'][:10]}) was added after lock v3 as a zero-shot model. It has no training or tuning on our data, so no validation choice was involved. Its point forecast is the median of its quantile forecast, and its intervals use the same conformal rule as every other model.
- **Early warning of low-staffing periods** is still not evaluated.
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
    print('wrote', DOC, html_path)


if __name__ == '__main__':
    main()
