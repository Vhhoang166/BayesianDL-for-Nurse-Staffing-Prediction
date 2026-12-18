"""Benchmark v3: does choosing a model by type of home help? Plus per-home gains and validation tables.

1. Validation forecasts (Oct 7 - Dec 31, 2025) for all 40 locked candidates. Seven pooled "All sets"
   configurations had no saved validation forecast; they are made here with their locked settings
   (no new choices). Nothing from 2026 is read in this step.
2. Selection rules, fixed in advance and the same as Week 15 (v2), extended to the v3 groupings:
   for each horizon, pick the candidate with the lowest validation MAE
     - statewide (one choice for all homes),
     - within each group of homes (bed size, ownership, overall rating, staffing rating, region, urban/rural),
     - for each home separately.
   Each rule is then scored on Jan-Mar 2026 (P1) and Apr-Jun 2026 (P2) with the saved per-home errors.
   "Hindsight best per home" picks each home's best model on the test period itself; it is not a usable
   rule, only a lower bound.
3. Per-home gain of pooled over local for Ridge and random forest (P2): median gain and how many homes
   are better, about the same (within 1% of the local MAE) or worse.
4. Validation tables: direct vs recursive forecasts, and shared vs per-home scaling for pooled models.

Run: week 15/code/run_v3.sh 18_v3_selection_rules.py
"""
import importlib.util
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from bench.data import homes  # noqa: E402
from common import ROOT, VAL, pooled, score  # noqa: E402

spec = importlib.util.spec_from_file_location('v10', ROOT / 'week 15/code/10_v3_validation.py')
V10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V10)

V = ROOT / 'week 15/visualizations/v3'
OUT = V / 'analysis'
FIG = ROOT / 'week 15/visualizations/figures'
GROUPINGS = ['size_group', 'ownership', 'quality', 'staffing_quality', 'region', 'urbanicity']
HZ = (1, 3, 7)


def val_file(name, c):
    kind = c['kind']
    if kind == 'ml':
        return V10.PRED / f"{V10.key(c['model'], c['scope'], c['params'], c['strategy'], c['features'])}.npz"
    if kind == 'nn':
        return V10.PRED / f"nn__{c['model']}__{c['scope']}.npz"
    if kind == 'ts':
        return V10.PRED / f'ts__{name}.npz'
    if kind == 'baseline':
        return V10.PRED / f"baseline__{name.replace(' ', '_')}.npz"
    return V10.PRED / 'fm__Chronos-Bolt.npz'


def validation_per_home():
    lock = json.loads((V / 'final/lock_v3.json').read_text())
    cands = dict(lock['candidates'])
    cands['Chronos-Bolt (zero-shot)'] = {'kind': 'fm'}
    ids, P, act, tg = V10.setup()
    log, preds = {}, {}
    for name, c in cands.items():
        f = val_file(name, c)
        if not f.exists():
            assert c['kind'] == 'ml', name
            V10.run(P, c['model'], c['params'], c['scope'], c['features'], c['strategy'], log)
        preds[name] = np.load(f)['pred'].astype(float)
    fm, common = score(preds, act, tg, *VAL['targets'], ids)
    print('made validation forecasts:', log)
    print('validation pairs per horizon:', common.sum((0, 1)).tolist())
    return fm.rename(columns={'method': 'candidate', 'n_pairs': 'n'}), log, common.sum((0, 1)).tolist()


def rule_mae(test, choice):
    """test: per-home P1/P2 errors; choice: DataFrame PROVNUM, horizon -> candidate."""
    t = test.merge(choice, on=['PROVNUM', 'horizon', 'candidate'])
    out = t.assign(ae=t.mae * t.n).groupby(['period', 'horizon'])[['ae', 'n']].sum()
    return out.ae / out.n


def main():
    hm = homes()
    val, made, val_pairs = validation_per_home()
    val = val.merge(hm, left_on='PROVNUM', right_index=True)
    test = pd.read_csv(OUT / 'metrics_by_home.csv.gz', dtype={'PROVNUM': str})
    test = test[test.n > 0]
    val = val[val.PROVNUM.isin(test.PROVNUM.unique())]
    all_homes = val[['PROVNUM'] + GROUPINGS].drop_duplicates()

    def pick(df, by):
        g = df.assign(ae=df.mae * df.n).groupby(by + ['horizon', 'candidate'])[['ae', 'n']].sum()
        m = (g.ae / g.n).rename('mae').reset_index()
        return m.loc[m.groupby(by + ['horizon']).mae.idxmin()]

    def rules(cset):
        v, t = val[val.candidate.isin(cset)], test[test.candidate.isin(cset)]
        rows, picks = [], {}
        sw = pick(v, [])
        ch = all_homes.assign(k=1).merge(sw.assign(k=1), on='k')[['PROVNUM', 'horizon', 'candidate']]
        rows.append(('One choice for all homes', rule_mae(t, ch)))
        picks['statewide'] = sw.set_index('horizon').candidate.to_dict()
        for g in GROUPINGS:
            gp = pick(v, [g])
            ch = all_homes.merge(gp, on=g)[['PROVNUM', 'horizon', 'candidate']]
            rows.append((f'By {g}', rule_mae(t, ch)))
            picks[g] = {f'{r[g]} | {r.horizon}': r.candidate for _, r in gp.iterrows()}
        ph = pick(v, ['PROVNUM'])
        rows.append(('Each home separately', rule_mae(t, ph[['PROVNUM', 'horizon', 'candidate']])))
        picks['per_home_counts'] = {int(h): ph[ph.horizon == h].candidate.value_counts().head(5).to_dict() for h in HZ}
        hb = t.loc[t.groupby(['period', 'PROVNUM', 'horizon']).mae.idxmin()]
        hb = hb.assign(ae=hb.mae * hb.n).groupby(['period', 'horizon'])[['ae', 'n']].sum()
        rows.append(('Hindsight best per home (not a usable rule)', hb.ae / hb.n))
        tab = pd.DataFrame({name: s_ for name, s_ in rows}).T
        tab.columns = [f'{p_} {h}' for p_, h in tab.columns]
        return tab, picks

    allc = sorted(val.candidate.unique())
    sets = {'All 40 models': allc, 'Main lock (39 models, without Chronos)': [c for c in allc if not c.startswith('Chronos')]}
    tabs, picks = [], {}
    for sname, cset in sets.items():
        tab, picks[sname] = rules(cset)
        tabs.append(tab.assign(candidates=sname).set_index('candidates', append=True))
    tab = pd.concat(tabs)
    tab.index.names = ['rule', 'candidates']
    tab.to_csv(OUT / 'selection_rules.csv')
    print(tab.round(3).to_string())

    # per-home gain of pooled over local (P2)
    p2 = test[test.period == 'P2'].pivot_table(index=['PROVNUM', 'horizon'], columns='candidate', values='mae')
    gain_rows, curves = [], {}
    for m in ('Ridge', 'RF'):
        for h in (1, 7):
            lo = p2.xs(h, level='horizon')[f'{m} | local']
            po = p2.xs(h, level='horizon')[f'{m} | pooled']
            d = (lo - po).dropna()
            tie = (d.abs() <= 0.01 * lo.loc[d.index])
            gain_rows.append({'model': m, 'horizon': h, 'homes': len(d), 'median_gain': d.median(),
                              'median_gain_pct': (d / lo.loc[d.index]).median() * 100,
                              'better': int(((d > 0) & ~tie).sum()), 'about_same': int(tie.sum()),
                              'worse': int(((d < 0) & ~tie).sum())})
            curves[(m, h)] = d
    gain = pd.DataFrame(gain_rows)
    gain.to_csv(OUT / 'per_home_gain.csv', index=False)
    print(gain.round(3).to_string())

    names = {'Ridge': 'Ridge', 'RF': 'Random forest'}
    order = [(m, h) for h in (7, 1) for m in ('RF', 'Ridge')]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    data = [curves[k].clip(-3, 6) for k in order]
    ax.boxplot(data, vert=False, widths=0.5, showfliers=False)
    rng = np.random.default_rng(1)
    for i, d in enumerate(data, start=1):
        ax.scatter(d, rng.normal(i, 0.07, len(d)), s=4, alpha=0.25, color='#2a78d6')
    labels = []
    for m, h in order:
        r = gain[(gain.model == m) & (gain.horizon == h)].iloc[0]
        labels.append(f"{names[m]}, {h} day{'s' * (h > 1)}\nbetter {r.better} / same {r.about_same} / worse {r.worse}")
    ax.set_yticks(range(1, 5), labels, fontsize=9)
    ax.axvline(0, color='#555', lw=1)
    ax.set_xlabel('Local MAE minus pooled MAE for each home (minutes); above 0 means pooling helped that home')
    ax.set_title('Apr–Jun 2026, 675 homes ("same" = within 1% of the local MAE; values above 6 drawn at 6)', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / 'v3_02_per_home_gain.png', dpi=200)

    # validation: direct vs recursive; shared vs per-home scaling
    st = pd.read_csv(V / 'validation/strategy_pooled_mae.csv')
    st[['model', 'scope', 'strategy']] = st.method.str.split('|', expand=True)
    strat = st.pivot_table(index=['scope', 'model'], columns='strategy', values=['3', '7'])
    strat.columns = [f'{s} {h}d' for h, s in strat.columns]
    tuned = json.loads((V / 'validation/tuned.json').read_text())['chosen']
    ids, P, act, tg = V10.setup()
    sc_preds = {}
    for m in ('Ridge', 'RF', 'XGBoost'):
        c = tuned[f'{m}|pooled']
        for scope in ('pooled', 'pooled-home'):
            for feats in ('F0 lags', 'All sets'):
                f = V10.PRED / f"{V10.key(m, scope, c['params'], 'direct', feats)}.npz"
                sc_preds[f'{m}|{scope}|{feats}'] = np.load(f)['pred'].astype(float)
    pm, _, _ = V10.mean_mae(sc_preds, act, tg, ids)
    out = {'validation_pairs_per_horizon': val_pairs, 'made_validation_forecasts_seconds': made,
           'picks': picks,
           'strategy_mean_MAE': {f'{a}|{b}': {k: round(float(v), 4) for k, v in r.items()}
                                 for (a, b), r in strat.iterrows()},
           'scaling_mean_MAE': {k: {str(c): round(float(v), 4) for c, v in r.items()} for k, r in pm.iterrows()},
           'near_tie_rule': 'about the same = |local - pooled| <= 1% of the local MAE of that home'}
    (OUT / 'selection_rules.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ('strategy_mean_MAE', 'scaling_mean_MAE')}, indent=1))


if __name__ == '__main__':
    main()
