"""Step 5: validation summary, group results and model-selection rules.

Candidates = the two simple rules + each model and scope in its final validated
form (tuned setting, chosen strategy, chosen inputs) + MLP/LSTM if step 4 ran.
Outputs:
  - main table: pooled MAE and RMSE at 1, 3, 7 days ahead;
  - group tables: MAE by size, ownership and star rating, with home counts;
  - one-home vs all-homes gains by group;
  - three selection rules fitted on validation (applied to the test later):
      statewide: one candidate per horizon with the lowest pooled MAE;
      by size group: the lowest pooled MAE within the group (fallback to
        statewide if the group has fewer than 20 homes);
      per home: the lowest MAE for that home (fallback to its size-group choice
        if it has fewer than 60 scored validation days).

Run: python3 "week 15/code/05_validation_summary.py"
"""
import json

import numpy as np
import pandas as pd

from common import (HORIZONS, ROOT, VAL, actuals, cohort_ids, cohort_meta, dump, load_panel, markdown, pooled,
                    score)

SHORT = {'CNA lags': 'cna', 'CNA lags + summaries': 'cna_summ', 'CNA lags + census/RN/LPN lags': 'cna_exo'}
MIN_GROUP, MIN_DAYS = 20, 60
GROUPS = ('size_group', 'ownership', 'rating')


def candidates(out):
    feats = json.loads((out / 'features_choice.json').read_text())['choice']
    tuned = json.loads((out / 'tuned_settings.json').read_text())['chosen']
    cands = {'Persistence': {'file': 'Persistence.npz', 'family': 'Persistence', 'scope': '-'},
             'Seasonal naive': {'file': 'Seasonal_naive.npz', 'family': 'Seasonal naive', 'scope': '-'}}
    for key, f in feats.items():
        fam, scope = key.split(' | ')
        stem = f'{fam}_{scope.replace(" ", "_")}_{f["strategy"][:3]}_{SHORT[f["features"]]}'
        cands[key] = {'file': f'{stem}.npz', 'family': fam, 'scope': scope, 'params': tuned[key]['params'],
                      'strategy': f['strategy'], 'features': f['features']}
    for fam in ('MLP', 'LSTM'):
        for scope in ('Local', 'Global shared scaling', 'Global per-home scaling'):
            fn = f'{fam}_{scope.replace(" ", "_")}_rec_cna.npz'
            if (out / 'predictions' / fn).exists():
                cands[f'{fam} | {scope}'] = {'file': fn, 'family': fam, 'scope': scope, 'params': {'width': 16},
                                             'strategy': 'recursive', 'features': 'CNA lags'}
    return cands


def group_mae(fm, meta, col):
    d = fm.merge(meta[[col]], left_on='PROVNUM', right_index=True)
    g = d.assign(ae=d.mae * d.n_pairs).groupby(['method', 'horizon', col])
    r = g.agg(homes=('PROVNUM', 'nunique'), ae=('ae', 'sum'), n=('n_pairs', 'sum')).reset_index()
    r['MAE'] = r.ae / r.n
    return r.drop(columns=['ae', 'n'])


def select(fm, meta, names):
    fm = fm[fm.method.isin(names)]
    rules = {}
    for h in HORIZONS:
        f = fm[fm.horizon == h]
        pm = f.assign(ae=f.mae * f.n_pairs).groupby('method')[['ae', 'n_pairs']].sum()
        state = (pm.ae / pm.n_pairs).idxmin()
        by_size = {}
        for grp, ids in meta.groupby('size_group').groups.items():
            g = f[f.PROVNUM.isin(ids)]
            gm = g.assign(ae=g.mae * g.n_pairs).groupby('method')[['ae', 'n_pairs']].sum()
            by_size[grp] = state if len(ids) < MIN_GROUP else (gm.ae / gm.n_pairs).idxmin()
        best = f.loc[f.groupby('PROVNUM').mae.idxmin()].set_index('PROVNUM')
        per_home = {pid: (r.method if r.n_pairs >= MIN_DAYS else by_size[meta.loc[pid, 'size_group']])
                    for pid, r in best.iterrows()}
        rules[h] = {'statewide': state, 'by_size_group': by_size, 'per_home': per_home}
    return rules


def main():
    out = ROOT / 'week 15/visualizations/validation'
    ids = cohort_ids()
    meta = cohort_meta(ids)
    panel = load_panel(VAL['quarters'], ids)
    act, tg = actuals(panel, VAL['origins'])
    cands = candidates(out)
    preds = {k: np.load(out / 'predictions' / v['file'])['pred'].astype(float) for k, v in cands.items()}
    fm, common = score(preds, act, tg, *VAL['targets'], ids)
    pairs = common.sum((0, 1)).tolist()
    pm = pooled(fm)
    wide = pm.pivot(index='method', columns='horizon', values=['MAE', 'RMSE']).reindex(list(cands))
    wide.columns = [f'{m} H{h}' for m, h in wide.columns]
    desc = {k: (f'{v.get("strategy", "-")}; {v.get("features", "-")}; '
                + ','.join(f'{a}={b}' for a, b in v.get('params', {}).items())) for k, v in cands.items()}
    main_table = wide.round(3).assign(settings=pd.Series(desc)).reset_index(names='method')
    main_table.to_csv(out / 'validation_main_table.csv', index=False)
    fm.to_csv(out / 'validation_final_by_facility.csv.gz', index=False)

    grp = pd.concat([group_mae(fm, meta, c).rename(columns={c: 'group'}).assign(grouping=c) for c in GROUPS])
    grp.to_csv(out / 'validation_groups.csv', index=False)

    gains = []
    for fam in sorted({v['family'] for v in cands.values()} - {'Persistence', 'Seasonal naive'}):
        loc = fm[fm.method == f'{fam} | Local'].set_index(['horizon', 'PROVNUM']).mae
        for scope in ('Global shared scaling', 'Global per-home scaling'):
            k = f'{fam} | {scope}'
            if k in cands:
                g = (loc - fm[fm.method == k].set_index(['horizon', 'PROVNUM']).mae).rename('gain').reset_index()
                gains.append(g.assign(family=fam, scope=scope))
    gains = pd.concat(gains).merge(meta, left_on='PROVNUM', right_index=True)
    gains.to_csv(out / 'validation_local_global_gains.csv.gz', index=False)

    names = list(cands)
    rules = select(fm, meta, names)
    choice_counts = {h: pd.Series(r['per_home']).value_counts().to_dict() for h, r in rules.items()}
    dump(out / 'selection_rules_validation.json', {
        'candidates': cands, 'min_group_homes': MIN_GROUP, 'min_validation_days': MIN_DAYS,
        'rules': {str(h): r for h, r in rules.items()}, 'per_home_choice_counts': {str(h): c for h, c in choice_counts.items()},
        'scored_pairs_per_horizon': pairs})
    print(main_table.drop(columns='settings').to_string(index=False))
    print({h: (r['statewide'], r['by_size_group']) for h, r in rules.items()})
    print(json.dumps({str(h): c for h, c in choice_counts.items()}, indent=1))


if __name__ == '__main__':
    main()
