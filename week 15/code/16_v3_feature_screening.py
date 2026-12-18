"""Benchmark v3, step 16: screen the feature pool one feature at a time and pick a final subset.

Follows Dr. Li's suggestion: a feature pool (drafted with a generative-AI assistant, reviewed by us) is
ranked with statistics, and a final subset is chosen. Everything is decided on 2025 data only:

1. Pool: the 81 features of the "All sets" configuration, each with a name, group and plain meaning.
2. Ranking (training-only split: fit Jan-Jun 2025, hold-out Jul-Sep 2025; pooled, shared scaling, 1 day):
   - Spearman correlation of each feature with the next-day target (training rows);
   - permutation importance of each feature for a pooled XGBoost (increase in hold-out scaled MAE, 3 shuffles).
3. Redundancy filter: walking down the importance ranking, drop a feature whose |Spearman| with an already
   kept feature is above 0.95.
4. Subset size: refit XGBoost on the top-k kept features (k = 5, 10, 15, 20, 30, 40, all kept) and pick the
   smallest k whose hold-out MAE is within 0.5% of using all 81 features.
5. Check on validation (targets Oct-Dec 2025): pooled XGBoost and Ridge with the chosen subset versus all
   81 features, same tuned settings and strategy as in step 10.

The 2026 candidates stay as locked (lock v3); this step is reported as part of the pipeline, not used to
change the models scored on 2026.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import engine as E  # noqa: E402

V10 = __import__('10_v3_validation')
OUT = V10.OUT
NEW_MODEL = E.new_model  # unpatched constructor
EXO_NAMES = {'census': 'residents', 'rn': 'RN hours', 'lpn': 'LPN hours'}


def feature_dictionary(static_names):
    def ago(l):
        return 'on the forecast day' if l == 0 else f'{l} day{"s" * (l > 1)} before the forecast day'
    rows = [(f'cna_lag{l}', 'Lags', f'CNA minutes per resident-day {ago(l)}') for l in range(E.LAGS - 1, -1, -1)]
    rows += [('roll_mean7', 'Rolling statistics', 'average of the last 7 days'),
             ('roll_mean14', 'Rolling statistics', 'average of the last 14 days'),
             ('roll_mean28', 'Rolling statistics', 'average of the last 28 days'),
             ('roll_sd7', 'Rolling statistics', 'day-to-day spread (SD) over the last 7 days'),
             ('roll_sd28', 'Rolling statistics', 'day-to-day spread (SD) over the last 28 days'),
             ('roll_min7', 'Rolling statistics', 'lowest day in the last 7 days'),
             ('roll_max7', 'Rolling statistics', 'highest day in the last 7 days')]
    rows += [('dow_sin', 'Calendar', 'day of week of the target day (sine)'),
             ('dow_cos', 'Calendar', 'day of week of the target day (cosine)'),
             ('weekend', 'Calendar', 'target day is Saturday or Sunday'),
             ('holiday', 'Calendar', 'target day is a US federal holiday'),
             ('month_sin', 'Calendar', 'month of the target day (sine)'),
             ('month_cos', 'Calendar', 'month of the target day (cosine)')]
    rows += [('freq7_cos', 'Frequency', 'strength/phase of the 7-day cycle in the last 28 days (cosine part)'),
             ('freq7_sin', 'Frequency', 'strength/phase of the 7-day cycle in the last 28 days (sine part)'),
             ('freq3.5_cos', 'Frequency', 'strength/phase of the 3.5-day cycle in the last 28 days (cosine part)'),
             ('freq3.5_sin', 'Frequency', 'strength/phase of the 3.5-day cycle in the last 28 days (sine part)')]
    for s in E.EXO:
        rows += [(f'{s}_lag{l}', 'Other staff / residents', f'{EXO_NAMES[s]} {ago(l)}')
                 for l in range(E.LAGS - 1, -1, -1)]
    meaning = {'beds_z': 'certified beds (standardized)', 'rating_z': 'overall star rating (standardized)',
               'rating_missing': 'no overall star rating', 'urban': 'county is metropolitan (RUCC 1-3)',
               'own_For profit': 'for-profit ownership', 'own_Non profit': 'non-profit ownership',
               'region_North': 'North Florida', 'region_Central': 'Central Florida'}
    rows += [(n, 'Home characteristics', meaning[n]) for n in static_names]
    return pd.DataFrame(rows, columns=['feature', 'group', 'meaning'])


def selecting(name, params, cols):
    """A model that sees only the chosen columns."""
    return make_pipeline(FunctionTransformer(lambda X, c=np.asarray(cols): X[:, c]), NEW_MODEL(name, params, -1))


def main():
    ids, P, act, tg = V10.setup()
    from bench.data import homes, static_matrix
    _, static_names = static_matrix(homes(ids))
    fd = feature_dictionary(static_names)
    blocks = V10.FEATURE_SETS['All sets']
    tuned = json.loads((OUT / 'tuned.json').read_text())['chosen']
    strat = json.loads((OUT / 'strategy.json').read_text())['choice']
    xparams = tuned['XGBoost|pooled']['params']

    # Training-only split, pooled shared scaling, 1 day ahead (same rows as the block importance in step 10).
    fit_last, hold_last = P.idx('2025-06-30'), P.idx(V10.VAL['fit_end'])
    srcs = E.sources_for(blocks)
    sc = P.scalers(fit_last, srcs)
    Xtr, ytr, Xho, yho = [], [], [], []
    for j in range(P.n):
        mu = {s: E._mu_sd(sc, s, 'pooled', j) for s in srcs}
        ser = {s: (P.Y[s][:, j] - mu[s][0]) / mu[s][1] for s in srcs}
        X, y = E._rows(P, ser, j, hold_last, 1, blocks, srcs)
        n_tr = len(E._rows(P, ser, j, fit_last, 1, blocks, srcs)[1])
        Xtr.append(X[:n_tr]); ytr.append(y[:n_tr]); Xho.append(X[n_tr:]); yho.append(y[n_tr:])
    Xtr, ytr, Xho, yho = map(np.concatenate, (Xtr, ytr, Xho, yho))
    assert Xtr.shape[1] == len(fd), (Xtr.shape, len(fd))
    print('rows', Xtr.shape, Xho.shape, flush=True)

    # 2a. Spearman correlation with the target (training rows).
    fd['spearman_with_target'] = [spearmanr(Xtr[:, i], ytr).statistic if Xtr[:, i].std() > 0 else 0.0
                                  for i in range(Xtr.shape[1])]
    # 2b. Permutation importance per feature.
    m = E.new_model('XGBoost', xparams, -1).fit(Xtr, ytr)
    base = float(np.abs(m.predict(Xho) - yho).mean())
    rng = np.random.default_rng(17)
    imp = []
    for i in range(Xho.shape[1]):
        inc = []
        for _ in range(3):
            Xp = Xho.copy()
            Xp[:, i] = Xp[rng.permutation(len(Xp)), i]
            inc.append(np.abs(m.predict(Xp) - yho).mean() - base)
        imp.append(float(np.mean(inc)))
    fd['permutation_importance'] = imp
    fd['importance_rank'] = fd.permutation_importance.rank(ascending=False, method='first').astype(int)

    # 3. Redundancy filter along the importance ranking.
    corr = np.abs(spearmanr(Xtr[rng.choice(len(Xtr), min(len(Xtr), 50000), replace=False)]).statistic)
    corr = np.nan_to_num(corr)
    kept, dropped_for = [], {}
    for i in fd.sort_values('importance_rank').index:
        hit = [k for k in kept if corr[i, k] > 0.95]
        if hit:
            dropped_for[i] = fd.feature[hit[0]]
        else:
            kept.append(i)
    fd['redundant_with'] = fd.index.map(dropped_for)

    # 4. Subset size on the hold-out.
    def ho_mae(cols):
        mm = E.new_model('XGBoost', xparams, -1).fit(Xtr[:, cols], ytr)
        return float(np.abs(mm.predict(Xho[:, cols]) - yho).mean())

    sizes = sorted({k for k in (5, 10, 15, 20, 30, 40) if k < len(kept)} | {len(kept)})
    curve = {k: ho_mae(kept[:k]) for k in sizes}
    curve_all = base
    k_star = next(k for k in sizes if curve[k] <= curve_all * 1.005)
    chosen = kept[:k_star]
    fd['selected'] = fd.index.isin(chosen)
    print('hold-out scaled MAE by k', {k: round(v, 5) for k, v in curve.items()}, 'all', round(curve_all, 5),
          'k*', k_star, flush=True)

    # 5. Validation check: chosen subset vs all features.
    val = {}
    for name in ('XGBoost', 'Ridge'):
        params = tuned[f'{name}|pooled']['params']
        st = strat[f'{name}|pooled']['strategy']
        for label, cols in (('All 81 features', list(range(len(fd)))), (f'Screened subset ({k_star})', chosen)):
            E.new_model = (lambda n, p, j=1, c=cols: selecting(n, p, c))
            try:
                p = E.fit_predict(name, params, 'pooled', blocks, st, P, V10.VAL['fit_end'], V10.VAL['origins'])
            finally:
                E.new_model = NEW_MODEL
            pm, _, _ = V10.mean_mae({f'{name}|{label}': p.astype(np.float32).astype(float)}, act, tg, ids)
            val[f'{name} pooled | {label}'] = {str(k): round(float(v), 4) for k, v in pm.iloc[0].items()}
            print(name, label, val[f'{name} pooled | {label}'], flush=True)

    fd = fd.sort_values('importance_rank')
    fd.to_csv(OUT / 'feature_screening.csv', index=False)
    grp = fd.groupby('group').agg(features=('feature', 'size'), selected=('selected', 'sum'),
                                  best_rank=('importance_rank', 'min')).sort_values('best_rank')
    out = {'rule': 'rank by permutation importance (pooled XGBoost, fit Jan-Jun 2025, hold-out Jul-Sep 2025); '
                   'drop features with |Spearman| > 0.95 to a higher-ranked kept feature; smallest top-k within '
                   '0.5% of all-feature hold-out MAE',
           'pool_size': len(fd), 'after_redundancy_filter': len(kept), 'k_selected': k_star,
           'holdout_scaled_MAE_by_k': {str(k): round(v, 5) for k, v in curve.items()},
           'holdout_scaled_MAE_all': round(curve_all, 5),
           'selected_features': fd[fd.selected].feature.tolist(),
           'selected_by_group': grp.selected.astype(int).to_dict(),
           'pool_by_group': grp.features.astype(int).to_dict(),
           'validation_MAE': val}
    (OUT / 'feature_screening.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'selected_features'}, indent=1))
    print(fd.head(25).to_string())


if __name__ == '__main__':
    main()
