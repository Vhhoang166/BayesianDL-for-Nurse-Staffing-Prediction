"""Step 1: tune Ridge and random forest on the Oct-Dec 2025 validation period.

Fixed: 676 homes, CNA lags only, recursive forecasts, target dates Oct 7 - Dec 31.
Grid (one shared setting per model and scope, chosen by the lowest pooled MAE
averaged over 1, 3 and 7 days ahead):
  Ridge: alpha in {0.1, 1, 10, 100} (on standardized inputs)
  Random forest: min_samples_leaf in {3, 8, 20} x max_features in {1.0, 0.33}
The chosen setting is then also scored on validation, so validation MAE after
tuning is optimistic; the final check is the locked Apr-Jun 2026 test.

Run: python3 "week 15/code/01_validation_tune.py"
"""
import itertools
import time

import numpy as np

from common import (ROOT, SCOPES, VAL, actuals, baselines, cohort_ids, dump, fit_predict, load_panel,
                    pooled, score)

GRID = {'Ridge': [{'alpha': a} for a in (0.1, 1.0, 10.0, 100.0)],
        'RF': [{'min_samples_leaf': l, 'max_features': m} for l, m in itertools.product((3, 8, 20), (1.0, 0.33))]}


def tag(params):
    return ','.join(f'{k}={v}' for k, v in params.items())


def main():
    out = ROOT / 'week 15/visualizations/validation'
    (out / 'predictions').mkdir(parents=True, exist_ok=True)
    ids = cohort_ids()
    panel = load_panel(VAL['quarters'], ids)
    act, tg = actuals(panel, VAL['origins'])
    preds, runtime = dict(baselines(panel, VAL['origins'])), {}
    for family, grid in GRID.items():
        for scope in SCOPES:
            for params in grid:
                name = f'{family} | {scope} | {tag(params)}'
                t0 = time.perf_counter()
                preds[name] = fit_predict(family, params, scope, 'CNA lags', 'recursive', panel, VAL['fit_end'],
                                          VAL['origins'])
                runtime[name] = round(time.perf_counter() - t0, 1)
                print(name, runtime[name], 's', flush=True)
    fm, common = score(preds, act, tg, *VAL['targets'], ids)
    assert (common.sum((0, 1)) == 676 * 86).all()
    pm = pooled(fm)
    pm.to_csv(out / 'tuning_pooled.csv', index=False)
    fm.to_csv(out / 'tuning_by_facility.csv.gz', index=False)
    wide = pm.pivot(index='method', columns='horizon', values='MAE')
    wide['mean_MAE'] = wide.mean(1)
    chosen = {}
    for family, grid in GRID.items():
        for scope in SCOPES:
            cand = {tag(p): p for p in grid}
            scores = {t: float(wide.loc[f'{family} | {scope} | {t}', 'mean_MAE']) for t in cand}
            best = min(scores, key=scores.get)
            chosen[f'{family} | {scope}'] = {'family': family, 'scope': scope, 'params': cand[best],
                                             'mean_validation_MAE': round(scores[best], 4),
                                             'all_candidates': {k: round(v, 4) for k, v in scores.items()}}
            np.savez_compressed(out / 'predictions' / f'{family}_{scope.replace(" ", "_")}_rec_cna.npz',
                                pred=preds[f'{family} | {scope} | {best}'].astype(np.float32))
    for b in ('Persistence', 'Seasonal naive'):
        np.savez_compressed(out / 'predictions' / f'{b.replace(" ", "_")}.npz', pred=preds[b].astype(np.float32))
    dump(out / 'tuned_settings.json', {'rule': 'lowest pooled validation MAE averaged over H1, H3, H7',
                                       'grid': {k: [tag(p) for p in v] for k, v in GRID.items()},
                                       'chosen': chosen, 'runtime_seconds': runtime})
    print(wide.round(3).sort_values('mean_MAE').to_string())
    print({k: (v['params'], v['mean_validation_MAE']) for k, v in chosen.items()})


if __name__ == '__main__':
    main()
