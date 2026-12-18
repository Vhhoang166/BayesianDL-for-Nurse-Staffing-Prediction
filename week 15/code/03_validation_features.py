"""Step 3: do extra inputs help? (Ridge and random forest, validation.)

Starting point per model and scope: tuned setting (step 1), chosen strategy
(step 2), CNA lags only. Two changes, each tried alone against that start:
  A. add four summaries of the CNA window (7-day mean, 14-day mean, 7-day SD,
     7-day range);
  B. add the last 14 days of resident count, RN minutes per resident-day and
     LPN minutes per resident-day.
In recursive mode the extra sources are held at their last observed value
after the forecast day (their future values are unknown). The input set kept
for each model and scope is the one with the lowest pooled MAE averaged over
1, 3 and 7 days ahead.

Run: python3 "week 15/code/03_validation_features.py"
"""
import json
import time

import numpy as np

from common import ROOT, VAL, actuals, cohort_ids, dump, fit_predict, load_panel, pooled, score

SHORT = {'CNA lags': 'cna', 'CNA lags + summaries': 'cna_summ', 'CNA lags + census/RN/LPN lags': 'cna_exo'}


def main():
    out = ROOT / 'week 15/visualizations/validation'
    tuned = json.loads((out / 'tuned_settings.json').read_text())['chosen']
    strat = json.loads((out / 'strategy_choice.json').read_text())['choice']
    ids = cohort_ids()
    panel = load_panel(VAL['quarters'], ids)
    act, tg = actuals(panel, VAL['origins'])
    preds, runtime = {}, {}
    for key, cfg in tuned.items():
        strategy = strat[key]['strategy']
        stem = f'{cfg["family"]}_{cfg["scope"].replace(" ", "_")}_{strategy[:3]}'
        preds[f'{key} | CNA lags'] = np.load(out / 'predictions' / f'{stem}_cna.npz')['pred'].astype(float)
        for spec in ('CNA lags + summaries', 'CNA lags + census/RN/LPN lags'):
            t0 = time.perf_counter()
            p = fit_predict(cfg['family'], cfg['params'], cfg['scope'], spec, strategy, panel, VAL['fit_end'],
                            VAL['origins'])
            runtime[f'{key} | {spec}'] = round(time.perf_counter() - t0, 1)
            preds[f'{key} | {spec}'] = p
            np.savez_compressed(out / 'predictions' / f'{stem}_{SHORT[spec]}.npz', pred=p.astype(np.float32))
            print(key, spec, runtime[f'{key} | {spec}'], 's', flush=True)
    fm, common = score(preds, act, tg, *VAL['targets'], ids)
    pairs = common.sum((0, 1))
    pm = pooled(fm)
    pm.to_csv(out / 'features_pooled.csv', index=False)
    fm.to_csv(out / 'features_by_facility.csv.gz', index=False)
    wide = pm.pivot(index='method', columns='horizon', values='MAE')
    wide['mean_MAE'] = wide.mean(1)
    choice = {}
    for key in tuned:
        scores = {s: float(wide.loc[f'{key} | {s}', 'mean_MAE']) for s in SHORT}
        choice[key] = {'features': min(scores, key=scores.get), 'strategy': strat[key]['strategy'],
                       'mean_MAE': {k: round(v, 4) for k, v in scores.items()}}
    dump(out / 'features_choice.json', {'rule': 'lowest pooled validation MAE averaged over H1, H3, H7',
                                        'scored_pairs_per_horizon': pairs.tolist(), 'choice': choice,
                                        'runtime_seconds': runtime})
    print('pairs', pairs)
    print(wide.round(3).to_string())
    print(json.dumps(choice, indent=1))


if __name__ == '__main__':
    main()
