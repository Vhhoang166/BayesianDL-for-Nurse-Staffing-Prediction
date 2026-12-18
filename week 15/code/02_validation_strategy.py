"""Step 2: recursive vs direct forecasting on validation (Ridge and random forest).

Only the strategy changes: tuned settings from step 1, CNA lags only, same homes
and dates. Recursive uses one 1-day model and feeds its forecasts back in.
Direct fits a separate model for 3 and 7 days ahead. 1 day ahead is the same
model in both, so the choice uses the mean MAE at 3 and 7 days ahead, per
model and scope.

Run: python3 "week 15/code/02_validation_strategy.py"
"""
import json
import time

import numpy as np

from common import ROOT, VAL, actuals, cohort_ids, dump, fit_predict, load_panel, pooled, score


def main():
    out = ROOT / 'week 15/visualizations/validation'
    tuned = json.loads((out / 'tuned_settings.json').read_text())['chosen']
    ids = cohort_ids()
    panel = load_panel(VAL['quarters'], ids)
    act, tg = actuals(panel, VAL['origins'])
    preds, runtime = {}, {}
    for key, cfg in tuned.items():
        stem = f'{cfg["family"]}_{cfg["scope"].replace(" ", "_")}'
        preds[f'{key} | recursive'] = np.load(out / 'predictions' / f'{stem}_rec_cna.npz')['pred'].astype(float)
        t0 = time.perf_counter()
        p = fit_predict(cfg['family'], cfg['params'], cfg['scope'], 'CNA lags', 'direct', panel, VAL['fit_end'],
                        VAL['origins'])
        runtime[key] = round(time.perf_counter() - t0, 1)
        preds[f'{key} | direct'] = p.astype(np.float32).astype(float)  # same precision as stored forecasts
        np.savez_compressed(out / 'predictions' / f'{stem}_dir_cna.npz', pred=p.astype(np.float32))
        print(key, 'direct', runtime[key], 's', flush=True)
    fm, common = score(preds, act, tg, *VAL['targets'], ids)
    assert (common.sum((0, 1)) == 676 * 86).all()
    pm = pooled(fm)
    pm.to_csv(out / 'strategy_pooled.csv', index=False)
    fm.to_csv(out / 'strategy_by_facility.csv.gz', index=False)
    wide = pm.pivot(index='method', columns='horizon', values='MAE')
    choice = {}
    for key in tuned:
        r = wide.loc[f'{key} | recursive', [3, 7]].mean()
        d = wide.loc[f'{key} | direct', [3, 7]].mean()
        # Same 1-day model in both; stored forecasts are float32, so allow rounding.
        assert abs(wide.loc[f'{key} | recursive', 1] - wide.loc[f'{key} | direct', 1]) < 1e-3
        choice[key] = {'strategy': 'direct' if d < r else 'recursive',
                       'mean_MAE_H3_H7': {'recursive': round(r, 4), 'direct': round(d, 4)}}
    dump(out / 'strategy_choice.json', {'rule': 'lower pooled validation MAE averaged over H3 and H7',
                                        'choice': choice, 'runtime_seconds': runtime})
    print(wide.round(3).to_string())
    print(json.dumps(choice, indent=1))


if __name__ == '__main__':
    main()
