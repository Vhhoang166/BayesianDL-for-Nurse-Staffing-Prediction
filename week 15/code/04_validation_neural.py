"""Step 4: MLP and LSTM on validation (needs PyTorch).

Scopes: one home (Local), all homes with shared scaling, all homes with
per-home scaling. CNA lags only, recursive, same homes and dates as steps 1-3.
Not tuned beyond Week 13's selected width (16). The forecast is the mean of
three seeds; the spread across seeds is reported separately.

Run: python3 "week 15/code/04_validation_neural.py"
"""
import time

import numpy as np

from common import ROOT, SCOPES, VAL, actuals, cohort_ids, dump, load_panel, pooled, score
from neural import SEEDS, fit_predict_neural


def main():
    out = ROOT / 'week 15/visualizations/validation'
    ids = cohort_ids()
    panel = load_panel(VAL['quarters'], ids)
    act, tg = actuals(panel, VAL['origins'])
    preds, seed_preds, runtime = {}, {}, {}
    for family in ('MLP', 'LSTM'):
        for scope in SCOPES:
            key = f'{family} | {scope}'
            t0 = time.perf_counter()
            mean, per = fit_predict_neural(family, scope, panel, VAL['fit_end'], VAL['origins'])
            runtime[key] = round(time.perf_counter() - t0, 1)
            preds[key] = mean
            for s, p in zip(SEEDS, per):
                seed_preds[f'{key} | seed {s}'] = p
            np.savez_compressed(out / 'predictions' / f'{family}_{scope.replace(" ", "_")}_rec_cna.npz',
                                pred=mean.astype(np.float32), per_seed=per.astype(np.float32))
            print(key, runtime[key], 's', flush=True)
    fm, common = score({**preds, **seed_preds}, act, tg, *VAL['targets'], ids)
    assert (common.sum((0, 1)) == 676 * 86).all()
    pm = pooled(fm)
    pm.to_csv(out / 'neural_pooled.csv', index=False)
    fm[~fm.method.str.contains('seed')].to_csv(out / 'neural_by_facility.csv.gz', index=False)
    dump(out / 'neural_runtime.json', runtime)
    print(pm.pivot(index='method', columns='horizon', values='MAE').round(3).to_string())


if __name__ == '__main__':
    main()
