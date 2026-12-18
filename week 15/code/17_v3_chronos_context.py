"""Benchmark v3 ablation: does Chronos-Bolt win because of the model or because it reads more history?

The main Chronos run reads all history up to the forecast day (up to ~18 months in 2026). The trained
models see a 28-day window (14 days for the neural networks), although they are fitted on all of 2025.
Here Chronos is rerun, zero-shot and with the same pinned revision, using only the last 28 or 14 days
as context. This is an ablation for interpretation, not a new candidate: nothing is selected from it and
the locked candidate list is unchanged.

Scoring: validation (targets Oct 7 - Dec 31, 2025) on pairs with a valid actual; 2026 periods on the same
pairs as 12_v3_analysis.py (every locked candidate has a forecast and the actual is valid).
Run: week 15/code/run_v3.sh 17_v3_chronos_context.py
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from common import ROOT, VAL, actuals, cohort_ids, dump, load_panel

os.environ.setdefault('HF_HUB_OFFLINE', '1')
V = ROOT / 'week 15/visualizations/v3'
OUT = V / 'ablation'
CONTEXTS = (28, 14)
HORIZONS = (1, 3, 7)
PERIODS = {'Jan–Mar 2026': ('2026-01-07', '2026-03-31'), 'Apr–Jun 2026': ('2026-04-07', '2026-06-30')}


def forecast(pipe, y, dates, origins, ctx_len, batch=2048):
    o_idx = dates.get_indexer(pd.DatetimeIndex(origins))
    jobs = [(j, k, o) for j in range(y.shape[1]) for k, o in enumerate(o_idx)]
    out = np.full((y.shape[1], len(o_idx), len(HORIZONS)), np.nan)
    for b in range(0, len(jobs), batch):
        chunk = jobs[b:b + batch]
        ctx = [torch.tensor(y[max(0, o + 1 - ctx_len):o + 1, j], dtype=torch.float32) for j, _, o in chunk]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=7, quantile_levels=[0.5])
        med = q[:, :, 0].numpy()
        for (j, k, _), m in zip(chunk, med):
            out[j, k] = [m[h - 1] for h in HORIZONS]
    return np.maximum(out, 0)


def mae(p, act, mask):
    return [float(np.abs(p - act)[:, :, k][mask[:, :, k]].mean()) for k in range(len(HORIZONS))]


def main():
    from chronos import BaseChronosPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    add = json.loads((V / 'final/lock_v3_addendum.json').read_text())
    torch.set_num_threads(8)
    pipe = BaseChronosPipeline.from_pretrained(add['model_id'], revision=add['revision'], device_map='cpu',
                                               torch_dtype=torch.float32)
    ids = cohort_ids()
    res = {}

    # Validation.
    pan = load_panel(VAL['quarters'], ids)
    act, _ = actuals(pan, VAL['origins'])
    y = np.vstack([pan['cna'].to_numpy(float), np.full((7, len(ids)), np.nan)])
    full = np.load(V / 'validation/predictions/fm__Chronos-Bolt.npz')['pred'].astype(float)
    preds = {'all history': full}
    for c in CONTEXTS:
        preds[f'last {c} days'] = forecast(pipe, y, pan['cna'].index, VAL['origins'], c)
        np.savez_compressed(OUT / f'chronos_ctx{c}_validation.npz', pred=preds[f'last {c} days'].astype(np.float32))
        print('validation', c, flush=True)
    mask = np.isfinite(act) & np.all([np.isfinite(p) for p in preds.values()], axis=0)
    res['Oct–Dec 2025 (validation)'] = {k: mae(p, act, mask) for k, p in preds.items()}

    # 2026, on the analysis pairs.
    lock = json.loads((V / 'final/lock_v3.json').read_text())
    pan = load_panel(('2025q1', '2025q2', '2025q3', '2025q4', '2026q1', '2026q2'), ids)
    origins = pd.date_range(*lock['origins'])
    act, tg = actuals(pan, origins)
    y = np.vstack([pan['cna'].to_numpy(float), np.full((7, len(ids)), np.nan)])
    locked = {}
    for f in sorted((V / 'final/forecasts').glob('*.npz')):
        z = np.load(f)
        locked[str(z['name'])] = z['pred'].astype(float)
    finite_all = np.isfinite(act) & np.all([np.isfinite(p) for p in locked.values()], axis=0)
    preds = {'all history': locked['Chronos-Bolt (zero-shot)']}
    for c in CONTEXTS:
        preds[f'last {c} days'] = forecast(pipe, y, pan['cna'].index, origins, c)
        np.savez_compressed(OUT / f'chronos_ctx{c}_2026.npz', pred=preds[f'last {c} days'].astype(np.float32))
        print('2026', c, flush=True)
    trained = [n for n in locked if n != 'Chronos-Bolt (zero-shot)']
    for per, (a, b) in PERIODS.items():
        m = finite_all & (tg >= np.datetime64(a)) & (tg <= np.datetime64(b))
        r = {k: mae(p, act, m) for k, p in preds.items()}
        tm = {n: mae(locked[n], act, m) for n in trained}
        best = {hz: min(tm, key=lambda n: tm[n][k]) for k, hz in enumerate(HORIZONS)}
        r['best trained model'] = [tm[best[hz]][k] for k, hz in enumerate(HORIZONS)]
        r['best trained model (name)'] = [best[hz] for hz in HORIZONS]
        res[per] = r
    dump(OUT / 'chronos_context.json', {'horizons': list(HORIZONS), 'MAE': res,
                                        'model': add['model_id'], 'revision': add['revision']})
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
