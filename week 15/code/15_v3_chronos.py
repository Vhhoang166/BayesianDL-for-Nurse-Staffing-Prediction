"""Benchmark v3 add-on: Chronos-Bolt, a pretrained time-series foundation model, used zero-shot.

No training or tuning on our data, so nothing is chosen on validation. The model reads each home's
CNA series up to the forecast day (all available history, NaN for invalid days) and returns
quantile forecasts for the next 7 days; we use the median as the point forecast. Intervals are
built with the same split-conformal rule as every other model.
Added after lock_v3 was written: an addendum (model id and revision) is saved before 2026 is scored.

Run: week 15/code/run_v3.sh 15_v3_chronos.py --period validation|final
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from common import ROOT, VAL, cohort_ids, dump, load_panel

MODEL_ID = 'amazon/chronos-bolt-small'
HORIZONS = (1, 3, 7)


def forecast(pipe, y, dates, origins, batch=1024):
    o_idx = dates.get_indexer(pd.DatetimeIndex(origins))
    jobs = [(j, k, o) for j in range(y.shape[1]) for k, o in enumerate(o_idx)]
    out = np.full((y.shape[1], len(o_idx), len(HORIZONS)), np.nan)
    for b in range(0, len(jobs), batch):
        chunk = jobs[b:b + batch]
        ctx = [torch.tensor(y[:o + 1, j], dtype=torch.float32) for j, _, o in chunk]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=7, quantile_levels=[0.5])
        med = q[:, :, 0].numpy()
        for (j, k, _), m in zip(chunk, med):
            out[j, k] = [m[h - 1] for h in HORIZONS]
        print(f'{min(b + batch, len(jobs))}/{len(jobs)}', flush=True)
    return np.maximum(out, 0)


def main():
    from chronos import BaseChronosPipeline
    from huggingface_hub import HfApi
    ap = argparse.ArgumentParser()
    ap.add_argument('--period', required=True, choices=['validation', 'final'])
    a = ap.parse_args()
    torch.set_num_threads(8)
    revision = HfApi().model_info(MODEL_ID).sha
    pipe = BaseChronosPipeline.from_pretrained(MODEL_ID, revision=revision, device_map='cpu', torch_dtype=torch.float32)
    ids = cohort_ids()
    if a.period == 'validation':
        pan = load_panel(VAL['quarters'], ids)
        out = ROOT / 'week 15/visualizations/v3/validation/predictions/fm__Chronos-Bolt.npz'
        origins = VAL['origins']
    else:
        add = ROOT / 'week 15/visualizations/v3/final/lock_v3_addendum.json'
        dump(add, {'written_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                   'candidate': 'Chronos-Bolt (zero-shot)', 'model_id': MODEL_ID, 'revision': revision,
                   'family': 'Foundation model', 'scope': 'zero-shot', 'point_forecast': 'median of quantile forecast',
                   'context': 'all history up to the forecast day', 'note': 'no training or tuning on our data'})
        pan = load_panel(('2025q1', '2025q2', '2025q3', '2025q4', '2026q1', '2026q2'), ids)
        out = ROOT / 'week 15/visualizations/v3/final/forecasts/Chronos-Bolt_(zero-shot).npz'
        origins = pd.date_range('2025-12-31', '2026-06-29')
    y = pan['cna'].to_numpy(float)
    y = np.vstack([y, np.full((7, y.shape[1]), np.nan)])  # room for targets past the panel end
    p = forecast(pipe, y, pan['cna'].index, origins)
    np.savez_compressed(out, pred=p.astype(np.float32), name='Chronos-Bolt (zero-shot)')
    print('saved', out, 'revision', revision)


if __name__ == '__main__':
    main()
