"""First statewide benchmark on the Q4 2025 validation period (no 2026 data read).

Cohort: the 676 IDs in week 14/visualizations/cohort/cohort_ids.txt.
Outcome: y = 60 * Hrs_CNA / MDScensus (CNA minutes per resident-day).
Fit: target days Jan 15 - Sep 30 2025, each with the 14 preceding calendar days
as input (259 examples per facility; 175,084 pooled).
Forecasts: one origin per day from Sep 30 to Dec 30. Each origin uses actual
values up to and including the origin day; H3/H7 are recursive (earlier
predictions replace unknown future values; no future actuals inside a path).
Scoring: common target dates Oct 7 - Dec 31 (86 days) for H1, H3 and H7,
676 x 86 = 58,136 facility-date pairs per horizon.

Methods:
  persistence      y_hat(o+h) = y(o)
  seasonal naive   y_hat(o+h) = y(o+h-7)   (h <= 7, so always observed at o)
  Ridge / RF x three data scopes:
    Local                one model per facility, facility's own mean/SD scaling
    Global (raw scale)   one pooled model, one statewide mean/SD (an affine
                         rescaling, so effectively the original scale)
    Global (per-facility normalized)  one pooled model on series standardized
                         by each facility's own training mean/SD; predictions
                         are returned to each facility's scale
Settings are fixed (Ridge alpha 1 on standardized data; RF 80 trees, min leaf 8,
seed 17) and not tuned here. Predictions are clipped at 0 and scored in minutes.

Run from the project root:
    python3 "week 14/code/04_validation_benchmark.py"
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

WINDOW = 14
HORIZONS = (1, 3, 7)
MAX_H = max(HORIZONS)
FIT_END = pd.Timestamp('2025-09-30')
ORIGIN_START, ORIGIN_END = pd.Timestamp('2025-09-30'), pd.Timestamp('2025-12-30')
TARGET_START, TARGET_END = pd.Timestamp('2025-10-07'), pd.Timestamp('2025-12-31')
QUARTERS = ('2025q1', '2025q2', '2025q3', '2025q4')
RIDGE_ALPHA = 1.0
RF = dict(n_estimators=80, min_samples_leaf=8, max_features=1.0, random_state=17)
TIE = 0.5  # CNA minutes per resident-day; descriptive threshold only
SCOPES = ('Local', 'Global (raw scale)', 'Global (per-facility normalized)')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root, ids):
    frames = []
    for q in QUARTERS:
        f = pd.read_csv(root / f'dataset/pbj_fl_{q}.csv', dtype=str,
                        usecols=['PROVNUM', 'WorkDate', 'MDScensus', 'Hrs_CNA'])
        frames.append(f[f.PROVNUM.isin(ids)])
    d = pd.concat(frames, ignore_index=True)
    d['date'] = pd.to_datetime(d.WorkDate, format='%Y%m%d')
    census, cna = pd.to_numeric(d.MDScensus), pd.to_numeric(d.Hrs_CNA)
    assert (census > 0).all() and (cna >= 0).all()
    d['y'] = 60 * cna / census
    y = d.pivot(index='date', columns='PROVNUM', values='y').reindex(columns=ids)
    assert y.index.equals(pd.date_range('2025-01-01', '2025-12-31')), 'calendar gap'
    assert np.isfinite(y.to_numpy()).all()
    return y


def train_windows(series):
    w = np.lib.stride_tricks.sliding_window_view(series, WINDOW + 1)
    return w[:, :-1], w[:, -1]


def make_model(family, n_jobs=1):
    if family == 'Ridge':
        return Ridge(alpha=RIDGE_ALPHA)
    return RandomForestRegressor(**RF, n_jobs=n_jobs)


def recursive(model, x0):
    """x0: standardized inputs [n, 14], oldest first. Returns standardized paths [n, MAX_H]."""
    x = x0.copy()
    out = np.empty((len(x), MAX_H))
    for h in range(MAX_H):
        out[:, h] = model.predict(x)
        x = np.column_stack([x[:, 1:], out[:, h]])
    return out


def fit_local(family, tr, x0, mu, sd):
    model = make_model(family).fit((tr[0] - mu) / sd, (tr[1] - mu) / sd)
    return recursive(model, (x0 - mu) / sd) * sd + mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--jobs', type=int, default=-1)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out = root / 'week 14/visualizations/benchmark_validation'
    out.mkdir(parents=True, exist_ok=True)
    cohort_file = root / 'week 14/visualizations/cohort/cohort_ids.txt'
    ids = cohort_file.read_text().split()
    assert len(ids) == 676 == len(set(ids))
    meta = pd.read_csv(root / 'week 14/visualizations/cohort/cohort_2025.csv', dtype={'PROVNUM': str})
    size = meta.set_index('PROVNUM').loc[ids, 'size_group']

    y = load(root, ids)
    dates = y.index
    Y = y.to_numpy()  # [365 days, 676 facilities]
    fit_rows = int((dates <= FIT_END).sum())
    origins = pd.date_range(ORIGIN_START, ORIGIN_END)
    o_idx = dates.get_indexer(origins)

    # Training data and per-facility scaling (training days only).
    train = [train_windows(Y[:fit_rows, j]) for j in range(len(ids))]
    mu = Y[:fit_rows].mean(0)
    sd = np.maximum(Y[:fit_rows].std(0), 1e-8)
    # Inputs at each origin: actual values y(o-13..o), oldest first. [facility, origin, 14]
    X0 = np.stack([np.stack([Y[i - WINDOW + 1:i + 1, j] for i in o_idx]) for j in range(len(ids))])

    preds, runtime = {}, {}
    # Baselines.
    last = np.stack([Y[o_idx, j] for j in range(len(ids))])  # [facility, origin]
    preds['Persistence'] = np.repeat(last[:, :, None], MAX_H, axis=2)
    seasonal = np.empty_like(preds['Persistence'])
    for h in range(1, MAX_H + 1):
        seasonal[:, :, h - 1] = np.stack([Y[o_idx + h - 7, j] for j in range(len(ids))])
    preds['Seasonal naive'] = seasonal

    nf, no = len(ids), len(origins)
    for family in ('Ridge', 'RF'):
        # Local: one model per facility.
        t0 = time.perf_counter()
        local = Parallel(n_jobs=a.jobs)(delayed(fit_local)(family, train[j], X0[j], mu[j], sd[j])
                                        for j in range(nf))
        preds[f'{family} | Local'] = np.stack(local)
        runtime[f'{family} | Local'] = round(time.perf_counter() - t0, 1)

        Xtr = np.concatenate([t[0] for t in train])
        ytr = np.concatenate([t[1] for t in train])
        fac = np.repeat(np.arange(nf), len(train[0][1]))
        # Global on the raw scale (one statewide mean/SD).
        t0 = time.perf_counter()
        gm, gs = float(Y[:fit_rows].mean()), float(Y[:fit_rows].std())
        model = make_model(family, a.jobs).fit((Xtr - gm) / gs, (ytr - gm) / gs)
        p = recursive(model, (X0.reshape(-1, WINDOW) - gm) / gs) * gs + gm
        preds[f'{family} | Global (raw scale)'] = p.reshape(nf, no, MAX_H)
        runtime[f'{family} | Global (raw scale)'] = round(time.perf_counter() - t0, 1)
        # Global on per-facility normalized series.
        t0 = time.perf_counter()
        model = make_model(family, a.jobs).fit((Xtr - mu[fac, None]) / sd[fac, None],
                                               (ytr - mu[fac]) / sd[fac])
        z0 = (X0 - mu[:, None, None]) / sd[:, None, None]
        p = recursive(model, z0.reshape(-1, WINDOW)).reshape(nf, no, MAX_H)
        preds[f'{family} | Global (per-facility normalized)'] = p * sd[:, None, None] + mu[:, None, None]
        runtime[f'{family} | Global (per-facility normalized)'] = round(time.perf_counter() - t0, 1)
        print(family, {k: v for k, v in runtime.items() if k.startswith(family)}, flush=True)

    # Long table on the common target dates.
    rows = []
    for method, P in preds.items():
        P = np.maximum(P, 0)
        for h in HORIZONS:
            tgt = origins + pd.Timedelta(days=h)
            keep = (tgt >= TARGET_START) & (tgt <= TARGET_END)
            t_idx = dates.get_indexer(tgt[keep])
            actual = Y[t_idx].T  # [facility, target]
            rows.append(pd.DataFrame({
                'method': method, 'horizon': h,
                'PROVNUM': np.repeat(ids, keep.sum()),
                'origin': np.tile(origins[keep], nf), 'target': np.tile(tgt[keep], nf),
                'actual': actual.ravel(), 'prediction': P[:, keep, h - 1].ravel()}))
    pr = pd.concat(rows, ignore_index=True)
    pr['abs_error'] = (pr.actual - pr.prediction).abs()
    counts = pr.groupby(['method', 'horizon']).size()
    assert counts.eq(nf * 86).all() and pr.prediction.notna().all(), counts
    assert pr.target.min() == TARGET_START and pr.target.max() == TARGET_END
    assert pr.groupby(['method', 'horizon']).target.nunique().eq(86).all()

    fm = (pr.groupby(['method', 'horizon', 'PROVNUM'])
            .agg(mae=('abs_error', 'mean'), rmse=('abs_error', lambda e: float(np.sqrt((e ** 2).mean()))))
            .reset_index())
    fm['size_group'] = fm.PROVNUM.map(size)
    order = list(preds)
    mae = fm.pivot_table(index='method', columns='horizon', values='mae').reindex(order)
    rmse = (pr.assign(se=pr.abs_error ** 2).groupby(['method', 'horizon']).se.mean() ** .5).unstack().reindex(order)
    table = pd.concat({'MAE': mae, 'RMSE': rmse}, axis=1).round(3)
    table.columns = [f'{m} H{h}' for m, h in table.columns]

    gains = []
    for family in ('Ridge', 'RF'):
        loc = fm[fm.method == f'{family} | Local'].set_index(['horizon', 'PROVNUM']).mae
        for scope in SCOPES[1:]:
            glo = fm[fm.method == f'{family} | {scope}'].set_index(['horizon', 'PROVNUM']).mae
            g = (loc - glo).rename('gain').reset_index()
            g['family'], g['global_scope'] = family, scope
            gains.append(g)
    gains = pd.concat(gains, ignore_index=True)
    gains['size_group'] = gains.PROVNUM.map(size)
    gains['result'] = np.select([gains.gain > TIE, gains.gain < -TIE], ['Global better', 'Global worse'], 'near tie')

    def summarize(df):
        return pd.Series({'facilities': len(df), 'mean_gain': df.gain.mean(), 'median_gain': df.gain.median(),
                          'global_better': int((df.result == 'Global better').sum()),
                          'near_tie': int((df.result == 'near tie').sum()),
                          'global_worse': int((df.result == 'Global worse').sum())})
    by = ['family', 'global_scope', 'horizon']
    gain_all = gains.groupby(by).apply(summarize, include_groups=False).reset_index()
    gain_all.insert(3, 'size_group', 'All')
    gain_size = gains.groupby(by + ['size_group']).apply(summarize, include_groups=False).reset_index()
    gain_table = pd.concat([gain_all, gain_size], ignore_index=True).round(3)

    pr.to_csv(out / 'validation_predictions.csv.gz', index=False)
    fm.to_csv(out / 'validation_metrics_by_facility.csv', index=False)
    table.to_csv(out / 'validation_summary.csv')
    gains.to_csv(out / 'local_global_gain_by_facility.csv', index=False)
    gain_table.to_csv(out / 'local_global_gain_summary.csv', index=False)
    protocol = {
        'cohort_file': str(cohort_file.relative_to(root)), 'cohort_sha256': sha(cohort_file),
        'facilities': nf, 'data_files': [f'dataset/pbj_fl_{q}.csv' for q in QUARTERS],
        'data_sha256': {q: sha(root / f'dataset/pbj_fl_{q}.csv') for q in QUARTERS},
        'reads_2026_data': False, 'window': WINDOW, 'fit_target_days': ['2025-01-15', str(FIT_END.date())],
        'examples_per_facility': len(train[0][1]), 'origins': [str(ORIGIN_START.date()), str(ORIGIN_END.date())],
        'common_targets': [str(TARGET_START.date()), str(TARGET_END.date())], 'target_days': 86,
        'pairs_per_horizon': nf * 86, 'horizons': HORIZONS, 'multi_step': 'recursive',
        'ridge_alpha': RIDGE_ALPHA, 'rf': RF, 'clip_at_zero': True, 'tie_threshold': TIE,
        'runtime_seconds': runtime, 'n_jobs': a.jobs, 'sklearn': sklearn.__version__,
    }
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(table.to_string())
    print(gain_table[gain_table.size_group == 'All'].to_string(index=False))
    print('runtime (s):', runtime)


if __name__ == '__main__':
    main()
