"""Shared pieces for the Week 15 benchmark (validation, refit, calibration, test).

Design carried over from Week 14:
- Cohort: the 676 IDs in week 14/visualizations/cohort/cohort_ids.txt.
- Outcome y = 60 * Hrs_CNA / MDScensus (CNA minutes per resident-day).
- Inputs end at the forecast day (origin); 14-day window; horizons 1, 3, 7.
- A facility-day is valid when MDScensus > 0 and Hrs_CNA is present and >= 0.
  Invalid days are NaN. A forecast is made only if every input it needs is
  observed; otherwise it is NaN for every method (same pairs for all methods).
- Scopes: Local (one model per home, home's own scaling), Global shared scaling
  (one statewide mean/SD per input source), Global per-home scaling (each home's
  own mean/SD). Scaling is fitted on training days only.
- Strategies: recursive (one-step model, predictions fed back) and direct (a
  separate model per horizon; H1 is the same one-step model in both).
- In recursive mode, extra input sources (census, RN, LPN) are unknown after the
  origin and are held at their last observed value inside a path.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 14
HORIZONS = (1, 3, 7)
MAX_H = 7
SCOPES = ('Local', 'Global shared scaling', 'Global per-home scaling')
FEATURES = {
    'CNA lags': {'sources': ('cna',), 'summaries': False},
    'CNA lags + summaries': {'sources': ('cna',), 'summaries': True},
    'CNA lags + census/RN/LPN lags': {'sources': ('cna', 'census', 'rn', 'lpn'), 'summaries': False},
}
COHORT_FILE = ROOT / 'week 14/visualizations/cohort/cohort_ids.txt'
COHORT_TABLE = ROOT / 'week 14/visualizations/cohort/cohort_2025.csv'
RF_TREES = 80
SEED = 17


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + '\n')


def cohort_ids():
    ids = COHORT_FILE.read_text().split()
    assert len(ids) == 676 == len(set(ids))
    return ids


def cohort_meta(ids):
    m = pd.read_csv(COHORT_TABLE, dtype={'PROVNUM': str}).set_index('PROVNUM').loc[ids]
    m['ownership'] = m.ownership_type.str.split(' - ').str[0]
    m['rating'] = m.overall_rating.map(lambda r: 'missing' if pd.isna(r) else f'{int(r)} star')
    return m[['size_group', 'ownership', 'rating', 'certified_beds']]


def quarter_range(q):
    year, n = int(q[:4]), int(q[-1])
    start = pd.Timestamp(year=year, month=3 * n - 2, day=1)
    return start, start + pd.offsets.QuarterEnd(0)


def load_panel(quarters, ids):
    """Daily matrices [date x facility] for every calendar day of the quarters."""
    frames = []
    for q in quarters:
        f = pd.read_csv(ROOT / f'dataset/pbj_fl_{q}.csv', dtype=str,
                        usecols=['PROVNUM', 'WorkDate', 'MDScensus', 'Hrs_CNA', 'Hrs_RN', 'Hrs_LPN'])
        frames.append(f[f.PROVNUM.isin(ids)])
    d = pd.concat(frames, ignore_index=True)
    assert not d.duplicated(['PROVNUM', 'WorkDate']).any()
    d['date'] = pd.to_datetime(d.WorkDate, format='%Y%m%d')
    census = pd.to_numeric(d.MDScensus, errors='coerce')
    num = {c: pd.to_numeric(d[c], errors='coerce') for c in ('Hrs_CNA', 'Hrs_RN', 'Hrs_LPN')}
    ok = (census > 0) & num['Hrs_CNA'].ge(0)
    d['cna'] = np.where(ok, 60 * num['Hrs_CNA'] / census, np.nan)
    d['census'] = np.where(ok, census, np.nan)
    for src, col in (('rn', 'Hrs_RN'), ('lpn', 'Hrs_LPN')):
        d[src] = np.where(ok & num[col].ge(0), 60 * num[col] / census, np.nan)
    calendar = pd.date_range(quarter_range(quarters[0])[0], quarter_range(quarters[-1])[1])
    panel = {s: d.pivot(index='date', columns='PROVNUM', values=s).reindex(index=calendar, columns=ids)
             for s in ('cna', 'census', 'rn', 'lpn')}
    return panel


def scalers(panel, fit_end, sources):
    """Mean/SD per source from training days: per home [n] and statewide scalar."""
    out = {}
    for s in sources:
        a = panel[s].loc[:fit_end].to_numpy()
        out[s] = {'home_mu': np.nanmean(a, 0), 'home_sd': np.maximum(np.nanstd(a, 0), 1e-8),
                  'all_mu': float(np.nanmean(a)), 'all_sd': float(max(np.nanstd(a), 1e-8))}
    return out


def scale_for(scope, sc, s, j=None):
    """(mu, sd) for source s under a scope; per home j for Local and per-home scaling."""
    if scope == 'Global shared scaling':
        return sc[s]['all_mu'], sc[s]['all_sd']
    if j is None:
        return sc[s]['home_mu'], sc[s]['home_sd']
    return sc[s]['home_mu'][j], sc[s]['home_sd'][j]


def features(wins, spec):
    """wins: dict source -> scaled windows [n, 14] (oldest first). Returns [n, k]."""
    parts = [wins[s] for s in spec['sources']]
    if spec['summaries']:
        c = wins['cna']
        w7 = c[:, -7:]
        parts.append(np.column_stack([w7.mean(1), c.mean(1), w7.std(1), np.ptp(w7, axis=1)]))
    return np.concatenate(parts, axis=1)


def train_rows(series, fit_last, h, spec):
    """series: dict source -> scaled 1-D array; rows with window ending t, target t+h <= fit_last."""
    srcs = spec['sources']
    n_t = fit_last + 1 - h - (WINDOW - 1)
    if n_t <= 0:
        return np.empty((0, 1)), np.empty(0)
    wins = {s: np.lib.stride_tricks.sliding_window_view(series[s][:fit_last + 1 - h], WINDOW) for s in srcs}
    target = series['cna'][WINDOW - 1 + h:fit_last + 1]
    X = features(wins, spec)
    keep = np.isfinite(X).all(1) & np.isfinite(target)
    return X[keep], target[keep]


def origin_windows(series, o_idx, spec):
    return {s: np.stack([series[s][i - WINDOW + 1:i + 1] for i in o_idx]) for s in spec['sources']}


def roll(wins, new_cna):
    out = {s: np.column_stack([w[:, 1:], w[:, -1]]) for s, w in wins.items()}  # hold last value
    out['cna'] = np.column_stack([wins['cna'][:, 1:], new_cna])
    return out


class Fitted:
    """A model per horizon key: 'rec' (one-step, recursive) or 1/3/7 (direct)."""

    def __init__(self, family, params, n_jobs):
        self.family, self.params, self.n_jobs = family, params, n_jobs

    def new(self):
        if self.family == 'Ridge':
            return Ridge(alpha=self.params['alpha'])
        if self.family == 'RF':
            return RandomForestRegressor(n_estimators=RF_TREES, min_samples_leaf=self.params['min_samples_leaf'],
                                         max_features=self.params['max_features'], random_state=SEED,
                                         n_jobs=self.n_jobs)
        raise ValueError(self.family)


def forecast(models, wins, spec, strategy):
    """Scaled forecasts [n, 3] for HORIZONS from origin windows."""
    n = len(wins['cna'])
    out = np.full((n, len(HORIZONS)), np.nan)
    ok = np.all([np.isfinite(w).all(1) for w in wins.values()], axis=0)
    if not ok.any():
        return out
    w = {s: v[ok] for s, v in wins.items()}
    if strategy == 'direct':
        for k, h in enumerate(HORIZONS):
            out[ok, k] = models[h].predict(features(w, spec))
        return out
    path = []
    for step in range(1, MAX_H + 1):
        p = models['rec'].predict(features(w, spec))
        path.append(p)
        w = roll(w, p)
    for k, h in enumerate(HORIZONS):
        out[ok, k] = path[h - 1]
    return out


def keys_for(strategy):
    return ['rec'] if strategy == 'recursive' else list(HORIZONS)


def _local_one(j, family, params, spec, strategy, panel_np, sc, fit_last, o_idx):
    srcs = spec['sources']
    mu = {s: scale_for('Local', sc, s, j) for s in srcs}
    series = {s: (panel_np[s][:, j] - mu[s][0]) / mu[s][1] for s in srcs}
    proto = Fitted(family, params, 1)
    models = {}
    for key in keys_for(strategy):
        h = 1 if key == 'rec' else key
        X, y = train_rows(series, fit_last, h, spec)
        models[key] = proto.new().fit(X, y)
    pred = forecast(models, origin_windows(series, o_idx, spec), spec, strategy)
    return pred * mu['cna'][1] + mu['cna'][0], models, {s: [float(v) for v in mu[s]] for s in srcs}


def fit_predict(family, params, scope, spec_name, strategy, panel, fit_end, origins, n_jobs=-1,
                keep_models=False):
    """Forecasts [facility, origin, horizon] in CNA minutes, clipped at 0; NaN if inputs missing."""
    spec = FEATURES[spec_name]
    srcs = spec['sources']
    dates = panel['cna'].index
    fit_last = int(dates.get_loc(pd.Timestamp(fit_end)))
    o_idx = dates.get_indexer(pd.DatetimeIndex(origins))
    assert (o_idx >= WINDOW - 1).all()
    panel_np = {s: panel[s].to_numpy() for s in srcs}
    nf = panel_np['cna'].shape[1]
    sc = scalers(panel, fit_end, srcs)
    store = {'family': family, 'params': params, 'scope': scope, 'features': spec_name, 'strategy': strategy}
    if scope == 'Local':
        res = Parallel(n_jobs=n_jobs)(delayed(_local_one)(j, family, params, spec, strategy, panel_np, sc,
                                                          fit_last, o_idx) for j in range(nf))
        pred = np.stack([r[0] for r in res])
        if keep_models:
            store['models'] = [r[1] for r in res]
            store['scaling'] = [r[2] for r in res]
    else:
        mu = {s: scale_for(scope, sc, s) for s in srcs}
        series_all = [{s: (panel_np[s][:, j] - (mu[s][0] if np.ndim(mu[s][0]) == 0 else mu[s][0][j]))
                       / (mu[s][1] if np.ndim(mu[s][1]) == 0 else mu[s][1][j]) for s in srcs} for j in range(nf)]
        proto = Fitted(family, params, n_jobs)
        models = {}
        for key in keys_for(strategy):
            h = 1 if key == 'rec' else key
            rows = [train_rows(sr, fit_last, h, spec) for sr in series_all]
            models[key] = proto.new().fit(np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]))
        wins = [origin_windows(sr, o_idx, spec) for sr in series_all]
        stacked = {s: np.concatenate([w[s] for w in wins]) for s in srcs}
        p = forecast(models, stacked, spec, strategy).reshape(nf, len(o_idx), len(HORIZONS))
        cm, cs = mu['cna']
        pred = p * (cs if np.ndim(cs) == 0 else cs[:, None, None]) + (cm if np.ndim(cm) == 0 else cm[:, None, None])
        if keep_models:
            store['models'] = models
            store['scaling'] = {s: ([float(v) for v in np.atleast_1d(mu[s][0])], [float(v) for v in np.atleast_1d(mu[s][1])])
                                for s in srcs}
    pred = np.maximum(pred, 0)
    return (pred, store) if keep_models else pred


def baselines(panel, origins):
    """Persistence and seasonal naive forecasts [facility, origin, horizon]."""
    y = panel['cna'].to_numpy()
    o_idx = panel['cna'].index.get_indexer(pd.DatetimeIndex(origins))
    pers = np.stack([np.repeat(y[o_idx, :].T[:, :, None], len(HORIZONS), axis=2)])[0]
    seas = np.stack([y[o_idx + h - 7, :].T for h in HORIZONS], axis=2)
    return {'Persistence': pers, 'Seasonal naive': seas}


def actuals(panel, origins):
    y = panel['cna']
    o = pd.DatetimeIndex(origins)
    out = np.stack([y.reindex(o + pd.Timedelta(days=h)).to_numpy().T for h in HORIZONS], axis=2)
    targets = np.stack([np.tile((o + pd.Timedelta(days=h)).to_numpy(), (y.shape[1], 1)) for h in HORIZONS], axis=2)
    return out, targets


def score(preds, actual, targets, t_start, t_end, ids):
    """Per-facility MAE/RMSE by method and horizon on pairs scored for every method."""
    in_range = (targets >= np.datetime64(t_start)) & (targets <= np.datetime64(t_end))
    common = in_range & np.isfinite(actual)
    for p in preds.values():
        common &= np.isfinite(p)
    rows = []
    for name, p in preds.items():
        err = np.where(common, np.abs(p - actual), np.nan)
        for k, h in enumerate(HORIZONS):
            e = err[:, :, k]
            n = np.isfinite(e).sum(1)
            rows.append(pd.DataFrame({'method': name, 'horizon': h, 'PROVNUM': ids, 'n_pairs': n,
                                      'mae': np.nanmean(e, 1), 'rmse': np.sqrt(np.nanmean(e ** 2, 1))}))
    return pd.concat(rows, ignore_index=True), common


def pooled(fm):
    """Pooled MAE/RMSE by method x horizon (weights = scored pairs)."""
    g = fm.assign(ae=fm.mae * fm.n_pairs, se=fm.rmse ** 2 * fm.n_pairs).groupby(['method', 'horizon'])
    out = g.agg(n=('n_pairs', 'sum'), ae=('ae', 'sum'), se=('se', 'sum'))
    out['MAE'] = out.ae / out.n
    out['RMSE'] = np.sqrt(out.se / out.n)
    return out[['n', 'MAE', 'RMSE']].reset_index()


def markdown(df):
    cells = [list(map(str, df.columns))] + df.astype(str).values.tolist()
    lines = ['| ' + ' | '.join(r) + ' |' for r in cells]
    return '\n'.join([lines[0], '| ' + ' | '.join('---' for _ in df.columns) + ' |', *lines[1:]])


# Validation design (identical to Week 14).
VAL = {'quarters': ('2025q1', '2025q2', '2025q3', '2025q4'), 'fit_end': '2025-09-30',
       'origins': pd.date_range('2025-09-30', '2025-12-30'), 'targets': ('2025-10-07', '2025-12-31')}
