"""Benchmark v3 engine: features, scaling, ML model zoo, local/pooled fitting, recursive/direct forecasts.

Conventions (same as Week 15):
- Windows end on the forecast day (origin) and use only data up to that day.
- History window: 28 days (needed by rolling and frequency features); lag features use the last 14.
- Training rows: window end e, target e + h, with e >= 27 and e + h <= last fit day.
- Scaling per input source, fitted on training days only: per home (local, pooled per-home) or
  statewide (pooled shared). Home characteristics are standardized once.
- A forecast is made only if every input it needs is observed; otherwise NaN.
- Recursive: one 1-day model, forecasts fed back; other sources held at last value.
- Direct: one model per horizon 1, 3, 7.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import calendar

HIST = 28
LAGS = 14
HORIZONS = (1, 3, 7)
MAX_H = 7
SEED = 17
BLOCKS = ('lags', 'roll', 'cal', 'freq', 'ops', 'static')
EXO = ('census', 'rn', 'lpn')


# ---------------------------------------------------------------- features
def make_features(w, blocks, cal_rows, static_rows):
    """w: dict source -> scaled windows (cna [n, 28]; census/rn/lpn [n, 14])."""
    c = w['cna']
    parts = []
    if 'lags' in blocks:
        parts.append(c[:, -LAGS:])
    if 'roll' in blocks:
        parts.append(np.column_stack([c[:, -7:].mean(1), c[:, -14:].mean(1), c.mean(1), c[:, -7:].std(1), c.std(1),
                                      c[:, -7:].min(1), c[:, -7:].max(1)]))
    if 'cal' in blocks:
        parts.append(cal_rows)
    if 'freq' in blocks:
        t = np.arange(HIST)
        f = []
        for k in (4, 8):  # 7-day and 3.5-day cycles in a 28-day window
            f += [(c * np.cos(2 * np.pi * k * t / HIST)).mean(1), (c * np.sin(2 * np.pi * k * t / HIST)).mean(1)]
        parts.append(np.column_stack(f))
    if 'ops' in blocks:
        parts += [w[s] for s in EXO]
    if 'static' in blocks:
        parts.append(static_rows)
    return np.concatenate(parts, axis=1)


def sources_for(blocks):
    return ('cna',) + (EXO if 'ops' in blocks else ())


# ---------------------------------------------------------------- models
def new_model(name, params, n_jobs=1):
    from sklearn import ensemble, linear_model, tree
    p = dict(params)
    if name == 'OLS':
        return linear_model.LinearRegression()
    if name == 'Ridge':
        return linear_model.Ridge(alpha=p['alpha'])
    if name == 'Lasso':
        return linear_model.Lasso(alpha=p['alpha'], max_iter=5000)
    if name == 'ElasticNet':
        return linear_model.ElasticNet(alpha=p['alpha'], l1_ratio=0.5, max_iter=5000)
    if name == 'CART':
        return tree.DecisionTreeRegressor(min_samples_leaf=p['min_samples_leaf'], random_state=SEED)
    if name == 'Bagging':
        return ensemble.BaggingRegressor(tree.DecisionTreeRegressor(min_samples_leaf=p['min_samples_leaf']),
                                         n_estimators=50, random_state=SEED, n_jobs=n_jobs)
    if name == 'RF':
        return ensemble.RandomForestRegressor(n_estimators=80, min_samples_leaf=p['min_samples_leaf'],
                                              max_features=p['max_features'], random_state=SEED, n_jobs=n_jobs)
    if name == 'ExtraTrees':
        return ensemble.ExtraTreesRegressor(n_estimators=80, min_samples_leaf=p['min_samples_leaf'],
                                            max_features=p['max_features'], random_state=SEED, n_jobs=n_jobs)
    if name == 'HGB':
        return ensemble.HistGradientBoostingRegressor(max_iter=p['max_iter'], learning_rate=0.05,
                                                      random_state=SEED)
    if name == 'XGBoost':
        import xgboost
        return xgboost.XGBRegressor(n_estimators=p['n_estimators'], max_depth=p['max_depth'], learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8, tree_method='hist', random_state=SEED,
                                    n_jobs=n_jobs, verbosity=0)
    raise ValueError(name)


GRIDS = {
    'OLS': [{}],
    'Ridge': [{'alpha': a} for a in (0.1, 1.0, 10.0, 100.0)],
    'Lasso': [{'alpha': a} for a in (0.001, 0.01, 0.1)],
    'ElasticNet': [{'alpha': a} for a in (0.001, 0.01, 0.1)],
    'CART': [{'min_samples_leaf': l} for l in (10, 50)],
    'Bagging': [{'min_samples_leaf': l} for l in (5, 20)],
    'RF': [{'min_samples_leaf': l, 'max_features': m} for l in (8, 20) for m in (0.33, 1.0)],
    'ExtraTrees': [{'min_samples_leaf': l, 'max_features': m} for l in (8, 20) for m in (0.33, 1.0)],
    'HGB': [{'max_iter': i} for i in (100, 300)],
    'XGBoost': [{'n_estimators': n, 'max_depth': d} for n in (200, 500) for d in (3, 6)],
}
LINEAR = ('OLS', 'Ridge', 'Lasso', 'ElasticNet')
TREES = ('CART', 'Bagging', 'RF', 'ExtraTrees', 'HGB', 'XGBoost')


def tag(params):
    return ','.join(f'{k}={v}' for k, v in params.items()) or 'default'


# ---------------------------------------------------------------- data prep
class Prepared:
    """Numpy views of a panel plus calendar rows for every date up to 8 days past its end."""

    def __init__(self, panel, static):
        self.dates = panel['cna'].index
        self.Y = {s: panel[s].to_numpy(float) for s in ('cna',) + EXO}
        self.n = self.Y['cna'].shape[1]
        all_dates = pd.date_range(self.dates[0], self.dates[-1] + pd.Timedelta(days=MAX_H + 1))
        self.cal = calendar(all_dates)
        self.static = static

    def idx(self, date):
        return int(self.dates.get_loc(pd.Timestamp(date)))

    def scalers(self, fit_last, srcs):
        out = {}
        for s in srcs:
            a = self.Y[s][:fit_last + 1]
            out[s] = (np.nanmean(a, 0), np.maximum(np.nanstd(a, 0), 1e-8), float(np.nanmean(a)),
                      float(max(np.nanstd(a), 1e-8)))
        return out


def _mu_sd(sc, s, scope, j):
    hm, hs, am, as_ = sc[s]
    return (am, as_) if scope == 'pooled' else (hm[j], hs[j])


def _windows(series, ends, srcs):
    w = {'cna': np.stack([series['cna'][e - HIST + 1:e + 1] for e in ends])}
    for s in srcs[1:]:
        w[s] = np.stack([series[s][e - LAGS + 1:e + 1] for e in ends])
    return w


def _rows(P, series, j, fit_last, h, blocks, srcs):
    ends = np.arange(HIST - 1, fit_last + 1 - h)
    if not len(ends):
        return np.empty((0, 1)), np.empty(0)
    w = _windows(series, ends, srcs)
    X = make_features(w, blocks, P.cal[ends + h], np.repeat(P.static[j:j + 1], len(ends), 0))
    y = series['cna'][ends + h]
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    return X[ok], y[ok]


def _forecast(models, P, wins, o_idx, static_rows, blocks, strategy):
    """Scaled forecasts [n, 3]; NaN where an input window is incomplete."""
    n = len(o_idx)
    out = np.full((n, len(HORIZONS)), np.nan)
    ok = np.all([np.isfinite(v).all(1) for v in wins.values()], axis=0)
    if not ok.any():
        return out
    w = {s: v[ok] for s, v in wins.items()}
    o, st = o_idx[ok], static_rows[ok]
    if strategy == 'direct':
        for k, h in enumerate(HORIZONS):
            out[ok, k] = models[h].predict(make_features(w, blocks, P.cal[o + h], st))
        return out
    path = []
    for s in range(1, MAX_H + 1):
        p = models['rec'].predict(make_features(w, blocks, P.cal[o + s], st))
        path.append(p)
        w = {k_: (np.column_stack([v[:, 1:], p]) if k_ == 'cna' else np.column_stack([v[:, 1:], v[:, -1]]))
             for k_, v in w.items()}
    for k, h in enumerate(HORIZONS):
        out[ok, k] = path[h - 1]
    return out


def _keys(strategy):
    return ['rec'] if strategy == 'recursive' else list(HORIZONS)


def _local_one(j, name, params, blocks, strategy, P, sc, fit_last, o_idx):
    srcs = sources_for(blocks)
    mu = {s: _mu_sd(sc, s, 'local', j) for s in srcs}
    series = {s: (P.Y[s][:, j] - mu[s][0]) / mu[s][1] for s in srcs}
    models = {}
    for key in _keys(strategy):
        X, y = _rows(P, series, j, fit_last, 1 if key == 'rec' else key, blocks, srcs)
        models[key] = new_model(name, params, 1).fit(X, y)
    wins = _windows(series, o_idx, srcs)
    p = _forecast(models, P, wins, o_idx, np.repeat(P.static[j:j + 1], len(o_idx), 0), blocks, strategy)
    return p * mu['cna'][1] + mu['cna'][0]


def fit_predict(name, params, scope, blocks, strategy, P, fit_end, origins, n_jobs=-1):
    """scope: 'local' | 'pooled' (shared scaling) | 'pooled-home' (per-home scaling).
    Returns forecasts [home, origin, horizon] in minutes, clipped at 0."""
    blocks = tuple(blocks)
    assert scope == 'pooled' or scope == 'pooled-home' or 'static' not in blocks
    srcs = sources_for(blocks)
    fit_last = P.idx(fit_end)
    o_idx = P.dates.get_indexer(pd.DatetimeIndex(origins))
    assert (o_idx >= HIST - 1).all()
    sc = P.scalers(fit_last, srcs)
    if scope == 'local':
        pred = np.stack(Parallel(n_jobs=n_jobs)(delayed(_local_one)(j, name, params, blocks, strategy, P, sc,
                                                                     fit_last, o_idx) for j in range(P.n)))
        return np.maximum(pred, 0)
    sscope = 'pooled' if scope == 'pooled' else 'home'
    mus = [{s: _mu_sd(sc, s, sscope, j) for s in srcs} for j in range(P.n)]
    series = [{s: (P.Y[s][:, j] - mus[j][s][0]) / mus[j][s][1] for s in srcs} for j in range(P.n)]
    models = {}
    for key in _keys(strategy):
        h = 1 if key == 'rec' else key
        rows = [_rows(P, series[j], j, fit_last, h, blocks, srcs) for j in range(P.n)]
        models[key] = new_model(name, params, n_jobs).fit(np.concatenate([r[0] for r in rows]),
                                                           np.concatenate([r[1] for r in rows]))
    wins = [_windows(series[j], o_idx, srcs) for j in range(P.n)]
    stacked = {s: np.concatenate([w[s] for w in wins]) for s in srcs}
    o_all = np.tile(o_idx, P.n)
    st = np.repeat(P.static, len(o_idx), 0)
    p = _forecast(models, P, stacked, o_all, st, blocks, strategy).reshape(P.n, len(o_idx), len(HORIZONS))
    m = np.array([mus[j]['cna'][0] for j in range(P.n)])[:, None, None]
    s = np.array([mus[j]['cna'][1] for j in range(P.n)])[:, None, None]
    return np.maximum(p * s + m, 0)


def baselines(P, origins):
    y = P.Y['cna']
    o = P.dates.get_indexer(pd.DatetimeIndex(origins))
    pers = np.repeat(y[o].T[:, :, None], len(HORIZONS), 2)
    seas = np.stack([y[o + h - 7].T for h in HORIZONS], 2)
    ma7 = np.repeat(np.stack([y[i - 6:i + 1].mean(0) for i in o], 1)[:, :, None], len(HORIZONS), 2)
    return {'Persistence': pers, 'Seasonal naive': seas, 'Moving average (7 days)': ma7}
