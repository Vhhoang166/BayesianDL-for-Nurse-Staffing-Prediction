"""Statistical time-series models (local only): ARIMA, SARIMA (weekly), ETS (Holt-Winters).

Each home's model is fitted on its training days. Parameters are then fixed: the model
is run over the whole series with those parameters, and from each forecast day o it
forecasts o+1 ... o+7 using only data up to o (dynamic prediction).
- ARIMA: (p, 0, q) with a constant; order chosen per home by AIC from a small grid.
- SARIMA: (1,0,1)x(1,0,1,7) or (1,0,0)x(1,0,0,7) with a constant, chosen per home by AIC.
- ETS: additive error, additive weekly season; no trend or damped additive trend, by AIC.
Missing days in the series are left as missing (state-space filtering skips them); for
ETS, short gaps are filled by linear interpolation of past values. Origins whose 14-day
input window is incomplete are not scored for any model.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HORIZONS = (1, 3, 7)
ARIMA_GRID = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (2, 0, 1), (7, 0, 0)]
SARIMA_GRID = [((1, 0, 1), (1, 0, 1, 7)), ((1, 0, 0), (1, 0, 0, 7))]


def _sarimax(y, order, seasonal=(0, 0, 0, 0)):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    return SARIMAX(y, order=order, seasonal_order=seasonal, trend='c', enforce_stationarity=False,
                   enforce_invertibility=False)


def _one(y_full, fit_last, o_idx, kind):
    warnings.filterwarnings('ignore')
    y_fit = y_full[:fit_last + 1]
    out = np.full((len(o_idx), len(HORIZONS)), np.nan)
    try:
        if kind in ('ARIMA', 'SARIMA'):
            grid = ARIMA_GRID if kind == 'ARIMA' else SARIMA_GRID
            best = None
            for g in grid:
                order, seas = (g, (0, 0, 0, 0)) if kind == 'ARIMA' else g
                r = _sarimax(y_fit, order, seas).fit(disp=False, maxiter=200)
                if best is None or r.aic < best[0]:
                    best = (r.aic, order, seas, r.params)
            res = _sarimax(y_full, best[1], best[2]).filter(best[3])
        else:
            from statsmodels.tsa.exponential_smoothing.ets import ETSModel
            # statsmodels ETS prediction needs a pandas Series
            yi = pd.Series(y_full).interpolate(limit_area='inside')
            best = None
            for trend, damped in ((None, False), ('add', True)):
                m = ETSModel(yi.iloc[:fit_last + 1], error='add', trend=trend, damped_trend=damped, seasonal='add',
                             seasonal_periods=7)
                r = m.fit(disp=False, maxiter=500)
                if best is None or r.aic < best[0]:
                    best = (r.aic, trend, damped, r.params)
            yi = yi.fillna(yi.mean())  # only trailing padding / unscored gaps
            res = ETSModel(yi, error='add', trend=best[1], damped_trend=best[2], seasonal='add',
                           seasonal_periods=7).smooth(best[3])
        for k, o in enumerate(o_idx):
            if o + 7 >= len(y_full) + 7:
                continue
            p = res.get_prediction(start=o + 1, end=o + 7, dynamic=0).predicted_mean
            p = np.asarray(p)
            out[k] = [p[h - 1] for h in HORIZONS]
    except Exception:  # a home whose model fails gets no forecast (counted as not scored)
        pass
    return np.maximum(out, 0)


def fit_predict_ts(kind, P, fit_end, origins, n_jobs=-1):
    fit_last = P.idx(fit_end)
    o_idx = P.dates.get_indexer(pd.DatetimeIndex(origins))
    y = P.Y['cna']
    # extend each series by 7 NaN days so forecasts past the panel end are possible
    pad = np.full((7, y.shape[1]), np.nan)
    yy = np.vstack([y, pad])
    return np.stack(Parallel(n_jobs=n_jobs)(delayed(_one)(yy[:, j], fit_last, o_idx, kind) for j in range(P.n)))
