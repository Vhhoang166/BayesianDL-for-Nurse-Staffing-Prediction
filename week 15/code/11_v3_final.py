"""Benchmark v3, final stage: lock all candidates, refit on 2025, forecast every day of Jan-Jun 2026.

1. Build the candidate list from the validation choices only (10_v3_validation.py outputs).
2. Write lock_v3.json (settings, strategies, feature sets, scoring rules) before any 2026 forecast.
3. Refit each candidate on all of 2025 and forecast every origin from Dec 31, 2025 to Jun 29, 2026.
   One fit serves both 2026 quarters.
4. Save forecasts. Intervals: split conformal per home, horizon and candidate from Jan 7 - Mar 31
   errors, applied to Apr 7 - Jun 30 (scored in 12_v3_analysis.py).

Note: Apr-Jun 2026 was opened once before (Week 15, 14 models). See benchmark_v3_design.md.
Run: week 15/code/run_v3.sh 11_v3_final.py
"""
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bench.data import homes, panel, static_matrix
from bench.engine import LINEAR, TREES, Prepared, baselines, fit_predict
from common import ROOT, cohort_ids, dump, sha

VAL = ROOT / 'week 15/visualizations/v3/validation'
OUT = ROOT / 'week 15/visualizations/v3/final'
QUARTERS = ('2025q1', '2025q2', '2025q3', '2025q4', '2026q1', '2026q2')
FIT_END = '2025-12-31'
ORIGINS = pd.date_range('2025-12-31', '2026-06-29')
FEATURE_SETS = {'F0 lags': ('lags',), 'F0 + rolling stats': ('lags', 'roll'), 'F0 + calendar': ('lags', 'cal'),
                'F0 + frequency': ('lags', 'freq'), 'F0 + residents/RN/LPN': ('lags', 'ops'),
                'F0 + home characteristics': ('lags', 'static'),
                'All sets': ('lags', 'roll', 'cal', 'freq', 'ops', 'static')}
NN = ('MLP', 'LSTM', 'GRU', 'CNN', 'Transformer')


def candidates():
    tuned = json.loads((VAL / 'tuned.json').read_text())['chosen']
    strat = json.loads((VAL / 'strategy.json').read_text())['choice']
    feats = json.loads((VAL / 'features.json').read_text())
    c = {}
    for b in ('Persistence', 'Seasonal naive', 'Moving average (7 days)'):
        c[b] = {'kind': 'baseline', 'family': 'Baseline', 'scope': 'per home'}
    for k in ('ARIMA', 'SARIMA', 'ETS'):
        c[k] = {'kind': 'ts', 'family': 'Statistical', 'scope': 'local'}
    for m in LINEAR + TREES:
        fam = 'Linear' if m in LINEAR else 'Tree/ensemble'
        fs_pooled = feats['linear'] if m in LINEAR else feats['trees']
        for scope in ('local', 'pooled'):
            t = tuned[f'{m}|{scope}']
            c[f'{m} | {scope}'] = {'kind': 'ml', 'family': fam, 'model': m, 'scope': scope, 'params': t['params'],
                                   'strategy': strat[f'{m}|{scope}']['strategy'],
                                   'features': 'F0 lags' if scope == 'local' else fs_pooled}
        if m in ('Ridge', 'RF', 'XGBoost'):
            t = tuned[f'{m}|pooled']
            c[f'{m} | pooled, per-home scaling'] = {
                'kind': 'ml', 'family': fam, 'model': m, 'scope': 'pooled-home', 'params': t['params'],
                'strategy': strat[f'{m}|pooled']['strategy'], 'features': fs_pooled}
    for m in NN:
        for scope in ('local', 'pooled'):
            c[f'{m} | {scope}'] = {'kind': 'nn', 'family': 'Neural network', 'model': m, 'scope': scope,
                                   'strategy': 'recursive', 'features': 'F0 lags (14-day window)'}
    return c


def forecast(name, c, P, pan):
    if c['kind'] == 'baseline':
        return baselines(P, ORIGINS)[name]
    if c['kind'] == 'ts':
        from bench.ts import fit_predict_ts
        return fit_predict_ts(name, P, FIT_END, ORIGINS)
    if c['kind'] == 'nn':
        from neural import fit_predict_neural
        return fit_predict_neural(c['model'], 'Local' if c['scope'] == 'local' else 'Global shared scaling', pan,
                                  FIT_END, ORIGINS)[0]
    return fit_predict(c['model'], c['params'], c['scope'], FEATURE_SETS[c['features']], c['strategy'], P, FIT_END,
                       ORIGINS)


def main():
    (OUT / 'forecasts').mkdir(parents=True, exist_ok=True)
    cands = candidates()
    lock = {'written_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'cohort_sha256': sha(ROOT / 'week 14/visualizations/cohort/cohort_ids.txt'),
            'validation_choice_files': {f: sha(VAL / f) for f in ('tuned.json', 'strategy.json', 'features.json')},
            'n_candidates': len(cands), 'candidates': cands, 'fit_end': FIT_END,
            'origins': [str(ORIGINS[0].date()), str(ORIGINS[-1].date())],
            'period_1_targets': ['2026-01-07', '2026-03-31'], 'period_2_targets': ['2026-04-07', '2026-06-30'],
            'intervals': 'split conformal from period-1 absolute errors per home x horizon x candidate; levels '
                         '0.80/0.90/0.95; k = ceil((n+1) level); lower bound >= 0; at least 60 errors',
            'note': 'Apr-Jun 2026 was opened once before for 14 Week 15 models.'}
    lock_path = OUT / 'lock_v3.json'
    if lock_path.exists():
        old = json.loads(lock_path.read_text())
        assert old['candidates'] == json.loads(json.dumps(cands)), 'candidates changed after lock_v3 was written'
    else:
        dump(lock_path, lock)
    ids = cohort_ids()
    S, _ = static_matrix(homes(ids))
    pan = panel(QUARTERS, ids)
    P = Prepared(pan, S)
    runtime = {}
    for name, c in cands.items():
        f = OUT / 'forecasts' / f'{name.replace(" ", "_").replace("|", "").replace("/", "-").replace(",", "")}.npz'
        if f.exists():
            continue
        t0 = time.perf_counter()
        p = forecast(name, c, P, pan)
        runtime[name] = round(time.perf_counter() - t0, 1)
        np.savez_compressed(f, pred=p.astype(np.float32), name=name)
        print(name, runtime[name], 's', flush=True)
    dump(OUT / 'final_runtime.json', runtime)


if __name__ == '__main__':
    main()
