"""Step 6: lock the design, refit on all of 2025, and set forecast ranges on Jan-Mar 2026.

Order (nothing from Apr-Jun 2026 is downloaded or read):
  1. Write design_lock.json from the validation choices (candidates, settings,
     strategies, inputs, selection rules, dates, metrics, missing-data rules).
  2. Download Florida PBJ Jan-Mar 2026 (calibration) if it is not on disk.
  3. Refit every candidate on Jan 1 - Dec 31 2025 and forecast every day from
     Dec 31 2025 to Mar 30 2026 (target dates Jan 7 - Mar 31 2026).
  4. Forecast ranges (split conformal, per home, horizon and candidate): the
     k-th smallest absolute calibration miss, k = ceil((n + 1) * level), for
     levels 80%, 90% (main) and 95%. A home-horizon needs at least 60
     calibration misses, otherwise it gets no range.
  5. Write the final lock (q2_2026_lock.json): design hash, calibration
     forecasts and ranges with their hashes. The test step refits the same
     way and must reproduce the stored calibration forecasts before it opens
     Apr-Jun 2026.

Run: python3 "week 15/code/06_lock_refit_calibrate.py"
"""
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import (COHORT_FILE, HORIZONS, ROOT, actuals, baselines, cohort_ids, dump, fit_predict, load_panel,
                    pooled, score, sha)

CAL = {'quarters': ('2025q1', '2025q2', '2025q3', '2025q4', '2026q1'), 'fit_end': '2025-12-31',
       'origins': pd.date_range('2025-12-31', '2026-03-30'), 'targets': ('2026-01-07', '2026-03-31')}
TEST = {'quarters': ('2025q1', '2025q2', '2025q3', '2025q4', '2026q1', '2026q2'), 'fit_end': '2025-12-31',
        'origins': pd.date_range('2026-03-31', '2026-06-29'), 'targets': ('2026-04-07', '2026-06-30')}
LEVELS = (0.8, 0.9, 0.95)
MIN_RESIDUALS = 60
MIN_TEST_DAYS = 30
TIE = 0.5


def run_candidate(name, c, panel, spec):
    if c['family'] in ('Persistence', 'Seasonal naive'):
        return baselines(panel, spec['origins'])[c['family']]
    if c['family'] in ('MLP', 'LSTM'):
        from neural import fit_predict_neural
        return fit_predict_neural(c['family'], c['scope'], panel, spec['fit_end'], spec['origins'])[0]
    return fit_predict(c['family'], c['params'], c['scope'], c['features'], c['strategy'], panel, spec['fit_end'],
                       spec['origins'])


def quantiles(resid):
    """resid [facility, origin, horizon] of absolute misses (NaN = not scored)."""
    n = np.isfinite(resid).sum(1)  # [facility, horizon]
    srt = np.sort(np.where(np.isfinite(resid), resid, np.inf), axis=1)
    out = {}
    for lv in LEVELS:
        k = np.ceil((n + 1) * lv).astype(int)
        q = np.take_along_axis(srt, np.clip(k - 1, 0, srt.shape[1] - 1)[:, None, :], axis=1)[:, 0, :]
        out[lv] = np.where((n >= MIN_RESIDUALS) & (k <= n), q, np.nan)
    return n, out


def main():
    val = ROOT / 'week 15/visualizations/validation'
    out = ROOT / 'week 15/visualizations/lock'
    out.mkdir(parents=True, exist_ok=True)
    sel = json.loads((val / 'selection_rules_validation.json').read_text())
    ids = cohort_ids()
    design = {
        'written_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'cohort_file': str(COHORT_FILE.relative_to(ROOT)), 'cohort_sha256': sha(COHORT_FILE),
        'candidates': sel['candidates'], 'selection_rules': sel['rules'],
        'selection_rule_text': {'statewide': 'lowest pooled validation MAE per horizon',
                                'by_size_group': 'lowest pooled validation MAE within size group per horizon; '
                                                 'groups < 20 homes use statewide',
                                'per_home': 'lowest validation MAE for the home per horizon; homes with < 60 '
                                            'scored validation days use their size-group choice'},
        'refit': {'fit_end': CAL['fit_end'], 'history_start': '2025-01-01'},
        'calibration': {'origins': [str(CAL['origins'][0].date()), str(CAL['origins'][-1].date())],
                        'targets': list(CAL['targets']), 'levels': LEVELS, 'main_level': 0.9,
                        'method': 'split conformal: k-th smallest absolute miss, k = ceil((n+1) * level), '
                                  'per home x horizon x candidate; lower bound clipped at 0',
                        'min_residuals': MIN_RESIDUALS},
        'test': {'origins': [str(TEST['origins'][0].date()), str(TEST['origins'][-1].date())],
                 'targets': list(TEST['targets']), 'horizons': HORIZONS,
                 'scoring': 'pooled MAE and RMSE on facility-date pairs scored for every candidate; '
                            'interval coverage, mean width and interval score (Winkler) at each level',
                 'missing_data': 'a forecast needs all 14 input days valid; pairs without a forecast for every '
                                 'candidate or without a valid actual are not scored; no home is dropped as a whole; '
                                 f'per-home metrics need at least {MIN_TEST_DAYS} scored days',
                 'tie_threshold_minutes': TIE, 'groups': ['size_group', 'ownership', 'rating'],
                 'paired_test': 'Wilcoxon signed-rank on per-home MAE (supporting only; homes share days)',
                 'reports': ['pooled MAE/RMSE by candidate and horizon', 'one-home vs all-homes gains by group',
                             'interval coverage/width/score by candidate, level and group',
                             'MAE of the three selection rules vs best single candidate']},
    }
    dump(out / 'design_lock.json', design)
    print('design locked', flush=True)

    if not (ROOT / 'dataset/pbj_fl_2026q1.csv').exists():
        subprocess.run([sys.executable, str(ROOT / 'week 14/code/fetch_data.py'), '--root', str(ROOT),
                        '--quarters', '2026Q1'], check=True)
    panel = load_panel(CAL['quarters'], ids)
    q1 = panel['cna'].loc['2026-01-01':]
    data_check = {'homes_with_any_valid_q1_2026_day': int(q1.notna().any().sum()),
                  'homes_all_q1_2026_days_valid': int(q1.notna().all().sum()),
                  'invalid_or_missing_home_days_q1_2026': int(q1.isna().sum().sum())}
    print(data_check, flush=True)

    act, tg = actuals(panel, CAL['origins'])
    preds, runtime = {}, {}
    for name, c in sel['candidates'].items():
        t0 = time.perf_counter()
        preds[name] = run_candidate(name, c, panel, CAL)
        runtime[name] = round(time.perf_counter() - t0, 1)
        print(name, runtime[name], 's', flush=True)
    fm, common = score(preds, act, tg, *CAL['targets'], ids)
    np.savez_compressed(out / 'calibration_forecasts.npz',
                        **{k: v.astype(np.float64) for k, v in preds.items()}, actual=act, common=common)
    rows = []
    for name, p in preds.items():
        resid = np.where(common, np.abs(p - act), np.nan)
        n, qs = quantiles(resid)
        for k, h in enumerate(HORIZONS):
            d = pd.DataFrame({'candidate': name, 'PROVNUM': ids, 'horizon': h, 'n_residuals': n[:, k]})
            for lv in LEVELS:
                d[f'q{int(lv * 100)}'] = qs[lv][:, k]
            rows.append(d)
    q = pd.concat(rows, ignore_index=True)
    q.to_csv(out / 'interval_halfwidths.csv', index=False)
    pooled(fm).to_csv(out / 'calibration_point_accuracy.csv', index=False)
    lock = {
        'design_lock_sha256': sha(out / 'design_lock.json'),
        'written_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'calibration_data': {'file': 'dataset/pbj_fl_2026q1.csv', 'sha256': sha(ROOT / 'dataset/pbj_fl_2026q1.csv'),
                             **data_check},
        'calibration_scored_pairs_per_horizon': common.sum((0, 1)).tolist(),
        'calibration_forecasts_sha256': sha(out / 'calibration_forecasts.npz'),
        'interval_halfwidths_sha256': sha(out / 'interval_halfwidths.csv'),
        'homes_with_90pct_interval_by_horizon': {str(h): int(q[(q.horizon == h)].groupby('PROVNUM').q90
                                                         .apply(lambda s: s.notna().all()).sum()) for h in HORIZONS},
        'refit_runtime_seconds': runtime, 'test_data_opened': False,
        'status': 'locked; Apr-Jun 2026 not downloaded or read',
    }
    dump(out / 'q2_2026_lock.json', lock)
    print(json.dumps(lock, indent=1, default=str)[:1500])


if __name__ == '__main__':
    main()
