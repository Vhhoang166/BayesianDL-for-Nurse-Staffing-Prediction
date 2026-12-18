"""Step 7: the one-time Apr-Jun 2026 test. Run only after step 6 wrote q2_2026_lock.json.

Checks before anything is opened:
  - the lock and design files match their recorded hashes;
  - refitting every candidate reproduces the stored Jan-Mar 2026 calibration
    forecasts (max difference 1e-6 minutes; 1e-3 for MLP/LSTM).
Only then is Florida PBJ Apr-Jun 2026 downloaded and read. Results:
  - pooled MAE/RMSE by candidate and horizon on common pairs;
  - one-home vs all-homes gains overall and by size, ownership and rating;
  - forecast-range coverage, mean width and interval score at 80/90/95%;
  - the three locked selection rules (statewide, by size group, per home).

Run: python3 "week 15/code/07_test.py" --confirm-open-test
"""
import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import HORIZONS, ROOT, actuals, cohort_ids, cohort_meta, dump, load_panel, pooled, score, sha

sys.path.insert(0, str(ROOT / 'week 15/code'))
lockmod = __import__('06_lock_refit_calibrate')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--confirm-open-test', action='store_true', required=True)
    ap.parse_args()
    lk = ROOT / 'week 15/visualizations/lock'
    out = ROOT / 'week 15/visualizations/test'
    out.mkdir(parents=True, exist_ok=True)
    lock = json.loads((lk / 'q2_2026_lock.json').read_text())
    assert sha(lk / 'design_lock.json') == lock['design_lock_sha256'], 'design changed after locking'
    assert sha(lk / 'calibration_forecasts.npz') == lock['calibration_forecasts_sha256']
    assert sha(lk / 'interval_halfwidths.csv') == lock['interval_halfwidths_sha256']
    design = json.loads((lk / 'design_lock.json').read_text())
    ids = cohort_ids()
    assert sha(ROOT / design['cohort_file']) == design['cohort_sha256']
    cands = design['candidates']

    # Reproduce calibration forecasts from a fresh refit before opening the test.
    cal_panel = load_panel(lockmod.CAL['quarters'], ids)
    stored = np.load(lk / 'calibration_forecasts.npz')
    for name, c in cands.items():
        p = lockmod.run_candidate(name, c, cal_panel, lockmod.CAL)
        tol = 1e-3 if c['family'] in ('MLP', 'LSTM') else 1e-6
        diff = np.nanmax(np.abs(p - stored[name]))
        assert diff <= tol, (name, diff)
        print('reproduced', name, diff, flush=True)

    if not (ROOT / 'dataset/pbj_fl_2026q2.csv').exists():
        subprocess.run([sys.executable, str(ROOT / 'week 14/code/fetch_data.py'), '--root', str(ROOT),
                        '--quarters', '2026Q2'], check=True)
    panel = load_panel(lockmod.TEST['quarters'], ids)
    act, tg = actuals(panel, lockmod.TEST['origins'])
    preds = {name: lockmod.run_candidate(name, c, panel, lockmod.TEST) for name, c in cands.items()}
    fm, common = score(preds, act, tg, *lockmod.TEST['targets'], ids)
    fm = fm[fm.n_pairs >= 1]
    np.savez_compressed(out / 'test_forecasts.npz', **preds, actual=act, common=common)
    pm = pooled(fm)
    pm.to_csv(out / 'test_point_accuracy.csv', index=False)
    fm.to_csv(out / 'test_by_facility.csv.gz', index=False)
    meta = cohort_meta(ids)
    ok_home = fm.n_pairs >= lockmod.MIN_TEST_DAYS

    # Intervals.
    q = pd.read_csv(lk / 'interval_halfwidths.csv', dtype={'PROVNUM': str})
    irows = []
    for name, p in preds.items():
        for k, h in enumerate(HORIZONS):
            qq = q[(q.candidate == name) & (q.horizon == h)].set_index('PROVNUM').loc[ids]
            for lv in lockmod.LEVELS:
                half = qq[f'q{int(lv * 100)}'].to_numpy()[:, None]
                lo, hi = np.maximum(p[:, :, k] - half, 0), p[:, :, k] + half
                a = act[:, :, k]
                m = common[:, :, k] & np.isfinite(half)
                alpha = 1 - lv
                score_ = (hi - lo) + (2 / alpha) * (lo - a) * (a < lo) + (2 / alpha) * (a - hi) * (a > hi)
                for pid, mm, inside, width, sc in zip(ids, m, (a >= lo) & (a <= hi), hi - lo, score_):
                    if mm.sum():
                        irows.append((name, h, lv, pid, int(mm.sum()), inside[mm].mean(), width[mm].mean(),
                                      sc[mm].mean()))
    iv = pd.DataFrame(irows, columns=['candidate', 'horizon', 'level', 'PROVNUM', 'n', 'coverage', 'width',
                                      'interval_score'])
    iv.to_csv(out / 'test_intervals_by_facility.csv.gz', index=False)

    # Selection rules.
    rules = design['selection_rules']
    rule_rows = []
    for h in HORIZONS:
        r = rules[str(h)]
        f = fm[fm.horizon == h].set_index(['PROVNUM', 'method'])
        pick = {'statewide': {pid: r['statewide'] for pid in ids},
                'by size group': {pid: r['by_size_group'][meta.loc[pid, 'size_group']] for pid in ids},
                'per home': r['per_home']}
        for rule, chosen in pick.items():
            e = f.loc[[(pid, chosen[pid]) for pid in ids if (pid, chosen[pid]) in f.index]]
            rule_rows.append((rule, h, float((e.mae * e.n_pairs).sum() / e.n_pairs.sum())))
        fh = fm[fm.horizon == h]
        best = fh.loc[fh.groupby('PROVNUM').mae.idxmin()]  # same pair weighting as the rules
        rule_rows.append(('oracle (best per home on test)', h, float((best.mae * best.n_pairs).sum() / best.n_pairs.sum())))
    pd.DataFrame(rule_rows, columns=['rule', 'horizon', 'MAE']).to_csv(out / 'test_selection_rules.csv', index=False)

    lock['test_data_opened'] = True
    dump(out / 'test_run.json', {'lock_sha256': sha(lk / 'q2_2026_lock.json'),
                                 'test_data_sha256': sha(ROOT / 'dataset/pbj_fl_2026q2.csv'),
                                 'scored_pairs_per_horizon': common.sum((0, 1)).tolist(),
                                 'homes_with_min_days': int(ok_home.groupby(fm.PROVNUM).all().sum())})
    print(pm.pivot(index='method', columns='horizon', values='MAE').round(3).to_string())


if __name__ == '__main__':
    main()
