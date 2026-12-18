"""Second Week 14 data check: which Florida facility-days can be used for modeling.

A facility-day is valid when PBJ has a row, MDScensus > 0, and Hrs_CNA is present
and non-negative. Zero CNA hours on a valid day are kept but counted separately.
The outcome is y = 60 * Hrs_CNA / MDScensus (CNA minutes per resident-day).

A usable 14-day window is a target day whose own value and the 14 preceding
calendar days are all valid (14 inputs + 1 label, consecutive calendar days).

No eligibility rule is applied here; the script only reports the counts that the
rule will be chosen from. Run from the project root, e.g.:
    python3 "week 14/code/02_daily_validity_check.py" --name 2025q4 --quarters 2025q4
    python3 "week 14/code/02_daily_validity_check.py" --name 2025q1-q3 --quarters 2025q1 2025q2 2025q3
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = 14
HIGH_Y = 600  # informational flag only: more than 10 CNA hours per resident-day


def markdown(df):
    cells = [list(map(str, df.columns))] + df.astype(str).values.tolist()
    lines = ['| ' + ' | '.join(r) + ' |' for r in cells]
    return '\n'.join([lines[0], '| ' + ' | '.join('---' for _ in df.columns) + ' |', *lines[1:]])


def longest_run(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def usable_windows(valid):
    # Count positions t with valid[t-WINDOW..t] all True.
    if len(valid) <= WINDOW:
        return 0
    runs = np.convolve(valid.astype(int), np.ones(WINDOW + 1, dtype=int), mode='valid')
    return int((runs == WINDOW + 1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--name', required=True)
    ap.add_argument('--quarters', nargs='+', required=True)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out = root / 'week 14/visualizations/data_checks'
    out.mkdir(parents=True, exist_ok=True)

    frames = []
    for q in a.quarters:
        f = pd.read_csv(root / f'dataset/pbj_fl_{q}.csv', dtype=str,
                        usecols=['PROVNUM', 'STATE', 'WorkDate', 'MDScensus', 'Hrs_CNA'])
        f['quarter'] = q
        frames.append(f)
    pbj = pd.concat(frames, ignore_index=True)
    assert pbj.STATE.eq('FL').all()
    dup = int(pbj.duplicated(['PROVNUM', 'WorkDate']).sum())
    assert dup == 0, dup
    pbj['date'] = pd.to_datetime(pbj.WorkDate, format='%Y%m%d')
    pbj['census'] = pd.to_numeric(pbj.MDScensus, errors='coerce')
    pbj['cna'] = pd.to_numeric(pbj.Hrs_CNA, errors='coerce')

    calendar = pd.date_range(pbj.date.min(), pbj.date.max(), freq='D')
    facilities = sorted(pbj.PROVNUM.unique())
    grid = pd.MultiIndex.from_product([facilities, calendar], names=['PROVNUM', 'date'])
    d = pbj.set_index(['PROVNUM', 'date'])[['census', 'cna']].reindex(grid).reset_index()
    has_row = pbj.set_index(['PROVNUM', 'date']).index
    d['missing_row'] = ~pd.MultiIndex.from_frame(d[['PROVNUM', 'date']]).isin(has_row)
    d['invalid_census'] = ~d.missing_row & ~(d.census > 0)
    d['missing_cna'] = ~d.missing_row & ~d.invalid_census & d.cna.isna()
    d['negative_cna'] = ~d.missing_row & ~d.invalid_census & (d.cna < 0)
    d['valid'] = ~(d.missing_row | d.invalid_census | d.missing_cna | d.negative_cna)
    d['zero_cna'] = d.valid & d.cna.eq(0)
    d['y'] = np.where(d.valid, 60 * d.cna / d.census, np.nan)
    d['high_y'] = d.y > HIGH_Y

    rows = []
    for fid, g in d.groupby('PROVNUM', sort=True):
        v = g.valid.to_numpy()
        rows.append({
            'PROVNUM': fid,
            'calendar_days': len(g),
            'days_with_row': int((~g.missing_row).sum()),
            'missing_row_days': int(g.missing_row.sum()),
            'invalid_census_days': int(g.invalid_census.sum()),
            'missing_cna_days': int(g.missing_cna.sum()),
            'negative_cna_days': int(g.negative_cna.sum()),
            'valid_days': int(v.sum()),
            'zero_cna_days': int(g.zero_cna.sum()),
            'high_y_days': int(g.high_y.sum()),
            'longest_invalid_run': longest_run(~v),
            'usable_14d_windows': usable_windows(v),
            'y_mean': round(float(g.y.mean()), 2) if v.any() else np.nan,
        })
    fac = pd.DataFrame(rows)
    fac['valid_share'] = fac.valid_days / fac.calendar_days
    fac['zero_cna_share'] = fac.zero_cna_days / fac.valid_days.where(fac.valid_days > 0)
    max_windows = len(calendar) - WINDOW

    n = len(fac)
    day_totals = {k: int(d[k].sum()) for k in
                  ['missing_row', 'invalid_census', 'missing_cna', 'negative_cna', 'valid', 'zero_cna', 'high_y']}
    day_table = pd.DataFrame([
        ('Facility-days on full calendar', len(d)),
        ('No PBJ row', day_totals['missing_row']),
        ('MDScensus missing or <= 0', day_totals['invalid_census']),
        ('Hrs_CNA missing', day_totals['missing_cna']),
        ('Hrs_CNA negative', day_totals['negative_cna']),
        ('Valid days', day_totals['valid']),
        ('  of which CNA = 0', day_totals['zero_cna']),
        (f'  of which y > {HIGH_Y} (flag only)', day_totals['high_y']),
    ], columns=['item', 'facility-days'])

    fac_table = pd.DataFrame([
        ('Facilities with any PBJ row', n),
        ('All calendar days valid', int(fac.valid_share.eq(1).sum())),
        ('>= 99% of days valid', int(fac.valid_share.ge(.99).sum())),
        ('>= 95% of days valid', int(fac.valid_share.ge(.95).sum())),
        ('Any CNA = 0 day', int(fac.zero_cna_days.gt(0).sum())),
        ('CNA = 0 on > 1% of valid days', int(fac.zero_cna_share.gt(.01).sum())),
        (f'All {max_windows} possible 14-day windows usable', int(fac.usable_14d_windows.eq(max_windows).sum())),
        ('>= 90% of possible windows usable', int(fac.usable_14d_windows.ge(.9 * max_windows).sum())),
        ('No usable window', int(fac.usable_14d_windows.eq(0).sum())),
    ], columns=['item', 'facilities'])

    presence = (pbj.groupby('quarter').PROVNUM.nunique().rename('facilities').reset_index())
    in_all = pbj.groupby('PROVNUM').quarter.nunique().eq(len(a.quarters)).sum()
    presence.loc[len(presence)] = ['present in every quarter', int(in_all)]

    worst = fac.sort_values(['valid_days', 'zero_cna_days'], ascending=[True, False]).head(10)
    y = d.y.dropna()
    meta = {'quarters': a.quarters, 'calendar': [str(calendar[0].date()), str(calendar[-1].date())],
            'calendar_days': len(calendar), 'possible_windows_per_facility': max_windows,
            'duplicate_facility_days': dup, 'facilities': n, 'day_totals': day_totals,
            'y_quantiles': {str(k): round(float(v), 2) for k, v in y.quantile([0, .01, .5, .99, 1]).items()}}

    fac.to_csv(out / f'daily_validity_by_facility_{a.name}.csv', index=False)
    (out / f'daily_validity_checks_{a.name}.json').write_text(json.dumps(meta, indent=2) + '\n')
    md = [f'# Daily validity check, PBJ Florida {a.name.upper()}', '',
          f'Calendar {meta["calendar"][0]} to {meta["calendar"][1]} ({len(calendar)} days). '
          'Valid day: PBJ row present, MDScensus > 0, Hrs_CNA present and >= 0. '
          f'A usable window needs {WINDOW} consecutive valid input days plus a valid target day '
          f'({max_windows} possible per facility).', '',
          '## Facility-days', '', markdown(day_table), '',
          '## Facilities', '', markdown(fac_table), '',
          '## Presence by quarter', '', markdown(presence), '',
          '## Ten facilities with the fewest valid days', '',
          markdown(worst[['PROVNUM', 'valid_days', 'missing_row_days', 'invalid_census_days',
                          'missing_cna_days', 'zero_cna_days', 'longest_invalid_run', 'usable_14d_windows']]), '',
          f'Outcome quantiles on valid days (CNA minutes per resident-day): {meta["y_quantiles"]}']
    (out / f'daily_validity_summary_{a.name}.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
