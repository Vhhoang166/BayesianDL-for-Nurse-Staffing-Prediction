"""First Week 14 data check: Florida PBJ facilities joined to Provider Information.

Counts facilities, not daily rows. Answers three questions for one PBJ quarter:
how many Florida facilities, how many join to the 2025-09-24 Provider Information
snapshot, and how many fall in each certified-bed size group.

Run from the project root:
    python3 "week 14/code/01_facility_metadata_check.py" --quarter 2025q4
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# Primary size groups for the statewide benchmark, fixed from the bed distribution
# before any model results: 100 is the Week 10 boundary, 120 the cohort median
# (256 of 689 Florida facilities have exactly 120 certified beds).
SIZE_BINS = [('<=100 beds', 0, 100), ('101-120 beds', 101, 120), ('>120 beds', 121, 10**6)]
# Week 10 groups, kept for reference only.
SIZE_BINS_WEEK10 = [('<50 beds', 0, 49), ('50-100 beds', 50, 100), ('>100 beds', 101, 10**6)]
# Other splits considered, shown in the comparison table only.
SIZE_ALTERNATIVES = {
    'Week 10: <50 / 50-100 / >100': SIZE_BINS_WEEK10,
    '<=99 / 100-150 / >150': [('a', 0, 99), ('b', 100, 150), ('c', 151, 10**6)],
    'Primary: <=100 / 101-120 / >120': SIZE_BINS,
    'Tertiles: <=116 / 117-120 / >120': [('a', 0, 116), ('b', 117, 120), ('c', 121, 10**6)],
}
CCN = 'CMS Certification Number (CCN)'
META = {CCN: 'ccn', 'State': 'meta_state', 'Number of Certified Beds': 'certified_beds',
        'Ownership Type': 'ownership_type', 'Overall Rating': 'overall_rating'}


def markdown(df):
    cells = [list(map(str, df.columns))] + df.astype(str).values.tolist()
    lines = ['| ' + ' | '.join(r) + ' |' for r in cells]
    return '\n'.join([lines[0], '| ' + ' | '.join('---' for _ in df.columns) + ' |', *lines[1:]])


def size_group(beds, bins=SIZE_BINS):
    if pd.isna(beds):
        return 'missing beds'
    for label, lo, hi in bins:
        if lo <= beds <= hi:
            return label
    raise ValueError(beds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--quarter', default='2025q4')
    ap.add_argument('--provider-info', default='dataset/provider_info_2025-09-24.csv')
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out = root / 'week 14/visualizations/data_checks'
    out.mkdir(parents=True, exist_ok=True)

    pbj = pd.read_csv(root / f'dataset/pbj_fl_{a.quarter}.csv', dtype=str)
    meta = pd.read_csv(root / a.provider_info, dtype=str, usecols=list(META)).rename(columns=META)

    checks = {
        'pbj_rows': len(pbj),
        'pbj_states': sorted(pbj.STATE.unique()),
        'pbj_date_range': [pbj.WorkDate.min(), pbj.WorkDate.max()],
        'pbj_duplicate_facility_days': int(pbj.duplicated(['PROVNUM', 'WorkDate']).sum()),
        'pbj_provnum_lengths': sorted(pbj.PROVNUM.str.len().unique().tolist()),
        'snapshot_rows': len(meta),
        'snapshot_duplicate_ccn': int(meta.ccn.duplicated().sum()),
    }
    assert checks['pbj_states'] == ['FL'] and checks['snapshot_duplicate_ccn'] == 0

    days = pbj.groupby('PROVNUM').size().rename('pbj_days_reported')
    fac = (pbj.drop_duplicates('PROVNUM')[['PROVNUM', 'PROVNAME', 'CITY', 'COUNTY_NAME']]
           .merge(days, left_on='PROVNUM', right_index=True)
           .merge(meta, left_on='PROVNUM', right_on='ccn', how='left', validate='1:1', indicator=True))
    fac['matched_metadata'] = fac.pop('_merge').eq('both')
    fac['certified_beds'] = pd.to_numeric(fac.certified_beds)
    for col, bins in [('size_group', SIZE_BINS), ('size_group_week10', SIZE_BINS_WEEK10)]:
        fac[col] = [size_group(b, bins) if m else 'no metadata'
                    for b, m in zip(fac.certified_beds, fac.matched_metadata)]
    fac = fac.drop(columns='ccn').sort_values('PROVNUM')

    # The join must not multiply daily PBJ rows.
    daily = pbj.merge(meta, left_on='PROVNUM', right_on='ccn', how='left', validate='m:1')
    checks['daily_rows_after_join'] = len(daily)
    assert len(daily) == len(pbj)
    checks['matched_with_non_fl_metadata_state'] = int((fac.matched_metadata & fac.meta_state.ne('FL')).sum())
    fl_meta = set(meta.loc[meta.meta_state.eq('FL'), 'ccn'])
    # Reason unknown (closure, CCN change or no submission); report only as not present.
    checks['fl_snapshot_facilities_not_present_in_pbj_quarter'] = len(fl_meta - set(fac.PROVNUM))

    n = len(fac)
    rows = [('Florida facilities in PBJ', n),
            ('Joined to Provider Information', int(fac.matched_metadata.sum())),
            ('Not joined', int((~fac.matched_metadata).sum()))]
    rows += [(f'Size (primary): {g}', int(fac.size_group.eq(g).sum()))
             for g in [b[0] for b in SIZE_BINS] + ['missing beds', 'no metadata']]
    summary = pd.DataFrame(rows, columns=['item', 'facilities'])
    summary['share_%'] = (100 * summary.facilities / n).round(1)
    assert summary.facilities.iloc[3:].sum() == n

    beds = fac.loc[fac.matched_metadata, 'certified_beds']
    splits = pd.DataFrame([[name] + [int(beds.between(lo, hi).sum()) for _, lo, hi in bins]
                           for name, bins in SIZE_ALTERNATIVES.items()],
                          columns=['size split', 'group 1', 'group 2', 'group 3'])
    checks['facilities_with_exactly_120_beds'] = int(beds.eq(120).sum())

    # Secondary breakdowns for the 30/11 update (grouping only, not model inputs).
    matched = fac[fac.matched_metadata]
    owner = matched.ownership_type.str.split(' - ').str[0].value_counts().rename_axis('ownership').reset_index(name='facilities')
    rating = matched.overall_rating.fillna('missing').value_counts().sort_index().rename_axis('overall_rating').reset_index(name='facilities')

    fac.to_csv(out / f'facility_metadata_{a.quarter}.csv', index=False)
    summary.to_csv(out / f'facility_count_summary_{a.quarter}.csv', index=False)
    (out / f'facility_metadata_checks_{a.quarter}.json').write_text(json.dumps(checks, indent=2) + '\n')
    md = [f'# Florida facility count, PBJ {a.quarter.upper()} x Provider Information 2025-09-24', '',
          'Counts are facilities (distinct PROVNUM), not daily rows.', '',
          markdown(summary), '',
          '## Size splits compared (joined facilities)', '',
          'Primary split is fixed from the bed distribution before model results. '
          'The Week 10 split is kept for reference. Small groups are reported '
          'descriptively with their counts.', '',
          markdown(splits), '',
          '## Ownership (joined facilities)', '', markdown(owner), '',
          '## Overall star rating (joined facilities)', '', markdown(rating), '',
          '## Integrity checks', '', '```json', json.dumps(checks, indent=2), '```']
    (out / f'facility_count_summary_{a.quarter}.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
