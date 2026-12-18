"""Build the Week 14 benchmark cohort: Florida facilities with complete 2025 data.

Rule (fixed before any Q1/Q2 2026 data are opened):
  1. Start from the facilities present in PBJ Q4 2025.
  2. Require all 365 calendar days of 2025 to be valid (PBJ row present,
     MDScensus > 0, Hrs_CNA present and >= 0). Training days come from the
     Q1-Q3 audit, validation days from the Q4 audit.
  3. Require zero-CNA days <= 1% of the 365 valid days, i.e. at most 3 days.
     The share is computed over the whole year, not separately per period
     (separate thresholds would keep 668 facilities instead of 676).

This is the cohort with complete 2025 data. It uses validation-period (Q4) data
for eligibility, so it is not a list fixed from data up to Sep 30 alone.
Unusual values are only flagged in the audits; no outlier trimming is applied.

Run from the project root after 01 and 02:
    python3 "week 14/code/03_build_cohort.py"
"""
import argparse
import json
from pathlib import Path

import pandas as pd

YEAR_DAYS = 365
MAX_ZERO_SHARE = 0.01
EXPECTED = {'start': 689, 'complete_2025': 682, 'cohort': 676,
            'size': {'<=100 beds': 166, '101-120 beds': 323, '>120 beds': 187}}


def markdown(df):
    cells = [list(map(str, df.columns))] + df.astype(str).values.tolist()
    lines = ['| ' + ' | '.join(r) + ' |' for r in cells]
    return '\n'.join([lines[0], '| ' + ' | '.join('---' for _ in df.columns) + ' |', *lines[1:]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--no-expect', action='store_true', help='skip the count assertions')
    a = ap.parse_args()
    root = Path(a.root).resolve()
    d = root / 'week 14/visualizations/data_checks'
    out = root / 'week 14/visualizations/cohort'
    out.mkdir(parents=True, exist_ok=True)

    read = lambda name: pd.read_csv(d / name, dtype={'PROVNUM': str})
    meta = read('facility_metadata_2025q4.csv')[['PROVNUM', 'PROVNAME', 'certified_beds', 'size_group',
                                                   'ownership_type', 'overall_rating']]
    cols = ['PROVNUM', 'valid_days', 'zero_cna_days', 'missing_row_days', 'invalid_census_days']
    tr = read('daily_validity_by_facility_2025q1-q3.csv')[cols]
    va = read('daily_validity_by_facility_2025q4.csv')[cols]

    c = (meta.merge(tr, on='PROVNUM', how='left', validate='1:1')
             .merge(va, on='PROVNUM', how='left', validate='1:1', suffixes=('_train', '_validation')))
    assert c.valid_days_validation.notna().all()  # every start ID is in the Q4 audit
    c['has_train_history'] = c.valid_days_train.notna()
    c = c.fillna({k: 0 for k in c.columns if k.endswith('_train')})
    c['valid_days_2025'] = (c.valid_days_train + c.valid_days_validation).astype(int)
    c['zero_cna_days_2025'] = (c.zero_cna_days_train + c.zero_cna_days_validation).astype(int)
    c['complete_2025'] = c.valid_days_2025.eq(YEAR_DAYS)
    share = c.zero_cna_days_2025 / c.valid_days_2025.where(c.valid_days_2025 > 0)
    c['zero_ok'] = share.le(MAX_ZERO_SHARE)  # compare the unrounded share
    c['zero_cna_share_2025'] = share.round(4)  # rounded for reporting only
    c['in_cohort'] = c.complete_2025 & c.zero_ok

    def reason(r):
        if not r.has_train_history:
            return 'no Q1-Q3 2025 history'
        if not r.complete_2025:
            return f'incomplete 2025 history ({r.valid_days_2025}/{YEAR_DAYS} valid days)'
        if not r.zero_ok:
            return f'zero-CNA share {r.zero_cna_share_2025:.1%} > 1% of 2025 days'
        return ''
    c['exclusion_reason'] = c.apply(reason, axis=1)
    c = c.sort_values('PROVNUM')

    flow = {'start': len(c), 'complete_2025': int(c.complete_2025.sum()), 'cohort': int(c.in_cohort.sum())}
    size = (c.groupby('size_group').agg(present_in_q4=('PROVNUM', 'size'), kept=('in_cohort', 'sum'))
             .reindex(list(EXPECTED['size'])).reset_index())
    size['excluded'] = size.present_in_q4 - size.kept
    size['excluded_%'] = (100 * size.excluded / size.present_in_q4).round(1)
    size.loc[len(size)] = ['Total', len(c), flow['cohort'], len(c) - flow['cohort'],
                           round(100 * (len(c) - flow['cohort']) / len(c), 1)]
    if not a.no_expect:
        assert {k: flow[k] for k in ['start', 'complete_2025', 'cohort']} == {k: EXPECTED[k] for k in flow}, flow
        assert dict(zip(size.size_group[:-1], size.kept[:-1])) == EXPECTED['size'], size

    c.to_csv(out / 'cohort_2025.csv', index=False)
    (out / 'cohort_ids.txt').write_text('\n'.join(c.loc[c.in_cohort, 'PROVNUM']) + '\n')
    excluded = c.loc[~c.in_cohort, ['PROVNUM', 'size_group', 'valid_days_2025', 'zero_cna_days_2025',
                                     'exclusion_reason']]
    rule = {'start': 'facilities present in PBJ Q4 2025', 'valid_day': 'PBJ row, MDScensus > 0, Hrs_CNA >= 0',
            'complete_days_required': YEAR_DAYS, 'max_zero_cna_share_2025': MAX_ZERO_SHARE,
            'zero_share_scope': 'whole 2025 year (train + validation), not per period', 'flow': flow}
    (out / 'cohort_rule.json').write_text(json.dumps(rule, indent=2) + '\n')
    md = ['# Week 14 cohort: Florida facilities with complete 2025 data', '',
          f'Flow: {flow["start"]} present in PBJ Q4 2025 -> {flow["complete_2025"]} with all {YEAR_DAYS} '
          f'days valid -> {flow["cohort"]} with zero-CNA days <= 1% of 2025.', '',
          'Eligibility uses Q4 2025 (validation) as well as Q1-Q3, so this is the cohort with complete 2025 '
          'data, not a list fixed from data up to Sep 30. No Q1/Q2 2026 data were used.', '',
          '## By size group', '', markdown(size), '',
          'Exclusion rates are low in all three groups; the <=100-bed group has the highest rate.', '',
          '## Excluded facilities', '', markdown(excluded)]
    (out / 'cohort_summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
