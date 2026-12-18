# Florida facility count, PBJ 2025Q4 x Provider Information 2025-09-24

Counts are facilities (distinct PROVNUM), not daily rows.

| item | facilities | share_% |
| --- | --- | --- |
| Florida facilities in PBJ | 689 | 100.0 |
| Joined to Provider Information | 689 | 100.0 |
| Not joined | 0 | 0.0 |
| Size (primary): <=100 beds | 172 | 25.0 |
| Size (primary): 101-120 beds | 328 | 47.6 |
| Size (primary): >120 beds | 189 | 27.4 |
| Size (primary): missing beds | 0 | 0.0 |
| Size (primary): no metadata | 0 | 0.0 |

## Size splits compared (joined facilities)

Primary split is fixed from the bed distribution before model results. The Week 10 split is kept for reference. Small groups are reported descriptively with their counts.

| size split | group 1 | group 2 | group 3 |
| --- | --- | --- | --- |
| Week 10: <50 / 50-100 / >100 | 34 | 138 | 517 |
| <=99 / 100-150 / >150 | 162 | 395 | 132 |
| Primary: <=100 / 101-120 / >120 | 172 | 328 | 189 |
| Tertiles: <=116 / 117-120 / >120 | 235 | 265 | 189 |

## Ownership (joined facilities)

| ownership | facilities |
| --- | --- |
| For profit | 543 |
| Non profit | 129 |
| Government | 17 |

## Overall star rating (joined facilities)

| overall_rating | facilities |
| --- | --- |
| 1 | 107 |
| 2 | 135 |
| 3 | 150 |
| 4 | 138 |
| 5 | 153 |
| missing | 6 |

## Integrity checks

```json
{
  "pbj_rows": 63388,
  "pbj_states": [
    "FL"
  ],
  "pbj_date_range": [
    "20251001",
    "20251231"
  ],
  "pbj_duplicate_facility_days": 0,
  "pbj_provnum_lengths": [
    6
  ],
  "snapshot_rows": 14752,
  "snapshot_duplicate_ccn": 0,
  "daily_rows_after_join": 63388,
  "matched_with_non_fl_metadata_state": 0,
  "fl_snapshot_facilities_not_present_in_pbj_quarter": 6,
  "facilities_with_exactly_120_beds": 256
}
```
