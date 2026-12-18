# Daily validity check, PBJ Florida 2025Q4

Calendar 2025-10-01 to 2025-12-31 (92 days). Valid day: PBJ row present, MDScensus > 0, Hrs_CNA present and >= 0. A usable window needs 14 consecutive valid input days plus a valid target day (78 possible per facility).

## Facility-days

| item | facility-days |
| --- | --- |
| Facility-days on full calendar | 63388 |
| No PBJ row | 0 |
| MDScensus missing or <= 0 | 29 |
| Hrs_CNA missing | 0 |
| Hrs_CNA negative | 0 |
| Valid days | 63359 |
|   of which CNA = 0 | 76 |
|   of which y > 600 (flag only) | 1 |

## Facilities

| item | facilities |
| --- | --- |
| Facilities with any PBJ row | 689 |
| All calendar days valid | 688 |
| >= 99% of days valid | 688 |
| >= 95% of days valid | 688 |
| Any CNA = 0 day | 9 |
| CNA = 0 on > 1% of valid days | 9 |
| All 78 possible 14-day windows usable | 688 |
| >= 90% of possible windows usable | 688 |
| No usable window | 0 |

## Presence by quarter

| quarter | facilities |
| --- | --- |
| 2025q4 | 689 |
| present in every quarter | 689 |

## Ten facilities with the fewest valid days

| PROVNUM | valid_days | missing_row_days | invalid_census_days | missing_cna_days | zero_cna_days | longest_invalid_run | usable_14d_windows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105974 | 63 | 0 | 29 | 0 | 0 | 29 | 49 |
| 105961 | 92 | 0 | 0 | 0 | 61 | 0 | 78 |
| 105237 | 92 | 0 | 0 | 0 | 3 | 0 | 78 |
| 105813 | 92 | 0 | 0 | 0 | 2 | 0 | 78 |
| 105886 | 92 | 0 | 0 | 0 | 2 | 0 | 78 |
| 105892 | 92 | 0 | 0 | 0 | 2 | 0 | 78 |
| 105963 | 92 | 0 | 0 | 0 | 2 | 0 | 78 |
| 106009 | 92 | 0 | 0 | 0 | 2 | 0 | 78 |
| 105632 | 92 | 0 | 0 | 0 | 1 | 0 | 78 |
| 106138 | 92 | 0 | 0 | 0 | 1 | 0 | 78 |

Outcome quantiles on valid days (CNA minutes per resident-day): {'0.0': 0.0, '0.01': 105.0, '0.5': 132.92, '0.99': 233.42, '1.0': 3936.0}
