# Daily validity check, PBJ Florida 2025Q1-Q3

Calendar 2025-01-01 to 2025-09-30 (273 days). Valid day: PBJ row present, MDScensus > 0, Hrs_CNA present and >= 0. A usable window needs 14 consecutive valid input days plus a valid target day (259 possible per facility).

## Facility-days

| item | facility-days |
| --- | --- |
| Facility-days on full calendar | 188097 |
| No PBJ row | 728 |
| MDScensus missing or <= 0 | 115 |
| Hrs_CNA missing | 0 |
| Hrs_CNA negative | 0 |
| Valid days | 187254 |
|   of which CNA = 0 | 128 |
|   of which y > 600 (flag only) | 0 |

## Facilities

| item | facilities |
| --- | --- |
| Facilities with any PBJ row | 689 |
| All calendar days valid | 683 |
| >= 99% of days valid | 683 |
| >= 95% of days valid | 683 |
| Any CNA = 0 day | 10 |
| CNA = 0 on > 1% of valid days | 6 |
| All 259 possible 14-day windows usable | 683 |
| >= 90% of possible windows usable | 683 |
| No usable window | 0 |

## Presence by quarter

| quarter | facilities |
| --- | --- |
| 2025q1 | 686 |
| 2025q2 | 687 |
| 2025q3 | 686 |
| present in every quarter | 683 |

## Ten facilities with the fewest valid days

| PROVNUM | valid_days | missing_row_days | invalid_census_days | missing_cna_days | zero_cna_days | longest_invalid_run | usable_14d_windows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 105549 | 19 | 181 | 73 | 0 | 0 | 254 | 5 |
| 105537 | 50 | 181 | 42 | 0 | 0 | 223 | 36 |
| 105292 | 181 | 92 | 0 | 0 | 0 | 92 | 167 |
| 105332 | 181 | 92 | 0 | 0 | 0 | 92 | 167 |
| 105664 | 181 | 92 | 0 | 0 | 0 | 92 | 167 |
| 106142 | 183 | 90 | 0 | 0 | 0 | 90 | 169 |
| 106077 | 273 | 0 | 0 | 0 | 36 | 0 | 259 |
| 105886 | 273 | 0 | 0 | 0 | 31 | 0 | 259 |
| 105210 | 273 | 0 | 0 | 0 | 28 | 0 | 259 |
| 105448 | 273 | 0 | 0 | 0 | 16 | 0 | 259 |

Outcome quantiles on valid days (CNA minutes per resident-day): {'0.0': 0.0, '0.01': 101.63, '0.5': 133.19, '0.99': 247.48, '1.0': 444.8}
