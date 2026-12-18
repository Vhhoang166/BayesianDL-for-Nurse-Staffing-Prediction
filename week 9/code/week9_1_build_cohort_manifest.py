"""Week 9 preflight: build a leakage-safe forecasting cohort manifest.

This is intentionally the first Week 9 coding task. It does not fit a model.
It inventories the Florida PBJ files, fixes the chronological experiment
windows, and creates facility eligibility flags without selecting facilities
from their test-period staffing behavior.

The script uses only the Python standard library so it can run before a project
virtual environment is restored.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
DATA_DIR = ROOT / "dataset"
OUT_DIR = ROOT / 'week 9' / 'visualizations'

RANDOM_SEED = 42
MIN_DATE_COVERAGE = 0.95
MIN_POSITIVE_CENSUS_FRACTION = 0.99
MAX_PRETEST_CNA_ZERO_FRACTION = 0.01

DATA_FILES = [
    "pbj_data_florida_with_rating_q1_2024.csv",
    "pbj_data_florida_with_rating_q2_2024.csv",
    "pbj_data_florida_with_rating_q3_2024.csv",
    "pbj_data_florida_with_rating_q4_2024.csv",
    "pbj_data_florida_with_rating_q1_2025.csv",
    "pbj_data_florida_with_rating_q2_2025.csv",
]

REQUIRED_COLUMNS = {
    "PROVNUM",
    "PROVNAME",
    "CITY",
    "COUNTY_NAME",
    "WorkDate",
    "MDScensus",
    "Hrs_CNA",
    "Hrs_RN",
    "overall_rating",
}

# Atomic, non-overlapping periods. Development settings are chosen on the
# validation period. The final model may then be refit through 2025-03-31.
PERIODS = {
    "development_train": (date(2024, 1, 1), date(2024, 6, 30)),
    "development_peer_selection": (date(2024, 7, 1), date(2024, 9, 30)),
    "development_validation": (date(2024, 10, 1), date(2024, 12, 31)),
    "final_peer_selection": (date(2025, 1, 1), date(2025, 3, 31)),
    "primary_test": (date(2025, 4, 1), date(2025, 5, 31)),
    "q2_robustness_extension": (date(2025, 6, 1), date(2025, 6, 30)),
}

SELECTION_PERIODS = (
    "development_train",
    "development_peer_selection",
    "development_validation",
    "final_peer_selection",
)
ELIGIBILITY_PERIODS = SELECTION_PERIODS + ("primary_test",)


@dataclass
class PeriodStats:
    rows: int = 0
    dates: set[date] = field(default_factory=set)
    positive_census_dates: set[date] = field(default_factory=set)
    valid_cna_dates: set[date] = field(default_factory=set)
    valid_rn_dates: set[date] = field(default_factory=set)
    zero_cna_dates: set[date] = field(default_factory=set)
    zero_rn_dates: set[date] = field(default_factory=set)


def parse_date(value: str) -> date:
    return datetime.strptime(value.strip(), "%Y%m%d").date()


def parse_float(value: str) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def expected_days(start: date, end: date) -> int:
    return (end - start).days + 1


def period_for(day: date) -> str | None:
    for name, (start, end) in PERIODS.items():
        if start <= day <= end:
            return name
    return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames: Iterable[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def non_overlapping_periods() -> bool:
    ordered = sorted(PERIODS.items(), key=lambda item: item[1][0])
    return all(left[1][1] < right[1][0] for left, right in zip(ordered, ordered[1:]))


def build_manifest() -> dict[str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stats: dict[tuple[str, str], PeriodStats] = defaultdict(PeriodStats)
    facility_metadata: dict[str, dict] = {}
    inventory_rows: list[dict] = []
    missing_files: list[str] = []
    missing_columns: dict[str, list[str]] = {}
    unmapped_rows = 0

    for filename in DATA_FILES:
        path = DATA_DIR / filename
        if not path.exists():
            missing_files.append(filename)
            continue

        file_dates: set[date] = set()
        facilities: set[str] = set()
        row_count = 0
        positive_census_rows = 0
        zero_cna_rows = 0
        zero_rn_rows = 0

        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = set(reader.fieldnames or [])
            absent = sorted(REQUIRED_COLUMNS - columns)
            if absent:
                missing_columns[filename] = absent
                continue

            for row in reader:
                row_count += 1
                facility_id = row["PROVNUM"].strip()
                work_date = parse_date(row["WorkDate"])
                facilities.add(facility_id)
                file_dates.add(work_date)
                period_name = period_for(work_date)
                if period_name is None:
                    unmapped_rows += 1
                    continue

                census = parse_float(row["MDScensus"])
                cna_hours = parse_float(row["Hrs_CNA"])
                rn_hours = parse_float(row["Hrs_RN"])
                item = stats[(facility_id, period_name)]
                item.rows += 1
                item.dates.add(work_date)

                if census is not None and census > 0:
                    item.positive_census_dates.add(work_date)
                    positive_census_rows += 1
                    if cna_hours is not None:
                        item.valid_cna_dates.add(work_date)
                        if cna_hours == 0:
                            item.zero_cna_dates.add(work_date)
                            zero_cna_rows += 1
                    if rn_hours is not None:
                        item.valid_rn_dates.add(work_date)
                        if rn_hours == 0:
                            item.zero_rn_dates.add(work_date)
                            zero_rn_rows += 1

                # Metadata must come from pre-test data only.
                if work_date <= PERIODS["final_peer_selection"][1]:
                    previous = facility_metadata.get(facility_id)
                    if previous is None or work_date >= previous["metadata_date"]:
                        facility_metadata[facility_id] = {
                            "metadata_date": work_date,
                            "facility_name": row["PROVNAME"].strip(),
                            "city": row["CITY"].strip(),
                            "county": row["COUNTY_NAME"].strip(),
                            "overall_rating": row["overall_rating"].strip(),
                        }

        inventory_rows.append(
            {
                "file": filename,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "rows": row_count,
                "facilities": len(facilities),
                "first_date": min(file_dates).isoformat() if file_dates else "",
                "last_date": max(file_dates).isoformat() if file_dates else "",
                "distinct_dates": len(file_dates),
                "positive_census_rows": positive_census_rows,
                "zero_cna_rows": zero_cna_rows,
                "zero_rn_rows": zero_rn_rows,
            }
        )

    if missing_files or missing_columns:
        raise RuntimeError(
            f"Dataset preflight failed. Missing files={missing_files}; missing columns={missing_columns}"
        )

    facilities = sorted({facility for facility, _ in stats})
    coverage_rows: list[dict] = []
    manifest_rows: list[dict] = []
    duplicate_facility_dates = 0

    for facility_id in facilities:
        period_values: dict[str, dict] = {}
        for period_name, (start, end) in PERIODS.items():
            item = stats[(facility_id, period_name)]
            expected = expected_days(start, end)
            observed = len(item.dates)
            duplicate_rows = max(item.rows - observed, 0)
            duplicate_facility_dates += duplicate_rows
            values = {
                "expected_days": expected,
                "observed_days": observed,
                "date_coverage": observed / expected,
                "positive_census_fraction": len(item.positive_census_dates) / expected,
                "valid_cna_fraction": len(item.valid_cna_dates) / expected,
                "valid_rn_fraction": len(item.valid_rn_dates) / expected,
                "zero_cna_days": len(item.zero_cna_dates),
                "zero_rn_days": len(item.zero_rn_dates),
                "duplicate_rows": duplicate_rows,
            }
            period_values[period_name] = values
            coverage_rows.append({"facility_id": facility_id, "period": period_name, **values})

        pretest_dates = sum(period_values[p]["observed_days"] for p in SELECTION_PERIODS)
        pretest_cna_zero_days = sum(period_values[p]["zero_cna_days"] for p in SELECTION_PERIODS)
        pretest_rn_zero_days = sum(period_values[p]["zero_rn_days"] for p in SELECTION_PERIODS)
        pretest_cna_zero_fraction = pretest_cna_zero_days / pretest_dates if pretest_dates else 1.0
        pretest_rn_zero_fraction = pretest_rn_zero_days / pretest_dates if pretest_dates else 1.0

        common_coverage = all(
            period_values[p]["date_coverage"] >= MIN_DATE_COVERAGE
            and period_values[p]["positive_census_fraction"] >= MIN_POSITIVE_CENSUS_FRACTION
            and period_values[p]["duplicate_rows"] == 0
            for p in ELIGIBILITY_PERIODS
        )
        cna_valid = all(period_values[p]["valid_cna_fraction"] >= MIN_DATE_COVERAGE for p in ELIGIBILITY_PERIODS)
        rn_valid = all(period_values[p]["valid_rn_fraction"] >= MIN_DATE_COVERAGE for p in ELIGIBILITY_PERIODS)
        eligible_cna = common_coverage and cna_valid and pretest_cna_zero_fraction <= MAX_PRETEST_CNA_ZERO_FRACTION
        # RN zero days are flagged, not excluded, because they may reflect real
        # coverage patterns and require a prespecified sensitivity analysis.
        eligible_rn = common_coverage and rn_valid

        common_reasons = []
        for p in ELIGIBILITY_PERIODS:
            if period_values[p]["date_coverage"] < MIN_DATE_COVERAGE:
                common_reasons.append(f"{p}:date_coverage")
            if period_values[p]["positive_census_fraction"] < MIN_POSITIVE_CENSUS_FRACTION:
                common_reasons.append(f"{p}:positive_census")
            if period_values[p]["duplicate_rows"]:
                common_reasons.append(f"{p}:duplicate_dates")
        cna_reasons = list(common_reasons)
        rn_reasons = list(common_reasons)
        for p in ELIGIBILITY_PERIODS:
            if period_values[p]["valid_cna_fraction"] < MIN_DATE_COVERAGE:
                cna_reasons.append(f"{p}:valid_cna")
            if period_values[p]["valid_rn_fraction"] < MIN_DATE_COVERAGE:
                rn_reasons.append(f"{p}:valid_rn")
        if pretest_cna_zero_fraction > MAX_PRETEST_CNA_ZERO_FRACTION:
            cna_reasons.append("pretest:cna_zero_fraction")

        metadata = facility_metadata.get(facility_id, {})
        manifest_rows.append(
            {
                "facility_id": facility_id,
                "facility_name": metadata.get("facility_name", ""),
                "city": metadata.get("city", ""),
                "county": metadata.get("county", ""),
                "overall_rating_pretest": metadata.get("overall_rating", ""),
                "eligible_primary_cna": int(eligible_cna),
                "eligible_secondary_rn": int(eligible_rn),
                "cna_ineligibility_reasons": ";".join(sorted(set(cna_reasons))),
                "rn_ineligibility_reasons": ";".join(sorted(set(rn_reasons))),
                "pretest_cna_zero_fraction": round(pretest_cna_zero_fraction, 8),
                "pretest_rn_zero_fraction": round(pretest_rn_zero_fraction, 8),
                "rn_zero_day_sensitivity_flag": int(pretest_rn_zero_fraction > 0.01),
                "selection_uses_test_staffing_values": 0,
            }
        )

    split_rows: list[dict] = []
    for period_name, (start, end) in PERIODS.items():
        period_facilities = [facility for facility in facilities if stats[(facility, period_name)].dates]
        split_rows.append(
            {
                "period": period_name,
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "expected_days": expected_days(start, end),
                "facilities_with_any_data": len(period_facilities),
                "facilities_with_95pct_date_coverage": sum(
                    len(stats[(facility, period_name)].dates) / expected_days(start, end) >= MIN_DATE_COVERAGE
                    for facility in period_facilities
                ),
                "role": {
                    "development_train": "fit candidate models and preprocessing for the 2024 validation experiment",
                    "development_peer_selection": "construct candidate clusters and neighbors for the 2024 validation experiment",
                    "development_validation": "chronological model and hyperparameter selection",
                    "final_peer_selection": "freeze Q1 2025 clusters and neighbors; final refit may use data through this date",
                    "primary_test": "retrospective rolling-origin and fixed-origin evaluation; already inspected in Week 8 and not confirmatory",
                    "q2_robustness_extension": "June robustness extension; not pristine because earlier Week 7 work inspected full Q2",
                }[period_name],
            }
        )

    checks = [
        {
            "check": "atomic_periods_do_not_overlap",
            "status": "PASS" if non_overlapping_periods() else "FAIL",
            "detail": json.dumps({name: [start.isoformat(), end.isoformat()] for name, (start, end) in PERIODS.items()}),
        },
        {
            "check": "all_required_files_and_columns_present",
            "status": "PASS",
            "detail": f"{len(DATA_FILES)} files checked",
        },
        {
            "check": "all_rows_map_to_prespecified_periods",
            "status": "PASS" if unmapped_rows == 0 else "FAIL",
            "detail": f"unmapped_rows={unmapped_rows}",
        },
        {
            "check": "no_duplicate_facility_dates",
            "status": "PASS" if duplicate_facility_dates == 0 else "FAIL",
            "detail": f"duplicate_rows={duplicate_facility_dates}",
        },
        {
            "check": "primary_cna_cohort_is_nonempty",
            "status": "PASS" if any(row["eligible_primary_cna"] for row in manifest_rows) else "FAIL",
            "detail": f"eligible_facilities={sum(row['eligible_primary_cna'] for row in manifest_rows)}",
        },
        {
            "check": "q2_extension_excluded_from_selection",
            "status": "PASS" if "q2_robustness_extension" not in SELECTION_PERIODS else "FAIL",
            "detail": "2025-06-01 through 2025-06-30 is not used for cohort, peer, or model selection, but is not claimed as a pristine holdout",
        },
    ]

    config = {
        "week": 9,
        "random_seed": RANDOM_SEED,
        "primary_outcome": "cna_minutes_per_resident = 60 * Hrs_CNA / MDScensus",
        "secondary_outcome": "rn_minutes_per_resident = 60 * Hrs_RN / MDScensus",
        "periods": {name: {"start": start.isoformat(), "end": end.isoformat()} for name, (start, end) in PERIODS.items()},
        "final_refit_window": {"start": "2024-01-01", "end": "2025-03-31"},
        "clustering_and_neighbor_window": {"start": "2025-01-01", "end": "2025-03-31"},
        "eligibility": {
            "minimum_date_coverage_each_required_period": MIN_DATE_COVERAGE,
            "minimum_positive_census_fraction_each_required_period": MIN_POSITIVE_CENSUS_FRACTION,
            "maximum_pretest_cna_zero_fraction": MAX_PRETEST_CNA_ZERO_FRACTION,
            "test_staffing_values_used_for_selection": False,
        },
        "week7_historical_composite_weights": {
            "CNA": {"standardized_dtw": 0.25, "correlation_distance": 0.10, "level_difference": 0.65},
            "RN": {"standardized_dtw": 0.10, "correlation_distance": 0.10, "level_difference": 0.80},
        },
        "primary_forecast_design": {
            "type": "rolling_origin",
            "horizon_days": 7,
            "peer_set_frozen_at": "2025-03-31",
            "evaluation_start": "2025-04-01",
            "evaluation_end": "2025-05-31",
            "confirmatory_status": "retrospective; April-May outcomes were already inspected in Week 8",
        },
        "secondary_forecast_design": {
            "type": "fixed_origin_recursive_stress_test",
            "origin": "2025-03-31",
            "horizon_days": 61,
        },
        "nearest_neighbor_k": [5, 10, 20],
        "prediction_interval_levels": [0.80, 0.90, 0.95],
        "future_confirmatory_test": {
            "recommended_dates": {"start": "2025-07-01", "end": "2025-09-30"},
            "status": "requires Q3 2025 PBJ data not currently in the repository",
            "rule": "freeze the Week 9 protocol before inspecting outcomes",
        },
    }

    write_csv(OUT_DIR / "week9_data_inventory.csv", inventory_rows)
    write_csv(OUT_DIR / "week9_facility_period_coverage.csv", coverage_rows)
    write_csv(OUT_DIR / "week9_cohort_manifest.csv", manifest_rows)
    write_csv(OUT_DIR / "week9_split_summary.csv", split_rows)
    write_csv(OUT_DIR / "week9_preflight_checks.csv", checks)
    with (OUT_DIR / "week9_experiment_config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")

    if any(row["status"] == "FAIL" for row in checks):
        failed = [row["check"] for row in checks if row["status"] == "FAIL"]
        raise RuntimeError(f"Week 9 preflight checks failed: {failed}")

    return {
        "files": len(inventory_rows),
        "facilities": len(facilities),
        "eligible_cna": sum(row["eligible_primary_cna"] for row in manifest_rows),
        "eligible_rn": sum(row["eligible_secondary_rn"] for row in manifest_rows),
    }


def main() -> None:
    counts = build_manifest()
    print("Week 9 cohort preflight complete.")
    print(f"Dataset files: {counts['files']}")
    print(f"Unique Florida facilities: {counts['facilities']}")
    print(f"Eligible primary CNA facilities: {counts['eligible_cna']}")
    print(f"Eligible secondary RN facilities: {counts['eligible_rn']}")
    print(f"Outputs: {OUT_DIR}")


if __name__ == "__main__":
    main()
