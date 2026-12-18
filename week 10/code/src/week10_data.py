"""Load, validate, and deterministically select the Week 10 facility cohort."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


FACILITY = "PROVNUM"
DATE = "date"
OUTCOME = "CNA_minutes_per_resident_day"


def load_2024(dataset_dir: Path) -> pd.DataFrame:
    frames = []
    for quarter in range(1, 5):
        path = dataset_dir / f"pbj_data_florida_with_rating_q{quarter}_2024.csv"
        frame = pd.read_csv(path, dtype={"PROVNUM": str}, low_memory=False)
        frame[DATE] = pd.to_datetime(frame["WorkDate"].astype(str), format="%Y%m%d")
        frame["MDScensus"] = pd.to_numeric(frame["MDScensus"], errors="coerce")
        frame["Hrs_CNA"] = pd.to_numeric(frame["Hrs_CNA"], errors="coerce")
        frame[OUTCOME] = np.where(
            frame["MDScensus"] > 0,
            60.0 * frame["Hrs_CNA"] / frame["MDScensus"],
            np.nan,
        )
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    duplicate_count = int(data.duplicated([FACILITY, DATE]).sum())
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate facility-date rows.")
    return data.sort_values([FACILITY, DATE]).reset_index(drop=True)


def load_bed_metadata(dataset_dir: Path) -> pd.DataFrame:
    path = dataset_dir / "star_rating_q2_2025.csv"
    frame = pd.read_csv(path, dtype={"CMS Certification Number (CCN)": str}, low_memory=False)
    frame[FACILITY] = frame["CMS Certification Number (CCN)"].str.zfill(6)
    frame["certified_beds"] = pd.to_numeric(frame["Number of Certified Beds"], errors="coerce")
    return frame[[FACILITY, "Provider Name", "certified_beds"]].drop_duplicates(FACILITY)


def stable_key(seed: int, facility_id: str) -> str:
    return hashlib.sha256(f"{seed}:{facility_id}".encode()).hexdigest()


def build_eligibility(data: pd.DataFrame, beds: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Build eligibility from data already restricted to Jan-Sep 2024."""
    rules = config["eligibility"]
    if data[DATE].max() > pd.Timestamp(rules["selection_period_end"]):
        raise ValueError("Facility selection data extend beyond the prespecified Sep 30 cutoff.")
    rows = []
    for facility_id, group in data.groupby(FACILITY, sort=True):
        valid = group[OUTCOME].notna()
        row = {
            "provider_id": facility_id,
            "facility_name": str(group["PROVNAME"].iloc[-1]),
            "observed_days": int(group[DATE].nunique()),
            "valid_cna_observations": int(valid.sum()),
            "positive_census_days": int((group["MDScensus"] > 0).sum()),
            "zero_cna_fraction": float((group.loc[valid, "Hrs_CNA"] == 0).mean()),
            "missingness_fraction": float(1.0 - valid.sum() / 274.0),
            "average_cna_staffing": float(group.loc[valid, OUTCOME].mean()),
            "average_resident_census": float(group.loc[group["MDScensus"] > 0, "MDScensus"].mean()),
        }
        reasons = []
        if row["observed_days"] < rules["minimum_observed_days"]:
            reasons.append("insufficient_observed_days")
        if row["valid_cna_observations"] < rules["minimum_valid_cna_days"]:
            reasons.append("insufficient_valid_cna_days")
        if row["positive_census_days"] < rules["minimum_positive_census_days"]:
            reasons.append("insufficient_positive_census_days")
        if row["zero_cna_fraction"] > rules["maximum_zero_cna_fraction"]:
            reasons.append("excess_zero_cna_days")
        row["eligibility_status"] = "eligible" if not reasons else "ineligible"
        row["ineligibility_reasons"] = ";".join(reasons)
        row["max_selection_input_date"] = group[DATE].max().date().isoformat()
        rows.append(row)
    cohort = pd.DataFrame(rows).merge(
        beds.rename(columns={"PROVNUM": "provider_id", "Provider Name": "metadata_facility_name"}),
        on="provider_id",
        how="left",
    )
    cohort.loc[cohort["certified_beds"].isna(), "eligibility_status"] = "ineligible"
    cohort.loc[cohort["certified_beds"].isna(), "ineligibility_reasons"] += ";missing_certified_beds"
    cohort["size_group"] = np.select(
        [cohort["certified_beds"] < 50, cohort["certified_beds"].between(50, 100), cohort["certified_beds"] > 100],
        ["small", "medium", "large"],
        default="unknown",
    )
    return cohort


def select_facilities(cohort: pd.DataFrame, config: dict) -> pd.DataFrame:
    seed = int(config["seed"])
    count = int(config["facilities_per_size_group"])
    selected = []
    for size_group in ["small", "medium", "large"]:
        eligible = cohort.loc[
            cohort["eligibility_status"].eq("eligible") & cohort["size_group"].eq(size_group)
        ].copy()
        eligible["selection_key"] = eligible["provider_id"].map(lambda value: stable_key(seed, value))
        chosen = eligible.sort_values("selection_key").head(count).copy()
        if len(chosen) != count:
            raise ValueError(f"Only {len(chosen)} eligible {size_group} facilities.")
        chosen["selection_seed"] = seed
        chosen["selected"] = 1
        chosen["selection_uses_q4_performance"] = 0
        selected.append(chosen)
    return pd.concat(selected, ignore_index=True).sort_values(["size_group", "provider_id"])


def add_q4_followup(selected: pd.DataFrame, full_data: pd.DataFrame) -> pd.DataFrame:
    """Describe Q4 availability only after the Jan-Sep sample is frozen."""
    rows = []
    for facility_id in selected["provider_id"]:
        group = full_data.loc[
            full_data[FACILITY].eq(facility_id)
            & full_data[DATE].between("2024-10-01", "2024-12-31")
        ]
        rows.append({
            "provider_id": facility_id,
            "q4_observed_days_after_selection": int(group[DATE].nunique()),
            "q4_valid_cna_days_after_selection": int(group[OUTCOME].notna().sum()),
            "q4_complete_after_selection": int(group[DATE].nunique() == 92 and group[OUTCOME].notna().sum() == 92),
        })
    return selected.merge(pd.DataFrame(rows), on="provider_id", how="left")


def extreme_observation_audit(full_data: pd.DataFrame, evaluated: pd.DataFrame) -> pd.DataFrame:
    ids = set(evaluated.loc[evaluated["size_group"].eq("small"), "provider_id"])
    rows = full_data.loc[full_data[FACILITY].isin(ids)].copy()
    rows = rows.loc[rows[OUTCOME].eq(0) | rows[OUTCOME].gt(300)].copy()
    rows["recalculated_cna_minutes"] = 60.0 * rows["Hrs_CNA"] / rows["MDScensus"]
    rows["formula_matches"] = np.isclose(rows[OUTCOME], rows["recalculated_cna_minutes"], equal_nan=False).astype(int)
    rows["audit_interpretation"] = np.where(
        rows[OUTCOME].eq(0),
        "raw Hrs_CNA is zero with positive census; retained as reported",
        "high ratio is explained by high CNA hours divided by low resident census; retained",
    )
    return rows[[FACILITY, "PROVNAME", DATE, "Hrs_CNA", "MDScensus", OUTCOME, "recalculated_cna_minutes", "formula_matches", "audit_interpretation"]]


def complete_series(data: pd.DataFrame, facility_id: str) -> pd.Series:
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    group = data.loc[data[FACILITY].eq(facility_id)].set_index(DATE)[OUTCOME].reindex(dates)
    development = group.loc[:"2024-09-30"]
    if development.isna().any():
        raise ValueError(f"Facility {facility_id} has missing Jan-Sep observations; no interpolation is allowed.")
    test = group.loc["2024-10-01":]
    return pd.concat([development, test])
