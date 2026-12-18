"""PBJ loading, 2024 eligibility, alignment, and prevalidation portfolio selection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ValidationConfig


FACILITY_COL = "PROVNUM"
DATE_COL = "WorkDate"
FILES_2024 = (
    "pbj_data_florida_with_rating_q1_2024.csv",
    "pbj_data_florida_with_rating_q2_2024.csv",
    "pbj_data_florida_with_rating_q3_2024.csv",
    "pbj_data_florida_with_rating_q4_2024.csv",
)


@dataclass
class FacilityData:
    facility_id: str
    name: str
    city: str
    county: str
    rating: float
    mean: float
    std: float
    train_z: np.ndarray
    prevalidation_z: np.ndarray
    peer_raw: np.ndarray
    validation_raw: np.ndarray
    train_imputed_days: int
    peer_imputed_days: int
    validation_observed_days: int


def load_pbj_2024(dataset_dir: Path) -> pd.DataFrame:
    frames = []
    for filename in FILES_2024:
        frame = pd.read_csv(dataset_dir / filename, dtype={FACILITY_COL: str}, low_memory=False)
        frame[DATE_COL] = pd.to_datetime(frame[DATE_COL].astype(str), format="%Y%m%d")
        census = pd.to_numeric(frame["MDScensus"], errors="coerce")
        cna_hours = pd.to_numeric(frame["Hrs_CNA"], errors="coerce")
        frame["cna_minutes_per_resident"] = np.where(
            census > 0, 60.0 * cna_hours / census, np.nan
        )
        frame["positive_census"] = census > 0
        frame["cna_zero"] = cna_hours == 0
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    duplicates = int(data.duplicated([FACILITY_COL, DATE_COL]).sum())
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate facility-date rows in 2024 data.")
    return data


def _period_quality(sub: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    expected = (end - start).days + 1
    period = sub.loc[sub[DATE_COL].between(start, end)]
    observed = int(period[DATE_COL].nunique())
    positive = int(period.loc[period["positive_census"], DATE_COL].nunique())
    valid = int(period.loc[period["cna_minutes_per_resident"].notna(), DATE_COL].nunique())
    zero = int(period.loc[period["cna_zero"] & period["positive_census"], DATE_COL].nunique())
    return {
        "expected": expected,
        "observed": observed,
        "date_coverage": observed / expected,
        "positive_census_fraction": positive / expected,
        "valid_cna_fraction": valid / expected,
        "zero_cna_fraction": zero / max(valid, 1),
    }


def build_development_cohort(data: pd.DataFrame, config: ValidationConfig) -> pd.DataFrame:
    periods = {
        "train": (pd.Timestamp(config.model_train_start), pd.Timestamp(config.model_train_end)),
        "peer": (pd.Timestamp(config.peer_start), pd.Timestamp(config.peer_end)),
        "validation": (pd.Timestamp(config.validation_start), pd.Timestamp(config.validation_end)),
    }
    rows = []
    for facility_id, sub in data.groupby(FACILITY_COL, sort=True):
        row = {"facility_id": facility_id}
        eligible = True
        reasons = []
        for name, (start, end) in periods.items():
            quality = _period_quality(sub, start, end)
            for key, value in quality.items():
                row[f"{name}_{key}"] = value
            if quality["date_coverage"] < config.minimum_date_coverage:
                eligible = False
                reasons.append(f"{name}_date_coverage")
            if quality["positive_census_fraction"] < config.minimum_positive_census_fraction:
                eligible = False
                reasons.append(f"{name}_positive_census")
            if quality["valid_cna_fraction"] < config.minimum_date_coverage:
                eligible = False
                reasons.append(f"{name}_valid_cna")
        prevalidation = sub.loc[sub[DATE_COL] <= periods["peer"][1]]
        valid_pre = prevalidation.loc[prevalidation["cna_minutes_per_resident"].notna()]
        zero_fraction = float(valid_pre["cna_zero"].mean()) if len(valid_pre) else 1.0
        row["prevalidation_zero_cna_fraction"] = zero_fraction
        if zero_fraction > config.maximum_cna_zero_fraction:
            eligible = False
            reasons.append("prevalidation_zero_cna")
        latest = prevalidation.sort_values(DATE_COL).iloc[-1]
        rating = pd.to_numeric(latest["overall_rating"], errors="coerce")
        row.update(
            {
                "facility_name": str(latest["PROVNAME"]),
                "city": str(latest["CITY"]),
                "county": str(latest["COUNTY_NAME"]),
                "overall_rating_prevalidation": float(rating) if pd.notna(rating) else np.nan,
                "eligible_development_cna": int(eligible),
                "ineligibility_reasons": ";".join(reasons),
                "selection_uses_validation_outcomes": 0,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _interpolate(values: pd.Series) -> tuple[np.ndarray, int]:
    missing = int(values.isna().sum())
    clean = values.interpolate(method="linear", limit_direction="both")
    if clean.isna().any():
        raise ValueError("A development series remains missing after interpolation.")
    return clean.to_numpy(float), missing


def align_facilities(
    data: pd.DataFrame, cohort: pd.DataFrame, config: ValidationConfig
) -> dict[str, FacilityData]:
    train_dates = pd.date_range(config.model_train_start, config.model_train_end, freq="D")
    peer_dates = pd.date_range(config.peer_start, config.peer_end, freq="D")
    prevalidation_dates = pd.date_range(config.model_train_start, config.peer_end, freq="D")
    validation_dates = pd.date_range(config.validation_start, config.validation_end, freq="D")
    metadata = cohort.set_index("facility_id")
    groups = {facility_id: sub.set_index(DATE_COL) for facility_id, sub in data.groupby(FACILITY_COL)}
    result = {}
    eligible_ids = cohort.loc[cohort["eligible_development_cna"] == 1, "facility_id"]
    for facility_id in eligible_ids:
        values = groups[facility_id]["cna_minutes_per_resident"]
        train_raw, train_missing = _interpolate(values.reindex(train_dates))
        peer_raw, peer_missing = _interpolate(values.reindex(peer_dates))
        prevalidation_raw, _ = _interpolate(values.reindex(prevalidation_dates))
        validation_raw = values.reindex(validation_dates).to_numpy(float)
        mean = float(train_raw.mean())
        std = float(train_raw.std(ddof=0))
        if std < 1e-8:
            std = 1.0
        meta = metadata.loc[facility_id]
        result[facility_id] = FacilityData(
            facility_id=facility_id,
            name=str(meta["facility_name"]),
            city=str(meta["city"]),
            county=str(meta["county"]),
            rating=float(meta["overall_rating_prevalidation"]),
            mean=mean,
            std=std,
            train_z=(train_raw - mean) / std,
            prevalidation_z=(prevalidation_raw - mean) / std,
            peer_raw=peer_raw,
            validation_raw=validation_raw,
            train_imputed_days=train_missing,
            peer_imputed_days=peer_missing,
            validation_observed_days=int(np.isfinite(validation_raw).sum()),
        )
    return result


def _stable_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def select_portfolio(
    facilities: dict[str, FacilityData], config: ValidationConfig
) -> pd.DataFrame:
    rows = [
        {
            "facility_id": item.facility_id,
            "facility_name": item.name,
            "city": item.city,
            "county": item.county,
            "overall_rating_prevalidation": item.rating,
            "peer_window_mean_cna": float(item.peer_raw.mean()),
            "peer_window_std_cna": float(item.peer_raw.std(ddof=0)),
        }
        for item in facilities.values()
    ]
    table = pd.DataFrame(rows)
    table["level_quartile"] = pd.qcut(table["peer_window_mean_cna"], 4, labels=False, duplicates="drop").astype(int) + 1
    table["volatility_quartile"] = pd.qcut(table["peer_window_std_cna"], 4, labels=False, duplicates="drop").astype(int) + 1
    table["rating_group"] = table["overall_rating_prevalidation"].fillna(0).round().astype(int)
    table["stratum"] = (
        "R" + table["rating_group"].astype(str)
        + "_L" + table["level_quartile"].astype(str)
        + "_V" + table["volatility_quartile"].astype(str)
    )
    table["selection_hash"] = table["facility_id"].map(lambda value: _stable_key(value, config.seed))
    groups = {
        name: group.sort_values("selection_hash").reset_index(drop=True)
        for name, group in table.groupby("stratum")
    }
    selected = []
    round_index = 0
    while len(selected) < min(config.portfolio_size, len(table)):
        added = False
        for name in sorted(groups, key=lambda value: _stable_key(value, config.seed)):
            group = groups[name]
            if round_index < len(group):
                selected.append(str(group.iloc[round_index]["facility_id"]))
                added = True
                if len(selected) == min(config.portfolio_size, len(table)):
                    break
        if not added:
            break
        round_index += 1
    rank = {facility_id: index + 1 for index, facility_id in enumerate(selected)}
    result = table.loc[table["facility_id"].isin(selected)].copy()
    result["portfolio_order"] = result["facility_id"].map(rank)
    result["selection_uses_validation_outcomes"] = 0
    return result.sort_values("portfolio_order").reset_index(drop=True)

