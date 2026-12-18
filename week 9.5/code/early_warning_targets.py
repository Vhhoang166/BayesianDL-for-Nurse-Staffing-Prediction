"""Event labels and prevalence summaries for the Week 9.5 risk formulation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_event_labels(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    result = frame.copy()
    result["threshold_minutes_per_resident_day"] = float(threshold)
    result["actual_below_threshold"] = np.where(
        result["actual_staffing"].notna(),
        (result["actual_staffing"] < threshold).astype(int),
        np.nan,
    )
    return result


def prevalence_summary(
    values: pd.DataFrame,
    threshold: float,
    period: str,
    scope: str,
) -> dict:
    valid = values.loc[values["actual_staffing"].notna()].copy()
    valid["event"] = valid["actual_staffing"] < threshold
    facility_any = valid.groupby("facility_id")["event"].any()
    facility_rates = valid.groupby("facility_id")["event"].mean()
    return {
        "period": period,
        "scope": scope,
        "threshold_minutes_per_resident_day": float(threshold),
        "facilities": int(valid["facility_id"].nunique()),
        "observed_facility_days": int(len(valid)),
        "below_threshold_facility_days": int(valid["event"].sum()),
        "event_prevalence": float(valid["event"].mean()),
        "facilities_with_any_event": int(facility_any.sum()),
        "facility_any_event_fraction": float(facility_any.mean()),
        "median_facility_event_rate": float(facility_rates.median()),
    }


def origin_event_targets(rows: pd.DataFrame) -> pd.DataFrame:
    """Collapse horizon rows into the requested any-event-in-next-seven-days label."""
    keys = ["period", "facility_id", "forecast_origin"]
    base = rows.loc[rows["method"] == rows["method"].iloc[0]].copy()
    grouped = (
        base.groupby(keys, as_index=False)
        .agg(
            any_below_threshold_next_7_days=("actual_below_threshold", "max"),
            observed_horizons=("actual_below_threshold", "count"),
        )
    )
    return grouped
