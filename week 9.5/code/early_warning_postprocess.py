#!/usr/bin/env python3
"""Build distinct persistent-risk and incident-onset seven-day targets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
OUT_DIR = ROOT / 'week 9.5' / 'visualizations'
sys.path.insert(0, str(SCRIPT_DIR))

from risk_calibration import fit_platt_calibrator, select_youden_cutoff
from risk_metrics import alert_metrics, probabilistic_metrics


def horizon_union_scores(daily: pd.DataFrame) -> pd.DataFrame:
    keys = ["period", "facility_id", "method", "forecast_origin"]
    rows = []
    for values, group in daily.groupby(keys, sort=False):
        group = group.sort_values("horizon")
        if len(group) != 7 or group["actual_below_threshold"].notna().sum() != 7:
            continue
        probabilities = np.clip(group["probability_below_threshold_raw"].to_numpy(float), 1e-6, 1 - 1e-6)
        rows.append(
            {
                **dict(zip(keys, values)),
                "current_staffing": float(group["current_staffing"].iloc[0]),
                "current_below_threshold": int(group["current_below_threshold"].iloc[0]),
                "persistent_or_future_deficiency_within_7d": int(group["actual_below_threshold"].max()),
                "observed_horizons": 7,
                "probability_raw": float(1.0 - np.prod(1.0 - probabilities)),
                "probability_construction": "1-product(1-horizon risk); conditional-independence approximation",
            }
        )
    return pd.DataFrame(rows)


def calibrate_and_select(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    parts, calibrator_rows, cutoff_rows = [], [], []
    for method, method_rows in frame.groupby("method", sort=False):
        q4 = method_rows.loc[method_rows["period"] == "Q4 2024 development"].dropna(subset=[target])
        calibrator = fit_platt_calibrator(q4["probability_raw"].to_numpy(), q4[target].to_numpy())
        method_rows = method_rows.copy()
        method_rows["probability_calibrated"] = calibrator.predict(method_rows["probability_raw"].to_numpy())
        q4_calibrated = method_rows.loc[method_rows["period"] == "Q4 2024 development"].dropna(subset=[target])
        cutoff, youden = select_youden_cutoff(
            q4_calibrated["probability_calibrated"].to_numpy(), q4_calibrated[target].to_numpy()
        )
        method_rows["alert_probability_cutoff"] = cutoff
        method_rows["alert"] = (method_rows["probability_calibrated"] >= cutoff).astype(int)
        calibrator_rows.append(
            {
                "method": method,
                "horizon": 0,
                "target": target,
                "calibration_period": "Q4 2024",
                "calibration_rows": len(q4),
                "platt_coefficient": calibrator.coefficient,
                "platt_intercept": calibrator.intercept,
                "identity_fallback": int(calibrator.identity),
            }
        )
        cutoff_rows.append(
            {
                "method": method,
                "horizon": 0,
                "target": target,
                "selection_period": "Q4 2024",
                "criterion": "maximum Youden J",
                "alert_probability_cutoff": cutoff,
                "q4_youden_j": youden,
                "must_not_change_from_2025_results": 1,
            }
        )
        parts.append(method_rows)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(calibrator_rows), pd.DataFrame(cutoff_rows)


def probability_metrics(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    for (period, method), group in frame.groupby(["period", "method"], sort=False):
        for version, column in [("raw_model_probability", "probability_raw"), ("q4_platt_calibrated", "probability_calibrated")]:
            metrics, _ = probabilistic_metrics(group[target].to_numpy(), group[column].to_numpy())
            rows.append({"period": period, "method": method, "probability_version": version, "target": target, **metrics})
    return pd.DataFrame(rows)


def true_onsets(daily: pd.DataFrame) -> pd.DataFrame:
    base_method = daily["method"].iloc[0]
    base = daily.loc[daily["method"] == base_method].copy()
    actual = base[["period", "facility_id", "forecast_date", "actual_below_threshold"]].drop_duplicates()
    prior = (
        base.sort_values("forecast_origin")
        .groupby(["period", "facility_id"], as_index=False)
        .first()[["period", "facility_id", "current_below_threshold"]]
    )
    rows = []
    for (period, facility_id), group in actual.groupby(["period", "facility_id"], sort=False):
        group = group.sort_values("forecast_date")
        known_prior = int(prior.loc[(prior["period"] == period) & (prior["facility_id"] == facility_id), "current_below_threshold"].iloc[0])
        dates = group["forecast_date"].to_numpy(dtype="datetime64[ns]")
        states = group["actual_below_threshold"].to_numpy(int)
        previous = np.r_[known_prior, states[:-1]]
        boundary_date = pd.Timestamp(dates[0]) - pd.Timedelta(days=1)
        for index in np.flatnonzero((states == 1) & (previous == 0)):
            deficient_dates = [pd.Timestamp(dates[position]) for position in range(index) if states[position] == 1]
            if known_prior == 1:
                deficient_dates.append(boundary_date)
            rows.append(
                {
                    "period": period,
                    "facility_id": facility_id,
                    "event_date": pd.Timestamp(dates[index]),
                    "previous_deficient_date": max(deficient_dates) if deficient_dates else pd.NaT,
                }
            )
    return pd.DataFrame(rows)


def onset_lead_metrics(origins: pd.DataFrame, onsets: pd.DataFrame) -> pd.DataFrame:
    def episode_leads(group: pd.DataFrame, events: pd.DataFrame) -> list[int]:
        leads = []
        for event in events.itertuples(index=False):
            clean_start = event.event_date - pd.Timedelta(days=7)
            if pd.notna(event.previous_deficient_date):
                clean_start = max(clean_start, event.previous_deficient_date + pd.Timedelta(days=1))
            candidates = group.loc[
                group["facility_id"].eq(event.facility_id)
                & group["forecast_origin"].between(
                    clean_start, event.event_date - pd.Timedelta(days=1)
                )
                & group["alert"].eq(1)
            ]
            if len(candidates):
                leads.append(int((event.event_date - candidates["forecast_origin"].min()).days))
        return leads

    rows = []
    for (period, method), group in origins.groupby(["period", "method"], sort=False):
        period_onsets = onsets.loc[onsets["period"] == period]
        origin_start = group["forecast_origin"].min()
        origin_end = group["forecast_origin"].max()
        left_censored = period_onsets["event_date"] - pd.Timedelta(days=7) < origin_start
        right_censored = period_onsets["event_date"] - pd.Timedelta(days=1) > origin_end
        full_window_onsets = period_onsets.loc[~left_censored & ~right_censored]
        leads = episode_leads(group, period_onsets)
        full_window_leads = episode_leads(group, full_window_onsets)
        rows.append(
            {
                "period": period,
                "method": method,
                "event_onsets": int(len(period_onsets)),
                "episode_specific_onsets_alerted": int(len(leads)),
                "episode_specific_onset_detection_fraction": len(leads) / max(len(period_onsets), 1),
                "episode_specific_mean_lead_time_days": float(np.mean(leads)) if leads else np.nan,
                "episode_specific_median_lead_time_days": float(np.median(leads)) if leads else np.nan,
                "left_boundary_censored_onsets": int(left_censored.sum()),
                "right_boundary_censored_onsets": int(right_censored.sum()),
                "full_warning_window_onsets": int(len(full_window_onsets)),
                "full_warning_window_episode_specific_onsets_alerted": int(len(full_window_leads)),
                "full_warning_window_episode_specific_onset_detection_fraction": (
                    len(full_window_leads) / max(len(full_window_onsets), 1)
                ),
                "full_warning_window_episode_specific_mean_lead_time_days": (
                    float(np.mean(full_window_leads)) if full_window_leads else np.nan
                ),
                "full_warning_window_episode_specific_median_lead_time_days": (
                    float(np.median(full_window_leads)) if full_window_leads else np.nan
                ),
                "lead_attribution_rule": "alerts after the most recent prior deficient day and within 7 days before onset",
                "full_warning_window_definition": (
                    "event_date minus 7 through event_date minus 1 lies within the evaluated origin range"
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    daily = pd.read_csv(OUT_DIR / "daily_risk_predictions.csv.gz", parse_dates=["forecast_origin", "forecast_date"])
    union = horizon_union_scores(daily)

    persistent, persistent_calibrators, persistent_cutoffs = calibrate_and_select(
        union, "persistent_or_future_deficiency_within_7d"
    )
    persistent_metrics = probability_metrics(persistent, "persistent_or_future_deficiency_within_7d")

    primary_union = union.loc[union["current_below_threshold"] == 0].copy()
    primary_union["new_onset_within_7_days"] = primary_union["persistent_or_future_deficiency_within_7d"]
    direct = pd.read_csv(OUT_DIR / "direct_onset_predictions_raw.csv.gz", parse_dates=["forecast_origin"])
    direct = direct.rename(columns={"probability_new_onset_raw": "probability_raw"})
    direct["probability_construction"] = "direct seven-day origin classifier"
    trajectory = pd.read_csv(OUT_DIR / "bnn_trajectory_predictions_raw.csv.gz", parse_dates=["forecast_origin"])
    trajectory = trajectory.rename(columns={"probability_new_onset_raw": "probability_raw"})
    trajectory["probability_construction"] = (
        "200 recursive posterior trajectories with weight and future-lag uncertainty propagation"
    )
    keep = [
        "period", "facility_id", "method", "forecast_origin", "current_staffing",
        "current_below_threshold", "new_onset_within_7_days", "observed_horizons",
        "probability_raw", "probability_construction",
    ]
    primary = pd.concat([primary_union[keep], direct[keep], trajectory[keep]], ignore_index=True)
    primary, onset_calibrators, onset_cutoffs = calibrate_and_select(primary, "new_onset_within_7_days")
    onset_metrics = probability_metrics(primary, "new_onset_within_7_days")

    alert_rows = []
    for (period, method), group in primary.groupby(["period", "method"], sort=False):
        alert_rows.append(
            {
                "period": period,
                "method": method,
                "horizon_group": "new_onset_next_7_days",
                "cutoff_source": "Q4 2024 maximum Youden J",
                **alert_metrics(
                    group["new_onset_within_7_days"].to_numpy(),
                    group["probability_calibrated"].to_numpy(),
                    float(group["alert_probability_cutoff"].iloc[0]),
                ),
            }
        )
    onsets = true_onsets(daily)
    lead = onset_lead_metrics(primary, onsets)
    onset_alerts = pd.DataFrame(alert_rows).merge(lead, on=["period", "method"], how="left")

    daily_alerts = pd.read_csv(OUT_DIR / "alert_metrics.csv")
    daily_alerts = daily_alerts.loc[~daily_alerts["horizon_group"].isin(["any_next_7_days", "new_onset_next_7_days"])]
    pd.concat([daily_alerts, onset_alerts], ignore_index=True).to_csv(OUT_DIR / "alert_metrics.csv", index=False)

    calibrators = pd.read_csv(OUT_DIR / "q4_probability_calibrators.csv")
    calibrators = calibrators.loc[calibrators["horizon"].ne(0)].copy()
    calibrators["target"] = calibrators["horizon"].map(lambda value: f"h{int(value)}")
    cutoffs = pd.read_csv(OUT_DIR / "q4_frozen_alert_cutoffs.csv")
    cutoffs = cutoffs.loc[cutoffs["horizon"].ne(0)].copy()
    cutoffs["target"] = cutoffs["horizon"].map(lambda value: f"h{int(value)}")
    pd.concat([calibrators, persistent_calibrators, onset_calibrators], ignore_index=True).to_csv(
        OUT_DIR / "q4_probability_calibrators.csv", index=False
    )
    pd.concat([cutoffs, persistent_cutoffs, onset_cutoffs], ignore_index=True).to_csv(
        OUT_DIR / "q4_frozen_alert_cutoffs.csv", index=False
    )

    primary.to_csv(OUT_DIR / "origin_early_warning_predictions.csv.gz", index=False, compression="gzip")
    onset_metrics.to_csv(OUT_DIR / "origin_early_warning_metrics.csv", index=False)
    persistent.to_csv(OUT_DIR / "persistent_risk_predictions.csv.gz", index=False, compression="gzip")
    persistent_metrics.to_csv(OUT_DIR / "persistent_risk_metrics.csv", index=False)
    onsets.to_csv(OUT_DIR / "true_event_onsets.csv", index=False)
    print("Primary safe-origin onset and secondary persistent-risk analyses complete.")


if __name__ == "__main__":
    main()
