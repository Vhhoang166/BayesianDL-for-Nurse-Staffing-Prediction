#!/usr/bin/env python3
"""Compare 64-facility and all-673-facility Q4 calibration cohorts.

This is a prespecified sensitivity analysis.  It does not replace the primary
64-facility development rule or select a rule based on 2025 performance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
WEEK9_DIR = ROOT / 'week 9' / 'code'
OUT_DIR = ROOT / 'week 9.5' / 'visualizations'
DATASET_DIR = ROOT / "dataset"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(WEEK9_DIR))

from early_warning_targets import add_event_labels
from interval_postprocess import finite_sample_quantile, interval_score
from probabilistic_baselines import fit_bayesian_ridge_distribution, fit_logistic_event_classifier
from risk_calibration import fit_platt_calibrator, select_youden_cutoff
from risk_metrics import alert_metrics, probabilistic_metrics
from run_week9_5_early_warning import (
    MAX_HORIZON,
    Q4_DATES,
    SEED,
    THRESHOLD_FILE,
    add_actual_labels,
    classifier_training_design,
    onset_evaluation_design,
    onset_training_design,
    q4_series,
    regression_rows,
    training_arrays,
)
from thresholds import primary_threshold

from forecasting.config import ValidationConfig
from forecasting.data import align_facilities, build_development_cohort, load_pbj_2024


def main() -> None:
    threshold = primary_threshold(THRESHOLD_FILE, "CNA minutes per resident-day").threshold_minutes_per_resident_day
    config = ValidationConfig(portfolio_size=64)
    data_2024 = load_pbj_2024(DATASET_DIR)
    cohort = build_development_cohort(data_2024, config)
    facilities = align_facilities(data_2024, cohort, config)
    facility_ids = sorted(facilities)
    q4_all = q4_series(facilities, facility_ids)
    _, pooled_x, pooled_y, _ = training_arrays(facilities)
    all_bayesian = fit_bayesian_ridge_distribution(pooled_x, pooled_y)

    rows = []
    for number, facility_id in enumerate(facility_ids, start=1):
        rows.extend(
            regression_rows(
                all_bayesian,
                q4_all[facility_id],
                Q4_DATES,
                "Q4 2024 all-673 calibration sensitivity",
                "All-facility Bayesian Ridge",
                threshold,
            )
        )
        if number % 100 == 0 or number == len(facility_ids):
            print(f"All-673 Q4 Bayesian Ridge rows: {number}/{len(facility_ids)}", flush=True)
    q4_daily = add_actual_labels(pd.DataFrame(rows))
    complete = (
        q4_daily.groupby(["facility_id", "forecast_origin"])["actual_below_threshold"].count().eq(7)
    )
    complete = complete.loc[complete].reset_index()[["facility_id", "forecast_origin"]]
    q4_daily = q4_daily.merge(complete, on=["facility_id", "forecast_origin"], how="inner")
    q4_daily.to_csv(OUT_DIR / "q4_all_facility_calibration_rows.csv.gz", index=False, compression="gzip")

    daily_2025 = pd.read_csv(OUT_DIR / "daily_risk_predictions.csv.gz")
    daily_2025 = daily_2025.loc[
        (daily_2025["period"] == "Apr-May 2025 frozen retrospective")
        & (daily_2025["method"] == "All-facility Bayesian Ridge")
    ].copy()
    primary_metrics = pd.read_csv(OUT_DIR / "probabilistic_model_metrics.csv")
    primary_overall = primary_metrics.loc[
        (primary_metrics["period"] == "Apr-May 2025 frozen retrospective")
        & (primary_metrics["method"] == "All-facility Bayesian Ridge")
        & (primary_metrics["probability_version"] == "q4_platt_calibrated")
        & (primary_metrics["horizon_group"] == "overall_h1_h7")
    ].iloc[0]

    calibrated_parts = []
    cutoff_rows = []
    for horizon in range(1, 8):
        q4_h = q4_daily.loc[q4_daily["horizon"] == horizon]
        calibrator = fit_platt_calibrator(
            q4_h["probability_below_threshold_raw"].to_numpy(), q4_h["actual_below_threshold"].to_numpy()
        )
        part = daily_2025.loc[daily_2025["horizon"] == horizon].copy()
        part["probability_all673_calibrated"] = calibrator.predict(
            part["probability_below_threshold_raw"].to_numpy()
        )
        calibrated_parts.append(part)
        q4_probability = calibrator.predict(q4_h["probability_below_threshold_raw"].to_numpy())
        cutoff, _ = select_youden_cutoff(q4_probability, q4_h["actual_below_threshold"].to_numpy())
        cutoff_rows.append((horizon, cutoff))
    calibrated = pd.concat(calibrated_parts, ignore_index=True)
    all_metrics, _ = probabilistic_metrics(
        calibrated["actual_below_threshold"].to_numpy(), calibrated["probability_all673_calibrated"].to_numpy()
    )
    probability_rows = [
        {
            "model": "All-facility Bayesian Ridge",
            "evaluation_period": "Apr-May 2025 frozen retrospective",
            "calibration_cohort": "64 stratified Q4 facilities (primary)",
            **{name: primary_overall[name] for name in ["observations", "events", "event_prevalence", "brier_score", "log_loss", "auroc", "auprc", "expected_calibration_error_10bin"]},
        },
        {
            "model": "All-facility Bayesian Ridge",
            "evaluation_period": "Apr-May 2025 frozen retrospective",
            "calibration_cohort": "all 673 eligible Q4 facilities (sensitivity)",
            **all_metrics,
        },
    ]
    pd.DataFrame(probability_rows).to_csv(OUT_DIR / "calibration_cohort_sensitivity_probability.csv", index=False)

    primary_interval = pd.read_csv(OUT_DIR / "predictive_interval_metrics.csv")
    primary_interval = primary_interval.loc[
        (primary_interval["period"] == "Apr-May 2025 frozen retrospective")
        & (primary_interval["method"] == "All-facility Bayesian Ridge")
        & (primary_interval["interval_version"] == "q4_standardized_residual_conformal")
        & primary_interval["horizon"].isin([1, 3, 7])
    ]
    interval_rows = []
    for row in primary_interval.itertuples(index=False):
        interval_rows.append(
            {
                "model": row.method,
                "calibration_cohort": "64 stratified Q4 facilities (primary)",
                "horizon": row.horizon,
                "interval_level": row.interval_level,
                "coverage": row.coverage,
                "mean_width": row.mean_width,
                "interval_score": row.interval_score,
            }
        )
    q4_daily["standardized_absolute_error"] = (
        (q4_daily["actual_staffing"] - q4_daily["predicted_mean"]).abs()
        / q4_daily["predicted_std"].clip(lower=1e-6)
    )
    for horizon in [1, 3, 7]:
        q4_h = q4_daily.loc[q4_daily["horizon"] == horizon]
        evaluation = daily_2025.loc[daily_2025["horizon"] == horizon]
        for level in [0.80, 0.90, 0.95]:
            factor = finite_sample_quantile(q4_h["standardized_absolute_error"].to_numpy(), level)
            lower = np.maximum(0.0, evaluation["predicted_mean"].to_numpy() - factor * evaluation["predicted_std"].to_numpy())
            upper = evaluation["predicted_mean"].to_numpy() + factor * evaluation["predicted_std"].to_numpy()
            actual = evaluation["actual_staffing"].to_numpy()
            interval_rows.append(
                {
                    "model": "All-facility Bayesian Ridge",
                    "calibration_cohort": "all 673 eligible Q4 facilities (sensitivity)",
                    "horizon": horizon,
                    "interval_level": level,
                    "coverage": float(np.mean((actual >= lower) & (actual <= upper))),
                    "mean_width": float(np.mean(upper - lower)),
                    "interval_score": interval_score(actual, lower, upper, 1.0 - level),
                }
            )
    pd.DataFrame(interval_rows).to_csv(OUT_DIR / "calibration_cohort_sensitivity_intervals.csv", index=False)

    primary_cutoffs = pd.read_csv(OUT_DIR / "q4_frozen_alert_cutoffs.csv")
    alert_rows = []
    for horizon in [1, 3, 7]:
        group = calibrated.loc[calibrated["horizon"] == horizon]
        for label, probability_column, cutoff in [
            (
                "64 stratified Q4 facilities (primary)",
                "probability_below_threshold_calibrated",
                float(primary_cutoffs.loc[(primary_cutoffs["method"] == "All-facility Bayesian Ridge") & (primary_cutoffs["horizon"] == horizon) & (primary_cutoffs["target"] == f"h{horizon}"), "alert_probability_cutoff"].iloc[0]),
            ),
            (
                "all 673 eligible Q4 facilities (sensitivity)",
                "probability_all673_calibrated",
                dict(cutoff_rows)[horizon],
            ),
        ]:
            alert_rows.append(
                {
                    "model": "All-facility Bayesian Ridge",
                    "calibration_cohort": label,
                    "horizon": horizon,
                    **alert_metrics(group["actual_below_threshold"].to_numpy(), group[probability_column].to_numpy(), cutoff),
                }
            )
    pd.DataFrame(alert_rows).to_csv(OUT_DIR / "calibration_cohort_sensitivity_alerts.csv", index=False)

    onset_x, onset_y = onset_training_design(facilities, threshold)
    direct_logistic = fit_logistic_event_classifier(onset_x, onset_y, SEED)
    q4_meta, q4_design = onset_evaluation_design(q4_all, facility_ids, Q4_DATES, "Q4 2024 all-673 calibration sensitivity", threshold)
    q4_meta["probability_raw"] = direct_logistic.predict_probability(q4_design)
    onset_2025 = pd.read_csv(OUT_DIR / "origin_early_warning_predictions.csv.gz")
    onset_2025 = onset_2025.loc[
        (onset_2025["period"] == "Apr-May 2025 frozen retrospective")
        & (onset_2025["method"] == "Direct 7-day logistic onset classifier")
    ].copy()
    onset_calibrator = fit_platt_calibrator(
        q4_meta["probability_raw"].to_numpy(), q4_meta["new_onset_within_7_days"].to_numpy()
    )
    onset_2025["probability_all673_calibrated"] = onset_calibrator.predict(onset_2025["probability_raw"].to_numpy())
    all_onset_metrics, _ = probabilistic_metrics(
        onset_2025["new_onset_within_7_days"].to_numpy(), onset_2025["probability_all673_calibrated"].to_numpy()
    )
    primary_onset_metrics, _ = probabilistic_metrics(
        onset_2025["new_onset_within_7_days"].to_numpy(), onset_2025["probability_calibrated"].to_numpy()
    )
    pd.DataFrame(
        [
            {"model": "Direct 7-day logistic onset classifier", "calibration_cohort": "64 stratified Q4 facilities (primary)", **primary_onset_metrics},
            {"model": "Direct 7-day logistic onset classifier", "calibration_cohort": "all 673 eligible Q4 facilities (sensitivity)", **all_onset_metrics},
        ]
    ).to_csv(OUT_DIR / "calibration_cohort_sensitivity_onset.csv", index=False)
    print("64-versus-673 Q4 calibration sensitivity complete.")


if __name__ == "__main__":
    main()
