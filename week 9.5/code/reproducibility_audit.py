#!/usr/bin/env python3
"""Recompute Week 9.5 chronology, completeness, and artifact-integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'week 9.5' / 'visualizations'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    daily = pd.read_csv(OUT_DIR / "daily_risk_predictions.csv.gz", parse_dates=["forecast_origin", "forecast_date"])
    calibrators = pd.read_csv(OUT_DIR / "q4_probability_calibrators.csv")
    cutoffs = pd.read_csv(OUT_DIR / "q4_frozen_alert_cutoffs.csv")
    primary = pd.read_csv(OUT_DIR / "origin_early_warning_predictions.csv.gz")
    alerts = pd.read_csv(OUT_DIR / "alert_metrics.csv")
    trajectory = pd.read_csv(OUT_DIR / "bnn_trajectory_predictions_raw.csv.gz")
    bnn_history = pd.read_csv(OUT_DIR / "bnn_training_history.csv")
    bnn_mc = pd.read_csv(OUT_DIR / "bnn_monte_carlo_convergence.csv")
    onset_inference = pd.read_csv(OUT_DIR / "primary_onset_facility_paired_inference.csv")
    q4_all_calibration = pd.read_csv(OUT_DIR / "q4_all_facility_calibration_rows.csv.gz")
    calibration_sensitivity = pd.read_csv(OUT_DIR / "calibration_cohort_sensitivity_probability.csv")
    config = json.loads((OUT_DIR / "run_config.json").read_text(encoding="utf-8"))
    paths = {
        "threshold_json": ROOT / 'week 9.5' / 'code' / "staffing_thresholds.json",
        "peer_composite_matrix": ROOT / 'week 9' / 'visualizations' / "rolling_origin_2024" / "similarity_matrices" / "cna_jul_sep_2024_composite.npy",
        "peer_facility_order": ROOT / 'week 9' / 'visualizations' / "rolling_origin_2024" / "similarity_matrices" / "facility_order.csv",
        "week9_statewide_target_cohort": ROOT / 'week 9' / 'visualizations' / "statewide_2025" / "target_cohort.csv",
        "week9_5_target_cohort": OUT_DIR / "target_cohort.csv",
    }
    hashes = config["design_artifact_sha256"]
    group = daily.groupby(["period", "facility_id", "method", "forecast_origin"])
    onset_alerts_2025 = alerts.loc[
        alerts["period"].eq("Apr-May 2025 frozen retrospective")
        & alerts["horizon_group"].eq("new_onset_next_7_days")
    ]
    checks = [
        ("q4_dates_precede_2025_dates", daily.loc[daily["period"].str.startswith("Q4"), "forecast_date"].max() < daily.loc[daily["period"].str.contains("2025"), "forecast_date"].min()),
        ("calibrator_rows_all_q4", calibrators["calibration_period"].eq("Q4 2024").all()),
        ("cutoff_rows_all_q4", cutoffs["selection_period"].eq("Q4 2024").all()),
        ("exactly_7_horizons_once_per_origin_method", group["horizon"].agg(lambda value: len(value) == 7 and value.nunique() == 7).all()),
        ("complete_7_future_labels", group["actual_below_threshold"].count().eq(7).all()),
        ("known_prior_state_for_every_origin", daily["current_below_threshold"].notna().all()),
        ("primary_onset_uses_safe_origins_only", primary["current_below_threshold"].eq(0).all()),
        ("primary_onset_has_7_observed_future_days", primary["observed_horizons"].eq(7).all()),
        ("all_onset_denominator_retained", onset_alerts_2025["event_onsets"].eq(2466).all()),
        ("full_warning_window_has_2003_onsets", onset_alerts_2025["full_warning_window_onsets"].eq(2003).all()),
        ("full_warning_window_excludes_246_left_boundary_onsets", onset_alerts_2025["left_boundary_censored_onsets"].eq(246).all()),
        ("full_warning_window_excludes_217_right_boundary_onsets", onset_alerts_2025["right_boundary_censored_onsets"].eq(217).all()),
        ("full_warning_window_partition_reconciles", (
            onset_alerts_2025["full_warning_window_onsets"]
            + onset_alerts_2025["left_boundary_censored_onsets"]
            + onset_alerts_2025["right_boundary_censored_onsets"]
        ).eq(onset_alerts_2025["event_onsets"]).all()),
        ("medication_aide_explicitly_excluded", "Hrs_MedAide excluded" in config["outcome_definition"]["primary"]),
        ("bnn_training_history_has_all_epochs", bnn_history["epoch"].tolist() == list(range(1, 25))),
        ("bnn_training_diagnostics_finite", bnn_history[["mean_gaussian_nll_without_constant", "kl_divergence", "negative_elbo_per_training_row"]].notna().all().all()),
        ("bnn_mc_convergence_tests_50_100_200_draws", bnn_mc["posterior_weight_draws"].tolist() == [50, 100, 200]),
        ("bnn_trajectory_uses_200_draws", trajectory["posterior_trajectories"].eq(200).all()),
        ("bnn_first_crossing_probabilities_sum_to_any_risk", (
            trajectory[[f"probability_first_crossing_h{h}" for h in range(1, 8)]].sum(axis=1)
            - trajectory["probability_new_onset_raw"]
        ).abs().max() < 1e-10),
        ("primary_onset_inference_has_prespecified_comparisons", len(onset_inference) >= 4),
        ("all673_calibration_sensitivity_has_673_q4_facilities", q4_all_calibration["facility_id"].nunique() == 673),
        ("calibration_sensitivity_keeps_primary_and_all673_rows", set(calibration_sensitivity["calibration_cohort"]) == {"64 stratified Q4 facilities (primary)", "all 673 eligible Q4 facilities (sensitivity)"}),
    ]
    checks.extend((f"hash_matches_{name}", sha256(path) == hashes[name]) for name, path in paths.items())
    result = pd.DataFrame([{"check": name, "passed": int(bool(passed))} for name, passed in checks])
    original = pd.read_csv(OUT_DIR / "validation_checks.csv")
    original = original.loc[~original["check"].isin(result["check"])]
    result = pd.concat([original, result], ignore_index=True)
    result.to_csv(OUT_DIR / "validation_checks.csv", index=False)
    if not result["passed"].eq(1).all():
        raise AssertionError(result.loc[result["passed"] != 1].to_dict("records"))
    print(f"Reproducibility audit passed: {len(result)} checks.")


if __name__ == "__main__":
    main()
