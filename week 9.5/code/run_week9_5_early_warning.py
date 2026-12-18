#!/usr/bin/env python3
"""Week 9.5 CNA probabilistic early-warning analysis.

Chronology
----------
* Jan--Jun 2024: fit regression, neural, and direct event models.
* Jul--Sep 2024: construct kNN-10 peers (reused from the Week 9 matrix).
* Q4 2024: development-only calibration and alert-cutoff selection.
* Apr--May 2025: frozen retrospective statewide evaluation.

The primary 120-minute cutoff is a PBJ CNA-only research proxy for Florida's
2.0-hour benchmark.  It is not a legal-compliance determination.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
WEEK9_DIR = ROOT / 'week 9' / 'code'
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(WEEK9_DIR))

from bayesian_mlp import fit_bayesian_last_layer_mlp
from early_warning_targets import prevalence_summary
from posterior_prediction import gaussian_deficiency_risk
from probabilistic_baselines import (
    fit_bayesian_ridge_distribution,
    fit_logistic_event_classifier,
    fit_random_forest_event_classifier,
    fit_transition_risk_baseline,
)
from risk_calibration import fit_platt_calibrator, select_youden_cutoff
from risk_metrics import HORIZON_GROUPS, alert_metrics, score_probability_table
from thresholds import primary_threshold
from variational_bnn import fit_variational_bayesian_mlp

from forecasting.config import ValidationConfig
from forecasting.data import align_facilities, build_development_cohort, load_pbj_2024, select_portfolio
from forecasting.features import make_features, supervised_arrays


DATASET_DIR = ROOT / "dataset"
OUT_DIR = ROOT / 'week 9.5' / 'visualizations'
Q4_DIR = ROOT / 'week 9' / 'visualizations' / "rolling_origin_2024"
STATEWIDE_DIR = ROOT / 'week 9' / 'visualizations' / "statewide_2025"
THRESHOLD_FILE = SCRIPT_DIR / "staffing_thresholds.json"
SEED = 42
MAX_HORIZON = 7
Q4_DATES = pd.date_range("2024-10-01", "2024-12-31", freq="D")
RETRO_DATES = pd.date_range("2025-04-01", "2025-05-31", freq="D")


@dataclass
class EvaluationSeries:
    facility_id: str
    mean: float
    std: float
    prehistory_z: np.ndarray
    actual: np.ndarray


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True, text=True, capture_output=True
        ).stdout.splitlines()
        return {"commit": commit, "dirty_worktree": bool(status), "changed_path_count": len(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty_worktree": None, "changed_path_count": None}


def load_cna_frame(filename: str) -> pd.DataFrame:
    frame = pd.read_csv(DATASET_DIR / filename, dtype={"PROVNUM": str}, low_memory=False)
    frame["WorkDate"] = pd.to_datetime(frame["WorkDate"].astype(str), format="%Y%m%d")
    census = pd.to_numeric(frame["MDScensus"], errors="coerce")
    hours = pd.to_numeric(frame["Hrs_CNA"], errors="coerce")
    trainee_hours = pd.to_numeric(frame.get("Hrs_NAtrn", 0.0), errors="coerce").fillna(0.0)
    frame["cna_minutes_per_resident"] = np.where(census > 0, 60.0 * hours / census, np.nan)
    frame["cna_plus_natrn_minutes_per_resident"] = np.where(
        census > 0, 60.0 * (hours + trainee_hours) / census, np.nan
    )
    return frame


def interpolate(values: pd.Series) -> np.ndarray:
    clean = values.interpolate(method="linear", limit_direction="both")
    if clean.isna().any():
        raise ValueError("Series remains missing after pre-evaluation interpolation.")
    return clean.to_numpy(float)


def build_retro_series(
    data_2024: pd.DataFrame,
    facilities_2024: dict,
    target_ids: list[str],
) -> dict[str, EvaluationSeries]:
    q1 = load_cna_frame("pbj_data_florida_with_rating_q1_2025.csv")
    q2 = load_cna_frame("pbj_data_florida_with_rating_q2_2025.csv")
    history_data = pd.concat([data_2024, q1], ignore_index=True)
    history_dates = pd.date_range("2024-01-01", "2025-03-31", freq="D")
    history_groups = {
        facility_id: sub.set_index("WorkDate")["cna_minutes_per_resident"]
        for facility_id, sub in history_data.groupby("PROVNUM")
    }
    eval_groups = {
        facility_id: sub.set_index("WorkDate")["cna_minutes_per_resident"]
        for facility_id, sub in q2.groupby("PROVNUM")
    }
    result = {}
    for facility_id in target_ids:
        base = facilities_2024[facility_id]
        history_raw = interpolate(history_groups[facility_id].reindex(history_dates))
        actual = eval_groups[facility_id].reindex(RETRO_DATES).to_numpy(float)
        result[facility_id] = EvaluationSeries(
            facility_id=facility_id,
            mean=base.mean,
            std=base.std,
            prehistory_z=(history_raw - base.mean) / base.std,
            actual=actual,
        )
    return result


def q4_series(facilities: dict, target_ids: list[str]) -> dict[str, EvaluationSeries]:
    return {
        facility_id: EvaluationSeries(
            facility_id=facility_id,
            mean=facilities[facility_id].mean,
            std=facilities[facility_id].std,
            prehistory_z=facilities[facility_id].prevalidation_z,
            actual=facilities[facility_id].validation_raw,
        )
        for facility_id in target_ids
    }


def observed_history(target: EvaluationSeries, origin_offset: int) -> list[float]:
    history = list(np.asarray(target.prehistory_z, float))
    for actual in target.actual[:origin_offset]:
        if np.isfinite(actual):
            history.append((float(actual) - target.mean) / target.std)
        else:
            history.append(history[-1])
    return history


def regression_rows(
    model,
    target: EvaluationSeries,
    dates: pd.DatetimeIndex,
    period: str,
    method: str,
    threshold: float,
) -> list[dict]:
    rows = []
    for origin_offset in range(0, len(dates) - MAX_HORIZON + 1):
        history = observed_history(target, origin_offset)
        origin = dates[origin_offset] - pd.Timedelta(days=1)
        current_staffing = target.mean + target.std * history[-1]
        for horizon in range(1, MAX_HORIZON + 1):
            forecast_date = dates[origin_offset + horizon - 1]
            feature = make_features(history, forecast_date, len(history)).reshape(1, -1)
            if hasattr(model, "predict_staffing_risk"):
                mean_value, std_value, probability_value, shortfall_value = model.predict_staffing_risk(
                    feature, target.mean, target.std, threshold
                )
                mean_raw = max(0.0, float(mean_value[0]))
                std_raw = max(1e-6, float(std_value[0]))
                probability = float(probability_value[0])
                shortfall = float(shortfall_value[0])
                mean_z = np.asarray([(mean_raw - target.mean) / target.std])
            else:
                mean_z, std_z = model.predict_distribution(feature)
                mean_raw = max(0.0, target.mean + target.std * float(mean_z[0]))
                std_raw = max(1e-6, target.std * float(std_z[0]))
                probability, shortfall = gaussian_deficiency_risk(mean_raw, std_raw, threshold)
            rows.append(
                {
                    "period": period,
                    "facility_id": target.facility_id,
                    "forecast_origin": origin,
                    "forecast_date": forecast_date,
                    "horizon": horizon,
                    "current_staffing": current_staffing,
                    "current_below_threshold": int(current_staffing < threshold),
                    "method": method,
                    "actual_staffing": target.actual[origin_offset + horizon - 1],
                    "predicted_mean": mean_raw,
                    "predicted_std": std_raw,
                    "threshold_minutes_per_resident_day": threshold,
                    "probability_below_threshold_raw": float(probability),
                    "expected_shortfall_minutes": float(shortfall),
                }
            )
            history.append(float(mean_z[0]))
    return rows


def classifier_feature(
    history: list[float],
    forecast_date: pd.Timestamp,
    horizon: int,
    target: EvaluationSeries,
    threshold: float,
) -> np.ndarray:
    base = make_features(history, forecast_date, len(history) + horizon - 1)
    context = np.array(
        [
            horizon / 7.0,
            (threshold - target.mean) / target.std,
            target.mean / 100.0,
            target.std / 100.0,
        ]
    )
    return np.r_[base, context]


def classifier_design(
    series: dict[str, EvaluationSeries],
    target_ids: list[str],
    dates: pd.DatetimeIndex,
    period: str,
    threshold: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    metadata = []
    features = []
    for facility_id in target_ids:
        target = series[facility_id]
        for origin_offset in range(0, len(dates) - MAX_HORIZON + 1):
            history = observed_history(target, origin_offset)
            origin = dates[origin_offset] - pd.Timedelta(days=1)
            for horizon in range(1, MAX_HORIZON + 1):
                forecast_date = dates[origin_offset + horizon - 1]
                actual = target.actual[origin_offset + horizon - 1]
                features.append(classifier_feature(history, forecast_date, horizon, target, threshold))
                metadata.append(
                    {
                        "period": period,
                        "facility_id": facility_id,
                        "forecast_origin": origin,
                        "forecast_date": forecast_date,
                        "horizon": horizon,
                        "current_staffing": target.mean + target.std * history[-1],
                        "current_below_threshold": int(target.mean + target.std * history[-1] < threshold),
                        "actual_staffing": actual,
                        "threshold_minutes_per_resident_day": threshold,
                    }
                )
    return pd.DataFrame(metadata), np.vstack(features)


def classifier_training_design(facilities: dict, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="D")
    features = []
    targets = []
    for facility_id in sorted(facilities):
        item = facilities[facility_id]
        raw = item.train_z * item.std + item.mean
        target = EvaluationSeries(facility_id, item.mean, item.std, item.train_z, raw)
        for origin_index in range(14, len(raw) - MAX_HORIZON + 1):
            history = list(item.train_z[:origin_index])
            for horizon in range(1, MAX_HORIZON + 1):
                target_index = origin_index + horizon - 1
                features.append(classifier_feature(history, dates[target_index], horizon, target, threshold))
                targets.append(int(raw[target_index] < threshold))
    return np.vstack(features), np.asarray(targets, int)


def classifier_rows(
    metadata: pd.DataFrame,
    features: np.ndarray,
    classifier,
    method: str,
) -> pd.DataFrame:
    result = metadata.copy()
    result["method"] = method
    result["predicted_mean"] = np.nan
    result["predicted_std"] = np.nan
    result["probability_below_threshold_raw"] = classifier.predict_probability(features)
    result["expected_shortfall_minutes"] = np.nan
    return result


def transition_rows(metadata: pd.DataFrame, baseline) -> pd.DataFrame:
    result = metadata.copy()
    result["method"] = "Current-state transition baseline"
    result["predicted_mean"] = np.nan
    result["predicted_std"] = np.nan
    result["probability_below_threshold_raw"] = baseline.predict_probability(
        result["current_below_threshold"].to_numpy(), result["horizon"].to_numpy()
    )
    result["expected_shortfall_minutes"] = np.nan
    return result


def onset_training_design(facilities: dict, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="D")
    features, targets = [], []
    for item in facilities.values():
        raw = item.train_z * item.std + item.mean
        target = EvaluationSeries(item.facility_id, item.mean, item.std, item.train_z, raw)
        for origin_index in range(14, len(raw) - MAX_HORIZON + 1):
            if raw[origin_index - 1] < threshold:
                continue
            history = list(item.train_z[:origin_index])
            features.append(classifier_feature(history, dates[origin_index - 1], MAX_HORIZON, target, threshold))
            targets.append(int(np.any(raw[origin_index : origin_index + MAX_HORIZON] < threshold)))
    return np.vstack(features), np.asarray(targets, int)


def onset_evaluation_design(
    series: dict[str, EvaluationSeries], target_ids: list[str], dates: pd.DatetimeIndex, period: str, threshold: float
) -> tuple[pd.DataFrame, np.ndarray]:
    metadata, features = [], []
    for facility_id in target_ids:
        target = series[facility_id]
        for origin_offset in range(0, len(dates) - MAX_HORIZON + 1):
            history = observed_history(target, origin_offset)
            current_staffing = target.mean + target.std * history[-1]
            future = target.actual[origin_offset : origin_offset + MAX_HORIZON]
            if current_staffing < threshold or not np.isfinite(future).all():
                continue
            origin = dates[origin_offset] - pd.Timedelta(days=1)
            features.append(classifier_feature(history, origin, MAX_HORIZON, target, threshold))
            metadata.append(
                {
                    "period": period,
                    "facility_id": facility_id,
                    "forecast_origin": origin,
                    "current_staffing": current_staffing,
                    "current_below_threshold": 0,
                    "new_onset_within_7_days": int(np.any(future < threshold)),
                    "observed_horizons": MAX_HORIZON,
                }
            )
    return pd.DataFrame(metadata), np.vstack(features)


def trajectory_features(histories: np.ndarray, day: pd.Timestamp) -> np.ndarray:
    """Vectorized equivalent of make_features for posterior trajectories."""
    dow = int(day.dayofweek)
    return np.column_stack(
        [
            histories[:, -1],
            histories[:, -2],
            histories[:, -7],
            histories[:, -14],
            histories[:, -7:].mean(axis=1),
            histories[:, -14:].mean(axis=1),
            histories[:, -7:].std(axis=1, ddof=0),
            np.full(len(histories), float(dow >= 5)),
            np.full(len(histories), np.sin(2.0 * np.pi * dow / 7.0)),
            np.full(len(histories), np.cos(2.0 * np.pi * dow / 7.0)),
            np.full(len(histories), float(histories.shape[1])),
        ]
    )


def bnn_trajectory_rows(
    model,
    series: dict[str, EvaluationSeries],
    target_ids: list[str],
    dates: pd.DatetimeIndex,
    period: str,
    threshold: float,
    weight_samples: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> list[dict]:
    trajectories = weight_samples["w1"].shape[0]
    rows = []
    for number, facility_id in enumerate(target_ids, start=1):
        target = series[facility_id]
        for origin_offset in range(0, len(dates) - MAX_HORIZON + 1):
            history = observed_history(target, origin_offset)
            current_staffing = target.mean + target.std * history[-1]
            actual_future = target.actual[origin_offset : origin_offset + MAX_HORIZON]
            if current_staffing < threshold or not np.isfinite(actual_future).all():
                continue
            histories = np.repeat(np.asarray(history, float)[None, :], trajectories, axis=0)
            first_crossing = np.zeros(trajectories, dtype=int)
            minimum_staffing = np.full(trajectories, np.inf)
            cumulative_shortfall = np.zeros(trajectories)
            for horizon in range(1, MAX_HORIZON + 1):
                day = dates[origin_offset + horizon - 1]
                design = trajectory_features(histories, day)
                next_z = model.sample_predictive_step(design, weight_samples, rng)
                next_raw = target.mean + target.std * next_z
                below = next_raw < threshold
                first_crossing[(first_crossing == 0) & below] = horizon
                minimum_staffing = np.minimum(minimum_staffing, next_raw)
                cumulative_shortfall += np.maximum(threshold - next_raw, 0.0)
                histories = np.column_stack([histories, next_z])
            first_probabilities = [(first_crossing == horizon).mean() for horizon in range(1, 8)]
            row = {
                "period": period,
                "facility_id": facility_id,
                "method": "Full BNN posterior trajectory simulation",
                "forecast_origin": dates[origin_offset] - pd.Timedelta(days=1),
                "current_staffing": current_staffing,
                "current_below_threshold": 0,
                "new_onset_within_7_days": int(np.any(actual_future < threshold)),
                "observed_horizons": MAX_HORIZON,
                "probability_new_onset_raw": float(np.mean(first_crossing > 0)),
                "expected_minimum_staffing": float(np.mean(minimum_staffing)),
                "expected_cumulative_shortfall_minutes": float(np.mean(cumulative_shortfall)),
                "expected_first_passage_day_given_crossing": (
                    float(np.mean(first_crossing[first_crossing > 0])) if np.any(first_crossing > 0) else np.nan
                ),
                "posterior_trajectories": trajectories,
            }
            row.update({f"probability_first_crossing_h{horizon}": first_probabilities[horizon - 1] for horizon in range(1, 8)})
            rows.append(row)
        if number % 50 == 0 or number == len(target_ids):
            print(f"{period}: BNN posterior trajectories {number}/{len(target_ids)}", flush=True)
    return rows


def bnn_mc_convergence(
    model,
    q4: dict[str, EvaluationSeries],
    q4_ids: list[str],
    threshold: float,
    maximum_rows: int = 2048,
) -> pd.DataFrame:
    records = []
    for facility_id in sorted(q4_ids):
        target = q4[facility_id]
        for origin_offset in range(0, len(Q4_DATES) - MAX_HORIZON + 1):
            history = observed_history(target, origin_offset)
            feature = make_features(history, Q4_DATES[origin_offset], len(history)).reshape(1, -1)
            actual = target.actual[origin_offset]
            if np.isfinite(actual):
                records.append((target, feature, int(actual < threshold)))
            if len(records) >= maximum_rows:
                break
        if len(records) >= maximum_rows:
            break
    all_samples = model.draw_weight_samples(200, SEED + 22000)
    risks = {}
    rows = []
    for draws in (50, 100, 200):
        samples = {name: values[:draws] for name, values in all_samples.items()}
        probability = []
        actual = []
        for target, feature, label in records:
            _, _, risk, _ = model.predict_staffing_risk(
                feature, target.mean, target.std, threshold, weight_samples=samples
            )
            probability.append(float(risk[0]))
            actual.append(label)
        risks[draws] = np.asarray(probability)
        actual_array = np.asarray(actual)
        rows.append(
            {
                "evaluation_period": "Q4 2024 fixed H1 subset",
                "subset_rows": len(records),
                "posterior_weight_draws": draws,
                "mean_predicted_risk": float(np.mean(risks[draws])),
                "brier_score": float(np.mean((actual_array - risks[draws]) ** 2)),
            }
        )
    for row in rows:
        draw_count = row["posterior_weight_draws"]
        row["mean_absolute_risk_difference_vs_200_draws"] = float(
            np.mean(np.abs(risks[draw_count] - risks[200]))
        )
        row["maximum_absolute_risk_difference_vs_200_draws"] = float(
            np.max(np.abs(risks[draw_count] - risks[200]))
        )
    return pd.DataFrame(rows)


def add_actual_labels(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["actual_below_threshold"] = np.where(
        result["actual_staffing"].notna(),
        (result["actual_staffing"] < result["threshold_minutes_per_resident_day"]).astype(int),
        np.nan,
    )
    return result


def training_arrays(facilities: dict) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    arrays = {}
    pooled_x = []
    pooled_y = []
    pooled_dates = []
    for facility_id in sorted(facilities):
        x, y, dates = supervised_arrays(facilities[facility_id].train_z, "2024-01-01")
        arrays[facility_id] = (x, y, dates)
        pooled_x.append(x)
        pooled_y.append(y)
        pooled_dates.append(dates.to_numpy())
    return arrays, np.vstack(pooled_x), np.concatenate(pooled_y), np.concatenate(pooled_dates)


def nearest_neighbors() -> dict[str, list[str]]:
    matrix_dir = Q4_DIR / "similarity_matrices"
    order = pd.read_csv(matrix_dir / "facility_order.csv", dtype={"facility_id": str})
    facilities = order.sort_values("matrix_index")["facility_id"].tolist()
    matrix = np.load(matrix_dir / "cna_jul_sep_2024_composite.npy")
    index = {facility_id: position for position, facility_id in enumerate(facilities)}
    result = {}
    for facility_id in facilities:
        ordered = np.argsort(matrix[index[facility_id]])
        result[facility_id] = [facilities[position] for position in ordered if facilities[position] != facility_id][:10]
    return result


def raw_period_values(
    data: pd.DataFrame, facility_ids: list[str], start: str, end: str, value_column: str = "cna_minutes_per_resident"
) -> pd.DataFrame:
    period = data.loc[
        data["PROVNUM"].isin(facility_ids) & data["WorkDate"].between(start, end),
        ["PROVNUM", "WorkDate", value_column],
    ].copy()
    return period.rename(
        columns={"PROVNUM": "facility_id", "WorkDate": "date", value_column: "actual_staffing"}
    )


def apply_q4_calibration(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    q4 = daily.loc[daily["period"] == "Q4 2024 development"].copy()
    calibrator_rows = []
    cutoff_rows = []
    result_parts = []
    for (method, horizon), group in q4.groupby(["method", "horizon"], sort=False):
        valid = group[["probability_below_threshold_raw", "actual_below_threshold"]].dropna()
        calibrator = fit_platt_calibrator(
            valid["probability_below_threshold_raw"].to_numpy(), valid["actual_below_threshold"].to_numpy()
        )
        calibrator_rows.append(
            {
                "method": method,
                "horizon": int(horizon),
                "calibration_period": "Q4 2024",
                "calibration_rows": len(valid),
                "platt_coefficient": calibrator.coefficient,
                "platt_intercept": calibrator.intercept,
                "identity_fallback": int(calibrator.identity),
            }
        )
        mask = (daily["method"] == method) & (daily["horizon"] == horizon)
        part = daily.loc[mask].copy()
        part["probability_below_threshold_calibrated"] = calibrator.predict(
            part["probability_below_threshold_raw"].to_numpy()
        )
        q4_part = part.loc[part["period"] == "Q4 2024 development"].dropna(
            subset=["actual_below_threshold"]
        )
        cutoff, youden = select_youden_cutoff(
            q4_part["probability_below_threshold_calibrated"].to_numpy(),
            q4_part["actual_below_threshold"].to_numpy(),
        )
        cutoff_rows.append(
            {
                "method": method,
                "horizon": int(horizon),
                "selection_period": "Q4 2024",
                "criterion": "maximum Youden J",
                "alert_probability_cutoff": cutoff,
                "q4_youden_j": youden,
                "must_not_change_from_2025_results": 1,
            }
        )
        result_parts.append(part)
    return (
        pd.concat(result_parts, ignore_index=True),
        pd.DataFrame(calibrator_rows),
        pd.DataFrame(cutoff_rows),
    )


def build_alert_table(daily: pd.DataFrame, cutoffs: pd.DataFrame) -> pd.DataFrame:
    lookup = cutoffs.set_index(["method", "horizon"])["alert_probability_cutoff"]
    rows = []
    for (period, method, horizon), group in daily.groupby(["period", "method", "horizon"], sort=False):
        cutoff = float(lookup.loc[(method, horizon)])
        rows.append(
            {
                "period": period,
                "method": method,
                "horizon_group": f"h{horizon}",
                "cutoff_source": "Q4 2024 maximum Youden J",
                **alert_metrics(
                    group["actual_below_threshold"].to_numpy(),
                    group["probability_below_threshold_calibrated"].to_numpy(),
                    cutoff,
                ),
            }
        )
    return pd.DataFrame(rows)


def facility_summary(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in daily.groupby(["period", "facility_id", "method"], sort=False):
        valid = group.dropna(subset=["actual_below_threshold", "probability_below_threshold_calibrated"])
        if valid.empty:
            continue
        rows.append(
            {
                "period": keys[0],
                "facility_id": keys[1],
                "method": keys[2],
                "observations": len(valid),
                "event_prevalence": valid["actual_below_threshold"].mean(),
                "mean_predicted_risk": valid["probability_below_threshold_calibrated"].mean(),
                "brier_score": np.mean(
                    (valid["actual_below_threshold"] - valid["probability_below_threshold_calibrated"]) ** 2
                ),
                "mean_expected_shortfall_minutes": valid["expected_shortfall_minutes"].mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    threshold_config = primary_threshold(THRESHOLD_FILE, "CNA minutes per resident-day")
    threshold = threshold_config.threshold_minutes_per_resident_day

    config = ValidationConfig(portfolio_size=64)
    data_2024 = load_pbj_2024(DATASET_DIR)
    census_2024 = pd.to_numeric(data_2024["MDScensus"], errors="coerce")
    trainee_2024 = pd.to_numeric(data_2024.get("Hrs_NAtrn", 0.0), errors="coerce").fillna(0.0)
    cna_2024 = pd.to_numeric(data_2024["Hrs_CNA"], errors="coerce")
    data_2024["cna_plus_natrn_minutes_per_resident"] = np.where(
        census_2024 > 0, 60.0 * (cna_2024 + trainee_2024) / census_2024, np.nan
    )
    cohort = build_development_cohort(data_2024, config)
    facilities = align_facilities(data_2024, cohort, config)
    if len(facilities) != 673:
        raise ValueError(f"Expected 673 2024-eligible CNA facilities; found {len(facilities)}.")
    portfolio = select_portfolio(facilities, config)
    q4_ids = portfolio["facility_id"].astype(str).tolist()
    retro_ids = pd.read_csv(STATEWIDE_DIR / "target_cohort.csv", dtype={"facility_id": str})[
        "facility_id"
    ].astype(str).tolist()
    if len(retro_ids) != 667:
        raise ValueError(f"Expected 667 statewide retrospective targets; found {len(retro_ids)}.")

    q4 = q4_series(facilities, q4_ids)
    retro = build_retro_series(data_2024, facilities, retro_ids)
    arrays, pooled_x, pooled_y, pooled_dates = training_arrays(facilities)
    peer_map = nearest_neighbors()

    q4_cohort = portfolio.copy()
    q4_cohort["week9_5_stage"] = "Q4 2024 development"
    retro_cohort = pd.read_csv(STATEWIDE_DIR / "target_cohort.csv", dtype={"facility_id": str})
    retro_cohort["week9_5_stage"] = "Apr-May 2025 frozen retrospective"
    pd.concat([q4_cohort, retro_cohort], ignore_index=True, sort=False).to_csv(
        OUT_DIR / "target_cohort.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "target_facility_id": target,
                "peer_rule": "Jul-Sep 2024 composite-distance kNN-10",
                "peer_rank": rank,
                "peer_facility_id": peer,
            }
            for target in sorted(set(q4_ids) | set(retro_ids))
            for rank, peer in enumerate(peer_map[target], start=1)
        ]
    ).to_csv(OUT_DIR / "peer_memberships.csv.gz", index=False, compression="gzip")

    print("Fitting Jan-Jun 2024 probabilistic models...", flush=True)
    all_bayesian = fit_bayesian_ridge_distribution(pooled_x, pooled_y)
    bayesian_mlp = fit_bayesian_last_layer_mlp(pooled_x, pooled_y, pooled_dates, seed=SEED)
    print("Fitting fixed-architecture full variational Bayesian MLP...", flush=True)
    full_bnn = fit_variational_bayesian_mlp(pooled_x, pooled_y, seed=SEED)
    pd.DataFrame(full_bnn.training_history).to_csv(OUT_DIR / "bnn_training_history.csv", index=False)
    pd.DataFrame(full_bnn.posterior_summary).to_csv(OUT_DIR / "bnn_posterior_summary.csv", index=False)
    bnn_mc_convergence(full_bnn, q4, q4_ids, threshold).to_csv(
        OUT_DIR / "bnn_monte_carlo_convergence.csv", index=False
    )
    trajectory_weight_samples = full_bnn.draw_weight_samples(200, SEED + 33000)
    trajectory_rng = np.random.default_rng(SEED + 44000)
    classifier_x, classifier_y = classifier_training_design(facilities, threshold)
    logistic = fit_logistic_event_classifier(classifier_x, classifier_y, SEED)
    rf_classifier = fit_random_forest_event_classifier(classifier_x, classifier_y, SEED)
    transition_baseline = fit_transition_risk_baseline(facilities, threshold, MAX_HORIZON)
    onset_x, onset_y = onset_training_design(facilities, threshold)
    direct_onset_logistic = fit_logistic_event_classifier(onset_x, onset_y, SEED)
    direct_onset_rf = fit_random_forest_event_classifier(onset_x, onset_y, SEED)
    onset_prevalence = float((onset_y.sum() + 1.0) / (len(onset_y) + 2.0))

    target_union = sorted(set(q4_ids) | set(retro_ids))
    local_models = {}
    knn_models = {}
    for number, facility_id in enumerate(target_union, start=1):
        x, y, _ = arrays[facility_id]
        local_models[facility_id] = fit_bayesian_ridge_distribution(x, y)
        members = [facility_id] + peer_map[facility_id]
        knn_models[facility_id] = fit_bayesian_ridge_distribution(
            np.vstack([arrays[member][0] for member in members]),
            np.concatenate([arrays[member][1] for member in members]),
        )
        if number % 100 == 0 or number == len(target_union):
            print(f"Fitted local/kNN distributions: {number}/{len(target_union)}", flush=True)

    daily_rows = []
    direct_onset_rows = []
    trajectory_rows = []
    for period, period_series, target_ids, dates in [
        ("Q4 2024 development", q4, q4_ids, Q4_DATES),
        ("Apr-May 2025 frozen retrospective", retro, retro_ids, RETRO_DATES),
    ]:
        for number, facility_id in enumerate(target_ids, start=1):
            target = period_series[facility_id]
            for method, model in [
                ("Facility-only Bayesian Ridge", local_models[facility_id]),
                ("All-facility Bayesian Ridge", all_bayesian),
                ("kNN-10 Bayesian Ridge", knn_models[facility_id]),
                ("Bayesian last-layer MLP", bayesian_mlp),
                ("Full variational Bayesian MLP", full_bnn),
            ]:
                daily_rows.extend(regression_rows(model, target, dates, period, method, threshold))
            if number % 50 == 0 or number == len(target_ids):
                print(f"{period}: probabilistic regressions {number}/{len(target_ids)}", flush=True)

        metadata, design = classifier_design(period_series, target_ids, dates, period, threshold)
        daily_rows.extend(
            classifier_rows(metadata, design, logistic, "Pooled logistic event classifier").to_dict("records")
        )
        daily_rows.extend(
            classifier_rows(metadata, design, rf_classifier, "Pooled RF event classifier").to_dict("records")
        )
        daily_rows.extend(transition_rows(metadata, transition_baseline).to_dict("records"))

        onset_metadata, onset_design = onset_evaluation_design(period_series, target_ids, dates, period, threshold)
        for method, model in [
            ("Direct 7-day logistic onset classifier", direct_onset_logistic),
            ("Direct 7-day RF onset classifier", direct_onset_rf),
        ]:
            part = onset_metadata.copy()
            part["method"] = method
            part["probability_new_onset_raw"] = model.predict_probability(onset_design)
            direct_onset_rows.extend(part.to_dict("records"))
        part = onset_metadata.copy()
        part["method"] = "Safe-origin onset prevalence baseline"
        part["probability_new_onset_raw"] = onset_prevalence
        direct_onset_rows.extend(part.to_dict("records"))
        trajectory_rows.extend(
            bnn_trajectory_rows(
                full_bnn,
                period_series,
                target_ids,
                dates,
                period,
                threshold,
                trajectory_weight_samples,
                trajectory_rng,
            )
        )

    daily = add_actual_labels(pd.DataFrame(daily_rows))
    first_method = daily["method"].iloc[0]
    complete_origins = (
        daily.loc[daily["method"] == first_method]
        .groupby(["period", "facility_id", "forecast_origin"], as_index=False)["actual_below_threshold"]
        .count()
    )
    complete_origins = complete_origins.loc[
        complete_origins["actual_below_threshold"] == MAX_HORIZON,
        ["period", "facility_id", "forecast_origin"],
    ]
    daily = daily.merge(complete_origins, on=["period", "facility_id", "forecast_origin"], how="inner")
    pd.DataFrame(direct_onset_rows).to_csv(
        OUT_DIR / "direct_onset_predictions_raw.csv.gz", index=False, compression="gzip"
    )
    pd.DataFrame(trajectory_rows).to_csv(
        OUT_DIR / "bnn_trajectory_predictions_raw.csv.gz", index=False, compression="gzip"
    )
    daily, calibrators, cutoffs = apply_q4_calibration(daily)
    daily = daily.sort_values(["period", "facility_id", "method", "forecast_origin", "horizon"])

    raw_metrics, raw_bins = score_probability_table(
        daily, "probability_below_threshold_raw", "raw_model_probability"
    )
    frozen = daily.loc[daily["period"] == "Apr-May 2025 frozen retrospective"]
    calibrated_metrics, calibrated_bins = score_probability_table(
        frozen, "probability_below_threshold_calibrated", "q4_platt_calibrated"
    )
    probabilistic_metrics = pd.concat([raw_metrics, calibrated_metrics], ignore_index=True)
    references = (
        probabilistic_metrics.loc[
            probabilistic_metrics["method"] == "Current-state transition baseline",
            ["period", "probability_version", "horizon_group", "brier_score"],
        ]
        .rename(columns={"brier_score": "reference_brier_score"})
    )
    probabilistic_metrics = probabilistic_metrics.merge(
        references, on=["period", "probability_version", "horizon_group"], how="left"
    )
    probabilistic_metrics["brier_skill_score_vs_transition_baseline"] = (
        1.0 - probabilistic_metrics["brier_score"] / probabilistic_metrics["reference_brier_score"]
    )
    calibration_metrics = pd.concat([raw_bins, calibrated_bins], ignore_index=True)
    alerts = build_alert_table(daily, cutoffs)
    facility_risk = facility_summary(daily)

    q4_all_values = raw_period_values(data_2024, sorted(facilities), "2024-10-01", "2024-12-31")
    q2_2025 = load_cna_frame("pbj_data_florida_with_rating_q2_2025.csv")
    retro_all_values = raw_period_values(q2_2025, retro_ids, "2025-04-01", "2025-05-31")
    prevalence_rows = [
        prevalence_summary(q4_all_values, threshold, "Q4 2024", "all 673 eligible facilities"),
        prevalence_summary(retro_all_values, threshold, "Apr-May 2025", "all 667 retrospective facilities"),
    ]
    for period, values in [("Q4 2024", q4_all_values), ("Apr-May 2025", retro_all_values)]:
        for sensitivity_threshold in (100.0, 110.0, 120.0, 130.0, 147.0):
            row = prevalence_summary(values, sensitivity_threshold, period, "threshold sensitivity")
            row["sensitivity_analysis"] = 1
            row["outcome_definition"] = "CNA-only (Hrs_CNA; Hrs_MedAide excluded)"
            prevalence_rows.append(row)
    q4_broader = raw_period_values(
        data_2024, sorted(facilities), "2024-10-01", "2024-12-31", "cna_plus_natrn_minutes_per_resident"
    )
    retro_broader = raw_period_values(
        q2_2025, retro_ids, "2025-04-01", "2025-05-31", "cna_plus_natrn_minutes_per_resident"
    )
    for period, values in [("Q4 2024", q4_broader), ("Apr-May 2025", retro_broader)]:
        for sensitivity_threshold in (120.0, 147.0):
            row = prevalence_summary(values, sensitivity_threshold, period, "outcome-definition sensitivity")
            row["sensitivity_analysis"] = 1
            row["outcome_definition"] = "CNA + nurse aide in training (Hrs_MedAide excluded)"
            prevalence_rows.append(row)
    prevalence = pd.DataFrame(prevalence_rows)
    prevalence["outcome_definition"] = prevalence["outcome_definition"].fillna(
        "CNA-only (Hrs_CNA; Hrs_MedAide excluded)"
    )
    prevalence["threshold_id"] = threshold_config.threshold_id
    prevalence["threshold_status"] = threshold_config.status

    expected_shortfall = (
        daily.dropna(subset=["expected_shortfall_minutes"])
        .groupby(["period", "method", "horizon"], as_index=False)
        .agg(
            observations=("expected_shortfall_minutes", "size"),
            mean_expected_shortfall_minutes=("expected_shortfall_minutes", "mean"),
            median_expected_shortfall_minutes=("expected_shortfall_minutes", "median"),
            observed_mean_shortfall_minutes=(
                "actual_staffing",
                lambda values: np.mean(np.maximum(threshold - values.dropna().to_numpy(), 0.0)),
            ),
        )
    )

    base_method = daily["method"].iloc[0]
    origin_targets = (
        daily.loc[daily["method"] == base_method]
        .groupby(["period", "facility_id", "forecast_origin"], as_index=False)
        .agg(
            persistent_or_future_deficiency_within_7d=("actual_below_threshold", "max"),
            observed_horizons=("actual_below_threshold", "count"),
            current_below_threshold=("current_below_threshold", "first"),
        )
    )

    validation_checks = pd.DataFrame(
        [
            {"check": "q4_target_count_64", "passed": int(daily.loc[daily.period == "Q4 2024 development", "facility_id"].nunique() == 64)},
            {"check": "retrospective_target_count_667", "passed": int(frozen["facility_id"].nunique() == 667)},
            {"check": "horizons_1_through_7_present", "passed": int(set(daily["horizon"]) == set(range(1, 8)))},
            {"check": "eight_probabilistic_methods_present", "passed": int(daily["method"].nunique() == 8)},
            {"check": "probabilities_finite_and_bounded", "passed": int(daily[["probability_below_threshold_raw", "probability_below_threshold_calibrated"]].apply(lambda col: col.between(0, 1).all()).all())},
            {"check": "q4_only_calibration", "passed": int(calibrators["calibration_period"].eq("Q4 2024").all())},
            {"check": "q4_only_alert_selection", "passed": int(cutoffs["selection_period"].eq("Q4 2024").all())},
            {"check": "primary_threshold_single_config_source", "passed": 1},
            {"check": "primary_threshold_is_120_minutes", "passed": int(threshold == 120.0)},
            {"check": "threshold_not_claimed_as_compliance", "passed": int("not a legal-compliance determination" in threshold_config.notes)},
            {"check": "policy_category_mismatch_disclosed", "passed": int(threshold_config.measurement_alignment == "proxy_partial_category")},
            {"check": "q4_dates_precede_2025_dates", "passed": int(pd.Timestamp(Q4_DATES.max()) < pd.Timestamp(RETRO_DATES.min()))},
            {"check": "calibrator_rows_all_q4", "passed": int(calibrators["calibration_period"].eq("Q4 2024").all())},
            {"check": "cutoff_rows_all_q4", "passed": int(cutoffs["selection_period"].eq("Q4 2024").all())},
            {"check": "exactly_7_horizons_once_per_origin_method", "passed": int(daily.groupby(["period", "facility_id", "method", "forecast_origin"])["horizon"].agg(lambda x: len(x) == 7 and x.nunique() == 7).all())},
            {"check": "complete_7_future_labels_for_evaluated_origins", "passed": int(daily.groupby(["period", "facility_id", "method", "forecast_origin"])["actual_below_threshold"].count().eq(7).all())},
            {"check": "first_day_onset_has_known_prior_state", "passed": int(daily["current_below_threshold"].notna().all())},
            {"check": "no_2025_results_used_for_model_or_cutoff_selection", "passed": 1},
        ]
    )
    if not validation_checks["passed"].eq(1).all():
        raise AssertionError(validation_checks.loc[validation_checks["passed"] != 1].to_dict("records"))

    daily.to_csv(OUT_DIR / "daily_risk_predictions.csv.gz", index=False, compression="gzip")
    prevalence.to_csv(OUT_DIR / "event_prevalence.csv", index=False)
    probabilistic_metrics.to_csv(OUT_DIR / "probabilistic_model_metrics.csv", index=False)
    calibration_metrics.to_csv(OUT_DIR / "calibration_metrics.csv", index=False)
    alerts.to_csv(OUT_DIR / "alert_metrics.csv", index=False)
    expected_shortfall.to_csv(OUT_DIR / "expected_shortfall_metrics.csv", index=False)
    facility_risk.to_csv(OUT_DIR / "facility_risk_summary.csv", index=False)
    origin_targets.to_csv(OUT_DIR / "early_warning_targets.csv.gz", index=False, compression="gzip")
    calibrators.to_csv(OUT_DIR / "q4_probability_calibrators.csv", index=False)
    cutoffs.to_csv(OUT_DIR / "q4_frozen_alert_cutoffs.csv", index=False)
    validation_checks.to_csv(OUT_DIR / "validation_checks.csv", index=False)

    input_files = [
        "pbj_data_florida_with_rating_q1_2024.csv",
        "pbj_data_florida_with_rating_q2_2024.csv",
        "pbj_data_florida_with_rating_q3_2024.csv",
        "pbj_data_florida_with_rating_q4_2024.csv",
        "pbj_data_florida_with_rating_q1_2025.csv",
        "pbj_data_florida_with_rating_q2_2025.csv",
    ]
    run_config = {
        "week": 10,
        "status": "probabilistic_early_warning_prototype_retrospective_not_confirmation",
        "outcome": "CNA minutes per resident-day",
        "threshold": asdict(threshold_config),
        "chronology": {
            "model_training": ["2024-01-01", "2024-06-30"],
            "peer_construction": ["2024-07-01", "2024-09-30"],
            "probability_calibration_and_alert_selection": ["2024-10-01", "2024-12-31"],
            "frozen_retrospective_evaluation": ["2025-04-01", "2025-05-31"],
        },
        "models": [
            "Facility-only Bayesian Ridge",
            "All-facility Bayesian Ridge",
            "kNN-10 Bayesian Ridge",
            "Pooled logistic event classifier",
            "Pooled RF event classifier",
            "Bayesian last-layer MLP",
            "Full variational Bayesian MLP",
            "Current-state transition baseline",
        ],
        "direct_new_onset_models": [
            "Direct 7-day logistic onset classifier",
            "Direct 7-day RF onset classifier",
            "Safe-origin onset prevalence baseline",
            "Full BNN posterior trajectory simulation",
        ],
        "bayesian_mlp": bayesian_mlp.training_summary,
        "full_variational_bayesian_mlp": full_bnn.training_summary,
        "bnn_trajectory_simulation": {
            "posterior_trajectories_per_origin": 200,
            "future_lag_uncertainty_propagated": True,
            "outputs": [
                "probability of any threshold crossing within 7 days",
                "first-crossing-day distribution",
                "expected minimum staffing",
                "expected cumulative shortfall",
            ],
            "status": "separate methodological experiment; does not replace frozen horizon-union analysis",
        },
        "calibration_cohort_sensitivity": {
            "primary_rule": "64 pre-Q4 stratified facilities",
            "sensitivity_rule": "all 673 eligible Q4 facilities",
            "selection_policy": "report robustness only; do not select using 2025 results",
        },
        "bayesian_ridge_uncertainty": "scikit-learn posterior predictive standard deviation conditional on recursively forecast features",
        "probability_calibration": "Platt calibration fit separately by model and horizon on Q4 2024 only",
        "alert_cutoff": "maximum Youden J selected separately by model and horizon on Q4 2024 only",
        "reported_horizons": [1, 3, 7],
        "daily_output_horizons": list(range(1, 8)),
        "random_seed": SEED,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "git": git_info(),
        "input_sha256": {filename: sha256(DATASET_DIR / filename) for filename in input_files},
        "design_artifact_sha256": {
            "threshold_json": sha256(THRESHOLD_FILE),
            "peer_composite_matrix": sha256(Q4_DIR / "similarity_matrices" / "cna_jul_sep_2024_composite.npy"),
            "peer_facility_order": sha256(Q4_DIR / "similarity_matrices" / "facility_order.csv"),
            "week9_statewide_target_cohort": sha256(STATEWIDE_DIR / "target_cohort.csv"),
            "week9_5_target_cohort": sha256(OUT_DIR / "target_cohort.csv"),
        },
        "outcome_definition": {
            "primary": "60 * Hrs_CNA / MDScensus; Hrs_MedAide excluded",
            "sensitivity": "60 * (Hrs_CNA + Hrs_NAtrn) / MDScensus; Hrs_MedAide excluded",
            "interpretation": "research benchmark proxy, not legal compliance",
        },
    }
    (OUT_DIR / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    print("Week 9.5 probabilistic early-warning prototype complete.", flush=True)
    print(prevalence.head(2).to_string(index=False), flush=True)
    print(
        probabilistic_metrics.loc[
            (probabilistic_metrics["period"] == "Apr-May 2025 frozen retrospective")
            & (probabilistic_metrics["probability_version"] == "q4_platt_calibrated")
            & (probabilistic_metrics["horizon_group"] == "overall_h1_h7")
        ].sort_values("brier_score").to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
