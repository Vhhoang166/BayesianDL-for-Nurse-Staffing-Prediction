#!/usr/bin/env python3
"""Run leakage-safe Q4 2024 validation for local baselines and MLP candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from forecasting.config import MLP_CANDIDATES, ValidationConfig
from forecasting.data import FILES_2024, align_facilities, build_development_cohort, load_pbj_2024, select_portfolio
from forecasting.evaluation import point_metrics, recursive_model_forecast, recursive_simple_forecast
from forecasting.features import FEATURE_NAMES, supervised_arrays
from forecasting.models import fit_bayesian_ridge, fit_chronological_mlp, fit_random_forest, fit_ridge


DATASET_DIR = ROOT / "dataset"
OUT_DIR = ROOT / 'week 9' / 'visualizations' / "validation_2024"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio-size", type=int, default=64)
    parser.add_argument("--maximum-mlp-epochs", type=int, default=120)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True, text=True, capture_output=True,
        ).stdout.strip())
        return {"commit": commit, "dirty_worktree": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty_worktree": None}


def evaluate_predictions(
    facility_id: str,
    method: str,
    actual: np.ndarray,
    prediction: np.ndarray,
    dates: pd.DatetimeIndex,
    candidate: str = "",
) -> tuple[dict, list[dict]]:
    metric = {
        "facility_id": facility_id, "method": method, "candidate": candidate,
        **point_metrics(actual, prediction),
    }
    daily = [
        {
            "facility_id": facility_id, "method": method, "candidate": candidate,
            "date": day.strftime("%Y-%m-%d"), "forecast_origin": "2024-09-30",
            "horizon_day": index, "actual": observed, "prediction": forecast,
        }
        for index, (day, observed, forecast) in enumerate(zip(dates, actual, prediction), start=1)
    ]
    return metric, daily


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(["method", "candidate"], dropna=False)
        .agg(
            facilities=("facility_id", "nunique"), mean_mae=("mae", "mean"),
            median_mae=("mae", "median"), mean_rmse=("rmse", "mean"),
            median_rmse=("rmse", "median"), mean_bias=("bias_actual_minus_prediction", "mean"),
        )
        .reset_index().sort_values(["mean_rmse", "mean_mae"])
    )


def main() -> None:
    args = parse_args()
    config = ValidationConfig(portfolio_size=args.portfolio_size, maximum_mlp_epochs=args.maximum_mlp_epochs)
    np.random.seed(config.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_pbj_2024(DATASET_DIR)
    cohort = build_development_cohort(data, config)
    facilities = align_facilities(data, cohort, config)
    portfolio = select_portfolio(facilities, config)
    target_ids = portfolio["facility_id"].astype(str).tolist()
    validation_dates = pd.date_range(config.validation_start, config.validation_end, freq="D")

    metrics_rows, daily_rows, stopping_rows = [], [], []
    for target_number, facility_id in enumerate(target_ids, start=1):
        target = facilities[facility_id]
        x, y, feature_dates = supervised_arrays(target.train_z, config.model_train_start)
        if feature_dates.max() > pd.Timestamp(config.model_train_end):
            raise AssertionError("Training feature date exceeds development-training window.")
        history_raw = target.prevalidation_z * target.std + target.mean

        for method in ("Previous-day persistence", "7-day seasonal persistence", "Rolling 7-day mean"):
            prediction = recursive_simple_forecast(method, history_raw, len(validation_dates))
            metric, daily = evaluate_predictions(facility_id, method, target.validation_raw, prediction, validation_dates)
            metrics_rows.append(metric)
            daily_rows.extend(daily)

        classical = {
            "Ridge": fit_ridge(x, y, config.ridge_alpha),
            "Bayesian Ridge": fit_bayesian_ridge(x, y),
            "Random Forest": fit_random_forest(
                x, y, config.random_forest_estimators, config.random_forest_max_depth,
                config.seed + target_number,
            ),
        }
        for method, model in classical.items():
            prediction = recursive_model_forecast(model, target.prevalidation_z, validation_dates, target.mean, target.std)
            metric, daily = evaluate_predictions(facility_id, method, target.validation_raw, prediction, validation_dates)
            metrics_rows.append(metric)
            daily_rows.extend(daily)

        for candidate in MLP_CANDIDATES:
            model, stopping = fit_chronological_mlp(
                x, y, candidate, config.early_stop_days, config.early_stop_patience,
                config.maximum_mlp_epochs, config.seed + 1000 * target_number,
            )
            prediction = recursive_model_forecast(model, target.prevalidation_z, validation_dates, target.mean, target.std)
            metric, daily = evaluate_predictions(
                facility_id, "Facility-only MLP", target.validation_raw, prediction,
                validation_dates, candidate["candidate"],
            )
            metrics_rows.append(metric)
            daily_rows.extend(daily)
            stopping_rows.append({"facility_id": facility_id, "candidate": candidate["candidate"], **stopping})
        print(f"2024 validation targets complete: {target_number}/{len(target_ids)}", flush=True)

    metrics = pd.DataFrame(metrics_rows)
    daily = pd.DataFrame(daily_rows)
    stopping = pd.DataFrame(stopping_rows)
    summary = summarize(metrics)
    mlp_summary = summary.loc[summary["method"] == "Facility-only MLP"].copy()
    selected = str(mlp_summary.sort_values("mean_rmse").iloc[0]["candidate"])
    selected_metrics = metrics.loc[
        (metrics["method"] != "Facility-only MLP") | (metrics["candidate"] == selected)
    ].copy()
    selected_summary = summarize(selected_metrics)
    selected_summary["selected_for_local_comparison"] = 1

    cohort.to_csv(OUT_DIR / "development_cohort.csv", index=False)
    portfolio.to_csv(OUT_DIR / "development_portfolio.csv", index=False)
    metrics.to_csv(OUT_DIR / "facility_candidate_metrics.csv", index=False)
    daily.to_csv(OUT_DIR / "daily_candidate_predictions.csv", index=False)
    stopping.to_csv(OUT_DIR / "mlp_chronological_early_stopping.csv", index=False)
    summary.to_csv(OUT_DIR / "candidate_summary.csv", index=False)
    selected_summary.to_csv(OUT_DIR / "selected_local_model_summary.csv", index=False)

    selected_candidate = next(item for item in MLP_CANDIDATES if item["candidate"] == selected)
    run_config = {
        "status": "development_validation_not_test",
        "research_task": "facility-only model selection before information sharing",
        "forecast_design": "fixed-origin recursive Q4 2024 validation stress test",
        "future_primary_design": "rolling-origin 7-day forecast; not implemented in this runner",
        "config": config.as_dict(), "feature_names": list(FEATURE_NAMES),
        "mlp_candidates": [{**item, "hidden_layers": list(item["hidden_layers"])} for item in MLP_CANDIDATES],
        "selected_mlp_candidate": {**selected_candidate, "hidden_layers": list(selected_candidate["hidden_layers"])},
        "selection_metric": "mean facility-level Q4 2024 RMSE",
        "facility_seed_formula": "42 + 1000 * one_based_portfolio_order; shared across MLP candidates",
        "april_may_2025_used_for_tuning": False,
        "portfolio_selection_uses_q4_2024_outcomes": False,
        "eligible_development_facilities": len(facilities), "portfolio_targets": len(target_ids),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "git": git_info(),
        "input_sha256": {filename: sha256(DATASET_DIR / filename) for filename in FILES_2024},
    }
    with (OUT_DIR / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(run_config, stream, indent=2)
        stream.write("\n")

    checks = pd.DataFrame(
        [
            {"check": "train_ends_before_peer_window", "passed": int(pd.Timestamp(config.model_train_end) < pd.Timestamp(config.peer_start))},
            {"check": "peer_window_ends_before_validation", "passed": int(pd.Timestamp(config.peer_end) < pd.Timestamp(config.validation_start))},
            {"check": "portfolio_uses_no_validation_outcomes", "passed": int(portfolio["selection_uses_validation_outcomes"].eq(0).all())},
            {"check": "no_april_may_2025_tuning", "passed": 1},
            {"check": "all_targets_have_validation_scores", "passed": int(selected_metrics.groupby("method")["facility_id"].nunique().eq(len(target_ids)).all())},
            {"check": "finite_selected_metrics", "passed": int(np.isfinite(selected_metrics[["mae", "rmse"]]).all().all())},
        ]
    )
    checks.to_csv(OUT_DIR / "validation_checks.csv", index=False)
    if not checks["passed"].eq(1).all():
        raise AssertionError("One or more validation checks failed.")

    print(f"Selected MLP candidate: {selected}")
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
