"""Automated design and artifact checks for Week 10."""

from __future__ import annotations

import json
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def validate(config: dict, selected: pd.DataFrame, evaluated: pd.DataFrame, predictions: pd.DataFrame, hyperparameters: pd.DataFrame, raw_data: pd.DataFrame) -> pd.DataFrame:
    unique_key = ["facility", "forecast_origin", "horizon", "model"]
    expected_models = set(config["models"])
    expected_origins = len(pd.date_range("2024-09-30", "2024-12-21", freq="D"))
    counts = predictions.groupby(["facility", "model"])["forecast_origin"].nunique()
    origin_horizon_counts = predictions.groupby(["facility", "model", "forecast_origin"])["horizon"].nunique()
    implied_horizon = (pd.to_datetime(predictions["date"]) - pd.to_datetime(predictions["forecast_origin"])).dt.days
    common_dates = set(pd.date_range("2024-10-10", "2024-12-22", freq="D"))
    common = predictions.loc[pd.to_datetime(predictions["date"]).isin(common_dates)]
    common_date_counts = common.groupby(["facility", "model", "horizon"])["date"].nunique()
    selected_ids = set(selected["provider_id"].astype(str))
    expected_evaluated_ids = set(selected.loc[selected["q4_complete_after_selection"].eq(1), "provider_id"].astype(str))
    tunable_models = expected_models - {"Persistence", "Seasonal naive (7-day)"}
    raw_selection = raw_data.loc[
        raw_data["PROVNUM"].astype(str).isin(selected_ids)
        & raw_data["date"].le("2024-09-30")
    ]
    checks = [
        ("exactly_15_primary_facilities", selected["provider_id"].nunique() == 15),
        ("exactly_5_small_facilities", (selected["size_group"] == "small").sum() == 5),
        ("exactly_5_medium_facilities", (selected["size_group"] == "medium").sum() == 5),
        ("exactly_5_large_facilities", (selected["size_group"] == "large").sum() == 5),
        ("selection_input_max_date_is_sep30", pd.to_datetime(selected["max_selection_input_date"]).max() <= pd.Timestamp("2024-09-30")),
        ("raw_selection_rows_end_by_sep30", raw_selection["date"].max() <= pd.Timestamp("2024-09-30")),
        ("selected_census_positive_all_jan_sep_days", selected["positive_census_days"].eq(274).all()),
        ("selected_cna_valid_all_jan_sep_days", selected["valid_cna_observations"].eq(274).all()),
        ("q4_availability_checked_only_after_selection", selected["q4_complete_after_selection"].notna().all()),
        ("evaluated_facilities_are_selected_subset", set(evaluated["provider_id"]).issubset(selected_ids)),
        ("evaluated_set_matches_postselection_q4_availability", set(evaluated["provider_id"].astype(str)) == expected_evaluated_ids),
        ("prediction_facilities_match_postselection_q4_complete_set", set(predictions["facility"].astype(str)) == set(evaluated["provider_id"].astype(str))),
        ("development_ends_before_retrospective_evaluation", pd.Timestamp(config["development_end"]) < pd.Timestamp(config["retrospective_evaluation_start"])),
        ("no_development_evaluation_overlap", pd.Timestamp(config["development_end"]) + pd.Timedelta(days=1) == pd.Timestamp(config["retrospective_evaluation_start"])),
        ("validation_within_development", pd.Timestamp(config["validation_start"]) <= pd.Timestamp(config["development_end"])),
        ("predictions_only_q4_targets", pd.to_datetime(predictions["date"]).between("2024-10-01", "2024-12-31").all()),
        ("origins_never_after_target", (pd.to_datetime(predictions["forecast_origin"]) < pd.to_datetime(predictions["date"])).all()),
        ("horizons_are_1_to_10", set(predictions["horizon"]) == set(range(1, 11))),
        ("exactly_10_horizons_per_origin_model", origin_horizon_counts.eq(10).all()),
        ("target_date_matches_declared_horizon", implied_horizon.eq(predictions["horizon"]).all()),
        ("no_incomplete_future_labels", predictions[["actual", "prediction"]].notna().all().all()),
        ("all_values_finite", np.isfinite(predictions[["actual", "prediction"]]).all().all()),
        ("output_rows_unique", ~predictions.duplicated(unique_key).any()),
        ("all_expected_models_present", set(predictions["model"]) == expected_models),
        ("all_models_have_expected_origins", counts.eq(expected_origins).all()),
        ("common_target_comparison_has_74_dates_per_horizon", common_date_counts.eq(74).all()),
        ("common_target_date_set_is_oct10_to_dec22", set(pd.to_datetime(common["date"]).unique()) == common_dates),
        ("lag_model_recursive_mode_explicit", predictions.loc[predictions.model.ne("SARIMA"), "forecast_mode"].eq("daily_updated_origin_recursive_horizon").all()),
        ("sarima_native_multistep_mode_explicit", predictions.loc[predictions.model.eq("SARIMA"), "forecast_mode"].eq("daily_updated_origin_native_multistep").all()),
        ("h1_is_one_day_after_origin", ((pd.to_datetime(predictions.loc[predictions.horizon.eq(1), "date"]) - pd.to_datetime(predictions.loc[predictions.horizon.eq(1), "forecast_origin"])).dt.days == 1).all()),
        ("hyperparameters_selected_on_jul_sep", hyperparameters["selection_period"].eq("Jul-Sep 2024 internal validation").all()),
        ("hyperparameter_models_match_tunable_models", set(hyperparameters["model"]) == tunable_models),
        ("all_models_use_same_validation_objective", hyperparameters["validation_objective"].eq("rolling_one_step_H1_MAE").all()),
        ("max_training_input_date_is_sep30", pd.to_datetime(hyperparameters["max_training_input_date"]).max() <= pd.Timestamp("2024-09-30")),
        ("seeds_recorded", hyperparameters["seed"].notna().all()),
    ]
    result = pd.DataFrame([{"check": name, "passed": int(bool(value))} for name, value in checks])
    if not result["passed"].eq(1).all():
        raise AssertionError(result.loc[result["passed"].ne(1)].to_dict("records"))
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_run_manifest(path: Path, config: dict, selected: pd.DataFrame, evaluated: pd.DataFrame, checks: pd.DataFrame, source_paths: list[Path] | None = None, code_paths: list[Path] | None = None) -> None:
    project_root = path.parents[2]
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        git_worktree_clean = not bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=project_root, text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_commit = None
        git_worktree_clean = None
    payload = {
        "status": "complete",
        "research_question": "Own-history-only single-facility CNA forecasting across H1-H10",
        "evaluation_status": "fixed Q4 2024 retrospective evaluation benchmark; not untouched confirmation",
        "config": config,
        "selected_provider_ids": selected["provider_id"].tolist(),
        "evaluated_provider_ids": evaluated["provider_id"].tolist(),
        "q4_attrition_after_selection": int(len(selected) - len(evaluated)),
        "source_sha256": {item.name: sha256(item) for item in (source_paths or [])},
        "source_code_sha256": {str(item.relative_to(project_root)): sha256(item) for item in (code_paths or [])},
        "git_commit_at_run": git_commit,
        "git_worktree_clean_at_run": git_worktree_clean,
        "validation_checks_passed": int(checks["passed"].sum()),
        "validation_checks_total": len(checks),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
