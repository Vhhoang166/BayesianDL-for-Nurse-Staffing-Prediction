"""Week 10 point-error summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(frame: pd.DataFrame) -> pd.Series:
    return pd.Series({
        "n_predictions": len(frame),
        "mae": float(frame["absolute_error"].mean()),
        "rmse": float(np.sqrt(frame["squared_error"].mean())),
        "normalized_mae": float(frame["normalized_absolute_error"].mean()),
        "bias_actual_minus_prediction": float(frame["signed_error"].mean()),
    })


def build_metric_tables(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    predictions = predictions.copy()
    predictions["signed_error"] = predictions["actual"] - predictions["prediction"]
    predictions["absolute_error"] = predictions["signed_error"].abs()
    predictions["squared_error"] = predictions["signed_error"] ** 2
    unique_actual = predictions[["facility", "date", "actual"]].drop_duplicates()
    if unique_actual.duplicated(["facility", "date"]).any():
        raise ValueError("Actual outcome is not unique by facility-date.")
    q4_means = unique_actual.groupby("facility")["actual"].mean()
    predictions["normalized_absolute_error"] = predictions["absolute_error"] / predictions["facility"].map(q4_means)

    def tables(frame: pd.DataFrame, scope: str) -> dict[str, pd.DataFrame]:
        by_facility = frame.groupby(
        ["facility", "facility_name", "size_group", "model", "horizon"], as_index=False
        ).apply(metrics, include_groups=False).reset_index(drop=True)
        by_horizon = frame.groupby(["model", "horizon"], as_index=False).apply(metrics, include_groups=False).reset_index(drop=True)
        by_size = frame.groupby(["size_group", "model", "horizon"], as_index=False).apply(metrics, include_groups=False).reset_index(drop=True)
        overall = frame.groupby(["model"], as_index=False).apply(metrics, include_groups=False).reset_index(drop=True)
        for table in [by_facility, by_horizon, by_size, overall]:
            table["evaluation_scope"] = scope
        key = by_horizon.loc[by_horizon["horizon"].isin([1, 3, 7, 10])].pivot(index="model", columns="horizon", values=["mae", "rmse"])
        key.columns = [f"{metric}_h{horizon}" for metric, horizon in key.columns]
        overall = overall.merge(key.reset_index(), on="model", how="left").sort_values("mae")
        return {"facility": by_facility, "horizon": by_horizon, "size": by_size, "overall": overall}

    common = predictions.loc[pd.to_datetime(predictions["date"]).between("2024-10-10", "2024-12-22")].copy()
    primary = tables(common, "common_target_dates_2024-10-10_to_2024-12-22")
    supplement = tables(predictions, "all_origins_horizon_specific_target_dates")
    return {
        "week10_metrics_by_facility.csv": primary["facility"],
        "week10_metrics_by_horizon.csv": primary["horizon"],
        "week10_metrics_by_size.csv": primary["size"],
        "week10_overall_model_summary.csv": primary["overall"],
        "week10_metrics_by_facility_all_origins.csv": supplement["facility"],
        "week10_metrics_by_horizon_all_origins.csv": supplement["horizon"],
        "week10_metrics_by_size_all_origins.csv": supplement["size"],
        "week10_overall_model_summary_all_origins.csv": supplement["overall"],
    }


def extreme_value_sensitivity(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    frame = frame.loc[pd.to_datetime(frame["date"]).between("2024-10-10", "2024-12-22")]
    frame["excluded_extreme_target"] = frame["actual"].eq(0) | frame["actual"].gt(300)
    rows = []
    for label, subset in [
        ("primary_all_common_target_rows", frame),
        ("sensitivity_excluding_actual_0_or_gt300", frame.loc[~frame["excluded_extreme_target"]]),
    ]:
        for model, group in subset.groupby("model"):
            error = group["actual"] - group["prediction"]
            rows.append({
                "analysis": label, "model": model, "n_predictions": len(group),
                "mae": float(error.abs().mean()), "rmse": float(np.sqrt(np.mean(error**2))),
            })
    return pd.DataFrame(rows)
