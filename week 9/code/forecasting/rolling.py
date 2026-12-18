"""Leakage-safe rolling-origin forecasts and horizon-specific metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import make_features


HORIZONS = (1, 3, 7)
MAX_HORIZON = max(HORIZONS)


def available_history_z(target, origin_offset: int) -> np.ndarray:
    observed_validation = target.validation_raw[:origin_offset]
    observed_z = (observed_validation - target.mean) / target.std
    return np.concatenate([target.prevalidation_z, observed_z])


def available_history_raw(target, origin_offset: int) -> np.ndarray:
    prevalidation_raw = target.prevalidation_z * target.std + target.mean
    return np.concatenate([prevalidation_raw, target.validation_raw[:origin_offset]])


def rolling_model_predictions(model, target, validation_dates: pd.DatetimeIndex) -> list[dict]:
    rows = []
    for origin_offset in range(0, len(validation_dates) - MAX_HORIZON + 1):
        history = list(available_history_z(target, origin_offset))
        origin_date = validation_dates[origin_offset] - pd.Timedelta(days=1)
        for horizon in range(1, MAX_HORIZON + 1):
            forecast_date = validation_dates[origin_offset + horizon - 1]
            feature = make_features(history, forecast_date, len(history)).reshape(1, -1)
            prediction_z = float(model.predict(feature)[0])
            history.append(prediction_z)
            rows.append(
                {
                    "forecast_origin": origin_date,
                    "forecast_date": forecast_date,
                    "horizon": horizon,
                    "actual": target.validation_raw[origin_offset + horizon - 1],
                    "prediction": max(0.0, target.mean + target.std * prediction_z),
                }
            )
    return rows


def rolling_simple_predictions(method: str, target, validation_dates: pd.DatetimeIndex) -> list[dict]:
    rows = []
    for origin_offset in range(0, len(validation_dates) - MAX_HORIZON + 1):
        history = list(available_history_raw(target, origin_offset))
        origin_date = validation_dates[origin_offset] - pd.Timedelta(days=1)
        for horizon in range(1, MAX_HORIZON + 1):
            if method == "Previous-day persistence":
                prediction = history[-1]
            elif method == "7-day seasonal persistence":
                prediction = history[-7]
            elif method == "Rolling 7-day mean":
                prediction = float(np.mean(history[-7:]))
            else:
                raise ValueError(f"Unknown simple method: {method}")
            prediction = max(0.0, prediction)
            history.append(prediction)
            forecast_date = validation_dates[origin_offset + horizon - 1]
            rows.append(
                {
                    "forecast_origin": origin_date,
                    "forecast_date": forecast_date,
                    "horizon": horizon,
                    "actual": target.validation_raw[origin_offset + horizon - 1],
                    "prediction": prediction,
                }
            )
    return rows


def score_prediction_rows(rows: pd.DataFrame) -> pd.DataFrame:
    def metrics(group: pd.DataFrame) -> pd.Series:
        valid = group[["actual", "prediction"]].dropna()
        error = valid["actual"].to_numpy() - valid["prediction"].to_numpy()
        return pd.Series(
            {
                "predictions": len(valid),
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "bias_actual_minus_prediction": float(np.mean(error)),
            }
        )

    overall = metrics(rows).to_frame().T
    overall.insert(0, "horizon_group", "overall_h1_h7")
    selected = []
    for horizon in HORIZONS:
        item = metrics(rows.loc[rows["horizon"] == horizon]).to_frame().T
        item.insert(0, "horizon_group", f"h{horizon}")
        selected.append(item)
    return pd.concat([overall, *selected], ignore_index=True)

