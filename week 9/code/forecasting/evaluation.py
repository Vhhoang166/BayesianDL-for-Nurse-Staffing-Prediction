"""Fixed-origin recursive validation and point-forecast metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import make_features


def recursive_model_forecast(
    model: object,
    history_z: np.ndarray,
    dates: pd.DatetimeIndex,
    target_mean: float,
    target_std: float,
) -> np.ndarray:
    history = list(history_z)
    predictions = []
    initial_length = len(history)
    for offset, day in enumerate(dates):
        feature = make_features(history, day, initial_length + offset).reshape(1, -1)
        prediction_z = float(model.predict(feature)[0])
        history.append(prediction_z)
        predictions.append(max(0.0, target_mean + target_std * prediction_z))
    return np.asarray(predictions)


def recursive_simple_forecast(method: str, history_raw: np.ndarray, length: int) -> np.ndarray:
    history = list(history_raw)
    predictions = []
    for _ in range(length):
        if method == "Previous-day persistence":
            prediction = history[-1]
        elif method == "7-day seasonal persistence":
            prediction = history[-7]
        elif method == "Rolling 7-day mean":
            prediction = float(np.mean(history[-7:]))
        else:
            raise ValueError(f"Unknown simple forecast method: {method}")
        predictions.append(max(0.0, prediction))
        history.append(prediction)
    return np.asarray(predictions)


def point_metrics(actual: np.ndarray, prediction: np.ndarray) -> dict:
    valid = np.isfinite(actual) & np.isfinite(prediction)
    actual = actual[valid]
    prediction = prediction[valid]
    error = actual - prediction
    return {
        "evaluation_days": len(actual),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias_actual_minus_prediction": float(np.mean(error)),
    }

