"""History-only lag representation used by all supervised Week 10 models."""

from __future__ import annotations

import numpy as np


FEATURE_NAMES = [f"lag_{lag}" for lag in range(1, 15)] + [
    "rolling_7_mean",
    "rolling_14_mean",
    "rolling_7_std",
]


def feature_vector(history: list[float] | np.ndarray) -> np.ndarray:
    values = np.asarray(history, dtype=float)
    if len(values) < 14:
        raise ValueError("At least 14 historical observations are required.")
    lags = values[-14:][::-1]
    return np.r_[lags, values[-7:].mean(), values[-14:].mean(), values[-7:].std(ddof=0)]


def supervised_arrays(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, targets = [], []
    for index in range(14, len(values)):
        rows.append(feature_vector(values[:index]))
        targets.append(values[index])
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


def recursive_forecast(model, history: np.ndarray, horizon: int) -> np.ndarray:
    working = list(np.asarray(history, dtype=float))
    predictions = []
    for _ in range(horizon):
        prediction = max(0.0, float(model.predict(feature_vector(working).reshape(1, -1))[0]))
        working.append(prediction)
        predictions.append(prediction)
    return np.asarray(predictions)
