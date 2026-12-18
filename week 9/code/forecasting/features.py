"""Shared lag, rolling, calendar, and trend representation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


FEATURE_NAMES = (
    "lag1", "lag2", "lag7", "lag14", "rolling7_mean", "rolling14_mean",
    "rolling7_std", "is_weekend", "dow_sin", "dow_cos", "trend",
)


def make_features(history: list[float], day: pd.Timestamp, step: int) -> np.ndarray:
    values = np.asarray(history, dtype=float)
    dow = int(day.dayofweek)
    return np.array(
        [
            values[-1], values[-2], values[-7], values[-14],
            values[-7:].mean(), values[-14:].mean(), values[-7:].std(ddof=0),
            float(dow >= 5), math.sin(2 * math.pi * dow / 7),
            math.cos(2 * math.pi * dow / 7), float(step),
        ],
        dtype=float,
    )


def supervised_arrays(values: np.ndarray, start_date: str) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    dates = pd.date_range(start_date, periods=len(values), freq="D")
    rows, targets, target_dates = [], [], []
    for index in range(14, len(values)):
        rows.append(make_features(list(values[:index]), dates[index], index))
        targets.append(values[index])
        target_dates.append(dates[index])
    return np.vstack(rows), np.asarray(targets, dtype=float), pd.DatetimeIndex(target_dates)

