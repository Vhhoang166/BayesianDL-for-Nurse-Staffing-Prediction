"""SARIMA selection and leakage-safe rolling-origin H1-H10 forecasting."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .week10_features import recursive_forecast


SARIMA_CANDIDATES = [
    ((1, 0, 0), (0, 0, 0, 0)),
    ((2, 0, 0), (0, 0, 0, 0)),
    ((1, 0, 0), (1, 0, 0, 7)),
    ((1, 0, 1), (0, 0, 0, 0)),
    ((1, 0, 1), (1, 0, 1, 7)),
]


def _fit_sarima(values: np.ndarray, order: tuple, seasonal_order: tuple):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(
            values,
            order=order,
            seasonal_order=seasonal_order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=100)


def select_sarima(fit_values: np.ndarray, validation_values: np.ndarray):
    rows = []
    for order, seasonal in SARIMA_CANDIDATES:
        try:
            result = _fit_sarima(fit_values, order, seasonal)
            current = result
            predictions = []
            for actual in validation_values:
                predictions.append(max(0.0, float(current.forecast(1)[0])))
                current = current.append([float(actual)], refit=False)
            score = float(np.mean(np.abs(validation_values - np.asarray(predictions))))
            rows.append((score, order, seasonal))
        except Exception:
            continue
    if not rows:
        raise RuntimeError("All SARIMA candidates failed.")
    score, order, seasonal = min(rows, key=lambda item: item[0])
    final = _fit_sarima(np.r_[fit_values, validation_values], order, seasonal)
    return final, {"selected_setting": f"order={order};seasonal_order={seasonal}", "validation_mae": score}


def simple_recursive(name: str, history: np.ndarray, horizon: int) -> np.ndarray:
    working = list(np.asarray(history, dtype=float))
    predictions = []
    for _ in range(horizon):
        if name == "Persistence":
            prediction = working[-1]
        elif name == "Seasonal naive (7-day)":
            prediction = working[-7]
        else:
            raise ValueError(name)
        working.append(float(prediction))
        predictions.append(max(0.0, float(prediction)))
    return np.asarray(predictions)


def forecast_facility(
    facility_id: str,
    facility_name: str,
    size_group: str,
    series: pd.Series,
    fitted_models: dict,
    sarima_result,
    maximum_horizon: int,
) -> pd.DataFrame:
    test_start = pd.Timestamp("2024-10-01")
    last_origin = pd.Timestamp("2024-12-31") - pd.Timedelta(days=maximum_horizon)
    origins = pd.date_range(test_start - pd.Timedelta(days=1), last_origin, freq="D")
    rows = []
    current_sarima = sarima_result
    for origin_index, origin in enumerate(origins):
        history = series.loc[:origin].to_numpy(float)
        forecasts = {
            "Persistence": simple_recursive("Persistence", history, maximum_horizon),
            "Seasonal naive (7-day)": simple_recursive("Seasonal naive (7-day)", history, maximum_horizon),
        }
        for name, model in fitted_models.items():
            forecasts[name] = recursive_forecast(model, history, maximum_horizon)
        forecasts["SARIMA"] = np.maximum(0.0, np.asarray(current_sarima.forecast(maximum_horizon), dtype=float))
        for model_name, values in forecasts.items():
            for horizon, prediction in enumerate(values, start=1):
                target_date = origin + pd.Timedelta(days=horizon)
                actual = float(series.loc[target_date])
                if not np.isfinite(actual):
                    continue
                rows.append({
                    "facility": facility_id,
                    "facility_name": facility_name,
                    "size_group": size_group,
                    "forecast_origin": origin,
                    "date": target_date,
                    "horizon": horizon,
                    "model": model_name,
                    "actual": actual,
                    "prediction": float(prediction),
                    "forecast_mode": (
                        "daily_updated_origin_native_multistep"
                        if model_name == "SARIMA"
                        else "daily_updated_origin_recursive_horizon"
                    ),
                })
        if origin_index + 1 < len(origins):
            next_actual = float(series.loc[origin + pd.Timedelta(days=1)])
            current_sarima = current_sarima.append([next_actual], refit=False)
    return pd.DataFrame(rows)
