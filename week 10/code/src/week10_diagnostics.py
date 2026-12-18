"""Training-fit diagnostics; these values never enter forecast accuracy tables."""

from __future__ import annotations

import ast
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .week10_features import supervised_arrays
from .week10_forecasting import _fit_sarima
from .week10_models import ScaledRegressor, fit_scaled


DIAGNOSTIC_MODELS = ["AutoReg", "SARIMA", "Random Forest", "MLP"]


def refit_recorded_model(row: pd.Series, values: np.ndarray):
    """Refit an already-selected setting and seed, without a new search."""
    setting = row["selected_setting"]
    x, y = supervised_arrays(values)
    if row["model"] == "AutoReg":
        p = int(setting.split("=")[1])
        final = fit_scaled(Ridge(alpha=1e-8), x[:, :p], y)
        predict = final.predict
        final.predict = lambda z: predict(z[:, :p])
        return final
    if row["model"] == "Random Forest":
        match = re.fullmatch(r"trees=(\d+),depth=(None|\d+)", setting)
        if match is None:
            raise ValueError(f"Unrecognized RF setting: {setting}")
        depth = None if match[2] == "None" else int(match[2])
        return fit_scaled(RandomForestRegressor(
            n_estimators=int(match[1]), max_depth=depth, min_samples_leaf=3,
            random_state=int(row["seed"]), n_jobs=-1,
        ), x, y)
    if row["model"] == "SARIMA":
        order, seasonal = setting.split(";seasonal_order=")
        return _fit_sarima(values, ast.literal_eval(order.removeprefix("order=")), ast.literal_eval(seasonal))
    if row["model"] == "MLP":
        hidden, rest = setting.removeprefix("hidden=").split(",alpha=")
        alpha, lr = rest.split(",lr=")
        scaler = StandardScaler().fit(x)
        mean, std = float(y.mean()), max(float(y.std(ddof=0)), 1e-8)
        final = MLPRegressor(
            hidden_layer_sizes=ast.literal_eval(hidden), alpha=float(alpha),
            learning_rate_init=float(lr), batch_size=32, shuffle=False,
            max_iter=1, random_state=int(row["seed"]),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(int(row["selected_epochs"])):
                final.partial_fit(scaler.transform(x), (y-mean)/std)
        return ScaledRegressor(scaler, final, mean, std)
    raise ValueError(row["model"])


def training_fit_rows(facility: str, series: pd.Series, models: dict, sarima) -> pd.DataFrame:
    development = series.loc["2024-01-01":"2024-09-30"]
    x, actual = supervised_arrays(development.to_numpy(float))
    fits = {name: np.maximum(0.0, models[name].predict(x))
            for name in DIAGNOSTIC_MODELS if name != "SARIMA"}
    # Discard the first 14 dates for the same visual comparison across models.
    fits["SARIMA"] = np.maximum(0.0, np.asarray(sarima.fittedvalues)[14:])
    return pd.concat([pd.DataFrame({
        "facility": facility, "date": development.index[14:], "model": name,
        "actual": actual, "fitted_prediction": fitted,
        "diagnostic_scope": "in_sample_final_refit_Jan_Sep",
        "parameter_fit_end": "2024-09-30",
    }) for name, fitted in fits.items()], ignore_index=True)
